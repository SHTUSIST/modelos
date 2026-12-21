# SPDX-License-Identifier: MIT
"""Passive windows over ModelOS HTTP counters. Never generate benchmark traffic."""
from contextlib import closing
from decimal import Decimal, InvalidOperation
from http.client import HTTPConnection, HTTPSConnection
import json
import math
import time
from urllib.parse import urlsplit


_COUNTERS = {
    'modelos_requests_admitted_total': 'admitted',
    'modelos_requests_rejected_total': 'rejected',
    'modelos_prompt_tokens_total': 'prompt_tokens',
    'modelos_completion_tokens_total': 'completion_tokens',
    'modelos_ttft_seconds_count': 'first_tokens',
    'modelos_ttft_seconds_sum': 'ttft_ns',
}


def _counters(body):
    values = {}
    for line in body.splitlines():
        key, _, raw = line.partition(' ')
        if key not in _COUNTERS:
            continue
        name = _COUNTERS[key]
        try:
            value = Decimal(raw)
            if name == 'ttft_ns':
                value *= 1_000_000_000
        except InvalidOperation as exc:
            raise ValueError(key) from exc
        if (name in values or not value.is_finite() or not 0 <= value < 2**64
                or value != int(value)):
            raise ValueError(key)
        values[name] = int(value)
    if len(values) != len(_COUNTERS):
        raise ValueError('missing serving counters')
    return values


def _models(body):
    rows = json.loads(body)['models']
    if not rows or any(row['state'] == 'failed' for row in rows):
        raise ValueError('unhealthy registry')
    return sorted([[r['instance'], r['image'], r['id']] for r in rows])


def observe(url, seconds):
    """Read a single serving session. Losing it invalidates the whole window."""
    target = urlsplit(url)
    if (not math.isfinite(seconds) or seconds <= 0 or target.scheme not in ('http', 'https')
            or not target.hostname or target.username is not None or target.query or target.fragment):
        raise ValueError('expected an HTTP origin and a positive sample duration')
    client = HTTPSConnection if target.scheme == 'https' else HTTPConnection
    with closing(client(target.hostname, target.port, timeout=5)) as conn:
        def get(path):
            conn.request('GET', target.path.rstrip('/') + path)
            with conn.getresponse() as response:
                if response.status != 200 or response.will_close:
                    raise ValueError(f'{path} requires a persistent successful response')
                return response.read().decode()

        models = _models(get('/modelos/control/stats'))
        start = _counters(get('/metrics'))
        then = time.monotonic()
        time.sleep(seconds)
        end = _counters(get('/metrics'))
        elapsed = time.monotonic() - then
        if _models(get('/modelos/control/stats')) != models:
            raise ValueError('registry changed during measurement')
    delta = {k: end[k] - v for k, v in start.items()}
    if delta['rejected']:
        raise ValueError('HTTP errors during serving window')
    if min(delta.values()) < 0:
        raise ValueError('serving counters reset')
    if min(delta['admitted'], delta['first_tokens'], delta['completion_tokens']) < 3 or not delta['ttft_ns']:
        raise ValueError('insufficient inference traffic')
    return dict(delta, seconds=elapsed, models=models, start=start, end=end,
                mean_ttft_s=delta['ttft_ns'] / delta['first_tokens'] / 1e9,
                tokens_per_second=delta['completion_tokens'] / elapsed)


def better(before, after, min_gain):
    """Require more delivered tokens and no loss in mean first-token latency.

    Aggregated counters cannot establish per-request accuracy or causality.
    Compare similar traffic only, allowing 10% drift in mean prompt length
    and 20% in tokens delivered per admission (including in-flight requests).
    """
    if not math.isfinite(min_gain) or min_gain < 0:
        raise ValueError('min_gain must be a nonnegative fraction')
    if not before['models'] or before['models'] != after['models']:
        return False
    if any(after['start'][key] < before['end'][key] for key in _COUNTERS.values()):
        return False
    if after['start']['rejected'] != before['end']['rejected']:
        return False
    for sample in (before, after):
        if sample['rejected'] or min(sample['first_tokens'], sample['admitted']) < 3:
            return False
        if not all(math.isfinite(sample[k]) and sample[k] > 0 for k in
                   ('mean_ttft_s', 'tokens_per_second', 'seconds', 'completion_tokens')):
            return False
    # Do not trade fewer first responses for a higher decode token rate.
    if after['first_tokens'] / after['seconds'] < before['first_tokens'] / before['seconds']:
        return False
    for key, tolerance in (('prompt_tokens', .10), ('completion_tokens', .20)):
        old, new = (w[key] / w['admitted'] for w in (before, after))
        if abs(new - old) > tolerance * old:
            return False
    return (after['mean_ttft_s'] <= before['mean_ttft_s']
            and after['tokens_per_second'] > before['tokens_per_second']
            and after['tokens_per_second'] >= before['tokens_per_second'] * (1 + min_gain))


def propose(parameters, observation, index):
    """Alternate joint and isolated bounded steps, prioritizing the busier direction."""
    prompt = observation['prompt_tokens'] >= observation['completion_tokens']
    keys = ['net.ingress' if prompt else 'net.egress', 'disk.read_lanes', 'owner.pacing_divisor',
            'net.egress' if prompt else 'net.ingress']
    movable = [k for k in keys if k in parameters and parameters[k]['min'] < parameters[k]['max']]
    if not movable:
        raise ValueError('no supported movable tuning controls')
    turn, slot = divmod(index, len(movable) + 1)
    result = {}
    for key in (movable[:3] if slot == 0 else [movable[slot - 1]]):
        field = parameters[key]
        low, high, value = field['min'], field['max'], field['value']
        step = max(1, (high - low) // 8)
        up = value == low or (value < high and turn % 2 == 0)
        result[key] = min(high, value + step) if up else max(low, value - step)
    return result
