"""Paired windows in one resident guest: their order, and the numbers they give.

A resident A/B scene (`perf.scene` with `scene.paired`) replays one frozen
corpus in every window of one guest. The incumbent (A) and a candidate (B)
alternate in blocks of four windows, A B B A or B A A B: inside a block a drift
that is linear in the window index cancels, and alternating the orientation
puts each arm in the outer and inner positions equally often. The leading
blocks carry the incumbent in both arms (A1, A2); their spread is this
estimator's own noise in this guest. A first window warms the guest; it is kept
and reported, never used in a difference.

Every output is a number: the mean block difference with a t and a bootstrap
interval, the A/A spread, the position, drift and warm-up estimates. Nothing
here passes, fails or ranks a candidate (AGENTS.md: a comparison never decides
whether a job passes or whether work may go on).
"""
import json
import math
import random
import statistics
import sys
from pathlib import Path

ORDERS = (('A', 'B', 'B', 'A'), ('B', 'A', 'A', 'B'))
INCUMBENT = ('A', 'A1', 'A2')
# Two-sided 95% Student t quantiles, 1 to 30 degrees of freedom.
T95 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
       2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
       2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042)
METRICS = ('tpot_p50_ms', 'ttft_p50_ms', 'decode_step_ns/decode_steps')


def windows(corpus, blocks, aa_blocks=2, warmup=1, incumbent=None, candidate=None,
            reset=('park_activate', 'flush_cache')):
    """The scene's windows: warm-up, then A/A blocks, then A/B blocks.

    `incumbent` and `candidate` are arms: `policy_object`, a
    `boot.policy_input` record of the exact object bytes, and/or `policy`, a
    name the `/modelos/control/policy` route selects (round-robin, deadline,
    lru). None keeps what the Instance runs."""
    rows = []
    def add(arm, block, spec):
        spec = spec or {}
        rows.append(dict(label='w%d-%s' % (len(rows), 'warmup' if block is None else 'b%d-%s' % (block, arm)),
                         corpus=corpus, arm=arm, block=block, discard=block is None,
                         policy_object=spec.get('policy_object'), policy=spec.get('policy'), reset=list(reset)))
    for _ in range(warmup):
        add('A', None, incumbent)
    for block in range(aa_blocks):
        for arm in ORDERS[block % 2]:
            add('A1' if arm == 'A' else 'A2', block, incumbent)
    for index in range(blocks):
        for arm in ORDERS[index % 2]:
            add(arm, aa_blocks + index, candidate if arm == 'B' else incumbent)
    return rows


def accepted(record):
    """Whether the guest runs a window's control request from its start: a
    `boot.attach_policy` record (`serve.rs` PolicyObject reply, whose
    `installed` is false while the object waits for a Step boundary) or a
    parsed `/modelos/control/policy` reply. No request is accepted."""
    if record is None:
        return True
    try:
        body = record if 'accepted' in record else (
            json.loads(record.get('body') or '{}') if record.get('status') == 200 else {})
    except ValueError:
        return False
    return body.get('accepted') is True and body.get('installed', True) is True


def refused(window):
    """A window whose arm the guest did not take: it measured no arm."""
    return not (accepted(window.get('attach')) and accepted(window.get('policy_reply')))


def counter_delta(window):
    """The window Instance's owner counters, after minus before; a counter
    missing on either side stays None, never 0."""
    from eval.counters import FIELDS, decode
    def engine(side):
        row = next((row for row in window['profiles'][side] if row.get('instance') == window['instance']), None)
        return decode(row)['engine'] if row else {}
    before, after = engine('before'), engine('after')
    return {name: after[name] - before[name] if before.get(name) is not None and after.get(name) is not None else None
            for name in FIELDS}


def value(window, metric):
    """One window's `metric`, or None where it was not observed.

    A loadgen summary name (`tpot_p50_ms`) reads the window's measurements;
    `field/count` divides two counter deltas, e.g. `decode_step_ns/decode_steps`.
    A window whose arm the guest refused measured no arm and gives None."""
    if refused(window):
        return None
    if '/' not in metric:
        return (window.get('measurements') or {}).get(metric)
    if 'profiles' not in window or 'after' not in window['profiles']:
        return None
    field, count = metric.split('/')
    delta = counter_delta(window)
    return delta[field] / delta[count] if delta[field] is not None and delta[count] else None


def _log(number):
    return math.log(number) if number else None


def blocks(rows, metric, arms=('A', 'B')):
    """Each block of `arms`, in window order: mean log value of arms[1] minus
    that of arms[0] (`delta`), and inner minus outer positions (`position`)."""
    grouped = {}
    for row in rows:
        if not row.get('discard') and row.get('block') is not None and row.get('arm') in arms:
            grouped.setdefault(row['block'], []).append(row)
    out = []
    for block, members in sorted(grouped.items()):
        logs = [_log(value(row, metric)) for row in members]
        order = ''.join('A' if row['arm'] == arms[0] else 'B' for row in members)
        if order not in ('ABBA', 'BAAB') or None in logs:
            out.append(dict(block=block, order=order, delta=None, position=None))
            continue
        first = [v for v, row in zip(logs, members) if row['arm'] == arms[0]]
        second = [v for v, row in zip(logs, members) if row['arm'] == arms[1]]
        out.append(dict(block=block, order=order, delta=statistics.fmean(second) - statistics.fmean(first),
                        position=(logs[1] + logs[2] - logs[0] - logs[3]) / 2))
    return out


def interval(deltas, seed=0, resamples=4000):
    """Mean of the block differences, with a t and a seeded percentile-bootstrap
    95% interval; None where too few blocks exist to give one."""
    values = [d for d in deltas if d is not None]
    n = len(values)
    out = dict(n=n, mean=statistics.fmean(values) if n else None, sd=None, t95=None, bootstrap95=None)
    if n < 2:
        return out
    sd = statistics.stdev(values)
    half = (T95[n - 2] if n - 1 <= len(T95) else 1.96) * sd / math.sqrt(n)
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(values, k=n)) for _ in range(resamples))
    out.update(sd=sd, t95=(out['mean'] - half, out['mean'] + half),
               bootstrap95=(means[int(.025 * resamples)], means[int(.975 * resamples) - 1]))
    return out


def position(block_list):
    """Inner minus outer windows with the arm difference cancelled: the mean of
    the A B B A and B A A B orientations; None unless both were run."""
    by = {order: [b['position'] for b in block_list if b['order'] == order and b['position'] is not None]
          for order in ('ABBA', 'BAAB')}
    return (statistics.fmean(by['ABBA']) + statistics.fmean(by['BAAB'])) / 2 if all(by.values()) else None


def drift(rows, metric):
    """Least-squares slope of the incumbent's log value over window index."""
    points = [(i, _log(value(row, metric))) for i, row in enumerate(rows)
              if not row.get('discard') and row.get('arm') in INCUMBENT]
    points = [(i, v) for i, v in points if v is not None]
    if len(points) < 2:
        return None
    mx = statistics.fmean(i for i, _ in points); my = statistics.fmean(v for _, v in points)
    sxx = sum((i - mx) ** 2 for i, _ in points)
    return sum((i - mx) * (v - my) for i, v in points) / sxx if sxx else None


def warmup(rows, metric):
    """The discarded first windows against the median incumbent window, in log."""
    used = [_log(value(row, metric)) for row in rows if not row.get('discard') and row.get('arm') in INCUMBENT]
    used = [v for v in used if v is not None]
    first = [_log(value(row, metric)) for row in rows if row.get('discard')]
    return [v - statistics.median(used) if v is not None and used else None for v in first]


def percent(log_value):
    """A log difference as a percent change; None stays None."""
    if log_value is None:
        return None
    if isinstance(log_value, (tuple, list)):
        return [percent(v) for v in log_value]
    return 100 * math.expm1(log_value)


def summary(block_list, seed):
    stats = interval([b['delta'] for b in block_list], seed)
    return dict(blocks=[dict(b, delta_percent=percent(b['delta'])) for b in block_list],
                n=stats['n'], mean_percent=percent(stats['mean']), sd_log=stats['sd'],
                t95_percent=percent(stats['t95']), bootstrap95_percent=percent(stats['bootstrap95']),
                position_percent=percent(position(block_list)))


def report(rows, metrics=METRICS, seed=0):
    """All numbers of one paired scene; no verdict, threshold or ranking."""
    result = dict(windows=len(rows), discarded=[r['label'] for r in rows if r.get('discard')],
                  unattached=[r['label'] for r in rows if refused(r)],
                  seed=seed, metrics={})
    for metric in metrics:
        slope = drift(rows, metric)
        result['metrics'][metric] = dict(
            candidate_minus_incumbent=summary(blocks(rows, metric, ('A', 'B')), seed),
            incumbent_a_a=summary(blocks(rows, metric, ('A1', 'A2')), seed),
            drift_percent_per_window=percent(slope),
            warmup_percent=[percent(v) for v in warmup(rows, metric)])
    return result


def main(argv):
    """`report JOB`: write JOB/paired.json from JOB/window-results.json."""
    if len(argv) != 2 or argv[0] != 'report':
        raise SystemExit('usage: python3 -m eval.paired report JOB')
    job = Path(argv[1])
    rows = json.loads((job / 'window-results.json').read_text())['windows']
    (job / 'paired.json').write_text(json.dumps(report(rows), indent=1) + '\n')


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main(sys.argv[1:])
