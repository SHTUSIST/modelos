# SPDX-License-Identifier: MIT
"""Publish one trusted warm build to an opted-in guest. Run as python -m eval.replace."""
import argparse
import contextlib
import fcntl
import json
import mmap
import os
from pathlib import Path
import stat
import struct
import time

SIZE = 128 << 20
HEADER = 4096
MAGIC = b'MOSWARM1'
OFFLINE, READY, SUBMITTED, DRAINING, TRANSFERRING, FAILED, REJECTED = range(7)


def attach(path):
    """Create a fresh, host-private QEMU shared device, never reuse stale commands."""
    path = Path(path).absolute()
    if ',' in str(path):
        raise ValueError("QEMU warm path contains a comma")
    with os.fdopen(os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600), 'r+b') as file:
        file.truncate(SIZE)
        file.write(MAGIC)
    return ['-object', f'memory-backend-file,id=warm-os,size={SIZE},share=on,mem-path={path}',
            '-device', 'ivshmem-plain,memdev=warm-os']


@contextlib.contextmanager
def channel(path):
    with os.fdopen(os.open(path, os.O_RDWR | os.O_NOFOLLOW), 'r+b') as file:
        info = os.fstat(file.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_size != SIZE
                or info.st_uid != os.geteuid() or info.st_mode & 0o077):
            raise PermissionError("expected a private warm device owned by this user")
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with mmap.mmap(file.fileno(), SIZE) as buf:
            if buf[:8] != MAGIC:
                raise ValueError("unknown warm device format")
            yield buf


def status(buf):
    state, generation, size, reuse, hits, misses, hz = struct.unpack_from('<7Q', buf, 8)
    return dict(state=state, generation=generation, size=size, reuse=reuse,
                weight_hits=hits, weight_misses=misses, ticks_per_second=hz)


def publish(buf, image, generation, reuse):
    """Single host writer. x86 publishes the aligned command after all payload bytes."""
    current = status(buf)
    if current['state'] not in (READY, REJECTED) or current['generation'] != generation:
        raise RuntimeError(f"guest busy or stale generation: {current}")
    if not 0 < len(image) <= SIZE - HEADER:
        raise ValueError("image exceeds the warm window or is empty")
    buf[HEADER:HEADER + len(image)] = image
    struct.pack_into('<QQ', buf, 24, len(image), int(reuse))
    # A single byte changes, all other bytes of the command word are zero.
    buf[8] = SUBMITTED


def wait(buf, expected, timeout):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        row = status(buf)
        if row['state'] == READY and row['generation'] == expected:
            return row
        if row['state'] in (FAILED, REJECTED):
            raise RuntimeError(f"replacement refused or stopped: {row}")
        time.sleep(.01)
    raise TimeoutError(f"replacement has not reached Ready, do not overwrite: {status(buf)}")


def disk_identity(path):
    from eval.build import metadata
    info = os.stat(path)
    return dict(metadata(path), device=info.st_dev, inode=info.st_ino, changed_ns=info.st_ctime_ns)


def checked_image(receipt, cold, candidate, disks):
    """Pin the selected build, then recheck its file and all immutable disks."""
    from eval.build import metadata
    if (receipt.get('scope') != 'warm' or receipt.get('cold') != cold
            or receipt.get('candidate') != candidate or receipt.get('writes_disks') is not False):
        raise ValueError('warm build does not match the installed guest or selected revision')
    elf = receipt['elf']
    if not disks or not 0 < elf['bytes'] <= SIZE - HEADER:
        raise ValueError('missing disk identity or unstageable image')
    for row in [elf, *disks]:
        identity = metadata if row is elf else disk_identity
        if row.get('missing') or identity(row['path']) != row:
            raise ValueError('stale input: ' + row['path'])
    with open(elf['path'], 'rb') as source:
        image = source.read(SIZE - HEADER + 1)
    if len(image) != elf['bytes'] or metadata(elf['path']) != elf:
        raise ValueError('warm image changed while being read')
    return image


def session(device, cold, disks):
    """Store immutable input identities beside the private device."""
    rows = [disk_identity(d) for d in disks if d is not None]
    if not rows or any(row.get('missing') for row in rows) or not cold.get('pass_'):
        raise ValueError('a cold build and its immutable disks are required')
    state = dict(cold=cold['repo'], running=cold['repo'], generation=0, disks=rows, reuse_weights=True)
    with device.with_suffix('.json').open('x') as stream:
        json.dump(state, stream)


def read_probe(stream, start):
    first, tokens, finished = None, [], False
    for line in stream:
        if not line.startswith(b'data:'):
            continue
        payload = line[5:].strip()
        if payload == b'[DONE]':
            break
        if payload == b'null':
            continue
        row = json.loads(payload)
        # ModelOS sends the cumulative sequence in each /generate frame.
        tokens = row['output_ids']
        meta = row['meta_info']
        if len(tokens) != meta['completion_tokens'] or not all(type(i) is int for i in tokens):
            raise ValueError('missing or incomplete output IDs')
        if first is None and tokens:
            first = time.monotonic() - start
        finished = (meta.get('finish_reason') or {}).get('type') in ('length', 'stop')
    if first is None or not finished:
        raise ValueError('missing or incomplete output IDs')
    return tokens, first


def difference(before, after):
    from itertools import zip_longest
    changed = [i for i, (a, b) in enumerate(zip_longest(before, after)) if a != b]
    return len(changed), changed[0] if changed else None


def probe(url, body, start, timeout):
    import urllib.request as http
    request = http.Request(url.rstrip('/') + '/generate', body, {'Content-Type': 'application/json'})
    with http.build_opener(http.ProxyHandler({})).open(request, timeout=timeout) as response:
        return read_probe(response, start)


def main():
    from tools.paths import paths, build_locks
    from eval.live import changes, cold_reasons, touches, WEIGHTS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('device', type=Path)
    parser.add_argument('--candidate', help='full commit in the warm build receipt')
    parser.add_argument('--generation', type=int)
    parser.add_argument('--timeout', type=float, default=60)
    parser.add_argument('--probe-url', help='compare greedy /generate token IDs across the replacement')
    parser.add_argument('--prompt', default='What is the capital of France?')
    args = parser.parse_args()
    if not 0 < args.timeout < float('inf'):
        parser.error('timeout must be finite and positive')
    with channel(args.device) as buf:
        if not args.candidate:
            print(json.dumps(status(buf)))
            return
        path = args.device.with_suffix('.json')
        current = json.loads(path.read_text())
        if current['generation'] != args.generation:
            parser.error('provide the current --generation to apply this candidate')
        files = changes(current['running'], args.candidate)
        reasons = cold_reasons(files)
        if reasons:
            parser.error(f'cold boot required: {reasons}')
        with build_locks(paths['build']):
            receipt = json.loads((paths['build'] / 'warm-build.json').read_text())
            data = checked_image(receipt, current['cold'], args.candidate, current['disks'])
        reuse = (current['reuse_weights'] and receipt['reuse_weights']
                 and not any(touches(p, WEIGHTS) for p in files))
        frequency = status(buf)['ticks_per_second']
        if not frequency:
            raise RuntimeError('no running guest clock')
        if args.probe_url:
            body = json.dumps(dict(text=args.prompt, stream=True, sampling_params=dict(
                temperature=0, max_new_tokens=32, ignore_eos=True))).encode()
            before, _ = probe(args.probe_url, body, time.monotonic(), args.timeout)
        start = time.monotonic()
        publish(buf, data, args.generation, reuse)
        row = wait(buf, args.generation + 1, args.timeout)
        if not frequency or row['ticks_per_second'] != frequency:
            raise RuntimeError(f"clock mismatch after warm entry: {row}")
        result = dict(row, application='warm-reuse' if reuse else 'warm-reload',
                      seconds_to_ready=time.monotonic() - start,
                      running=current['running'], candidate=args.candidate)
        current.update(running=args.candidate, generation=row['generation'], reuse_weights=receipt['reuse_weights'])
        tmp = path.with_suffix('.next')
        tmp.write_text(json.dumps(current))
        tmp.replace(path)
        # Persist the new generation even when a subsequent HTTP probe fails.
        try:
            if args.probe_url:
                after, elapsed = probe(args.probe_url, body, start, args.timeout)
                count, first = difference(before, after)
                result.update(seconds_to_first_token=elapsed, mismatches=count, first_difference=first,
                              before_ids=before, after_ids=after, full_budget=len(before) == len(after) == 32)
        finally:
            print(json.dumps(result))


if __name__ == '__main__':
    main()
