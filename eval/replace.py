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
            '-device', 'ivshmem-plain,memdev=warm-os,master=on']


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


def trace_args(path):
    """Observe QEMU's VFIO reset paths separately from the guest serial port."""
    return ['-D', str(path), '-trace', 'enable=vfio_pci_reset*',
            '-trace', 'enable=vfio_pci_hot_reset*', '-trace', 'enable=vfio_device_reset_handler']


def reset_sample(path):
    """Require positive evidence that this QEMU backend logs VFIO resets."""
    try:
        with path.open('rb') as stream:
            info = os.fstat(stream.fileno())
            if any(is_reset(line) for line in stream):
                return info.st_dev, info.st_ino, info.st_size
    except OSError:
        pass
    return None


def is_reset(line):
    return any(word.startswith((b'vfio_pci_reset', b'vfio_pci_hot_reset', b'vfio_device_reset_handler'))
               for word in line.split())


def reset_events(path, sample):
    if sample is None:
        return None
    device, inode, offset = sample
    try:
        with path.open('rb') as stream:
            info = os.fstat(stream.fileno())
            if (info.st_dev, info.st_ino) != (device, inode) or info.st_size < offset:
                return None
            stream.seek(offset)
            return [line.decode(errors='replace').strip() for line in stream if is_reset(line)]
    except OSError:
        return None


def status(buf):
    state, generation, size, reuse, hits, misses, hz = struct.unpack_from('<7Q', buf, 8)
    *ticks, retained, read = struct.unpack_from('<8Q', buf, 64)
    stages = None
    if state == READY and generation and ticks[0] and ticks == sorted(ticks):
        stages = dict(zip(('stage', 'drain', 'seal', 'enter', 'restore'),
                          (b - a for a, b in zip(ticks, ticks[1:]))))
    return dict(state=state, generation=generation, size=size, reuse=reuse,
                guest_stage_ns=stages, reused_bytes=retained, read_bytes=read,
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


def wait(buf, expected, timeout, running=lambda: True):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        row = status(buf)
        if row['state'] == READY and row['generation'] == expected:
            return row
        if row['state'] in (FAILED, REJECTED) or not running():
            raise RuntimeError(f"replacement refused or stopped: {row}")
        time.sleep(.01)
    raise TimeoutError(f"guest is not Ready after {timeout} seconds: {status(buf)}")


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


def session(device, cold, disks, monitor, log, refusal=None):
    """Store immutable input identities beside the private device."""
    rows = [disk_identity(d) for d in disks if d is not None]
    if not rows or any(row.get('missing') for row in rows) or not cold.get('pass_'):
        raise ValueError('a cold build and its immutable disks are required')
    state = dict(cold=cold['repo'], running=cold['repo'], generation=0, disks=rows, reuse_weights=True,
                 monitor=str(monitor), log=str(log), log_start=0)
    if refusal:
        state['refusal'] = refusal
    with device.with_suffix('.json').open('x') as stream:
        json.dump(state, stream)


def probe_body(corpus, prompt):
    """Use eval.cold's first 128-ID text with one output, or an operator prompt."""
    if corpus:
        with corpus.open() as source:
            prompt = next((case["text"] for line in source if line.strip()
                           and len((case := json.loads(line))["input_ids"]) == 128), None)
        if not prompt:
            raise ValueError("no 128-ID text in the cold corpus")
    return json.dumps(dict(text=prompt, stream=True, sampling_params=dict(
        temperature=0, max_new_tokens=1 if corpus else 32, ignore_eos=True))).encode()


def read_probe(stream, start):
    first, tokens, finished, text = None, [], False, None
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
        text = row.get('text')
        meta = row['meta_info']
        if len(tokens) != meta['completion_tokens'] or not all(type(i) is int for i in tokens):
            raise ValueError('missing or incomplete output IDs')
        if first is None and tokens:
            first = time.monotonic() - start
        finished = (meta.get('finish_reason') or {}).get('type') in ('length', 'stop')
    if first is None or not finished:
        raise ValueError('missing or incomplete output IDs')
    return tokens, first, text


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
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--rollback', action='store_true',
                        help='restore the previous image, or restart the cold image if QEMU cannot save this guest')
    action.add_argument('--commit', action='store_true', help='release the retained predecessor')
    action.add_argument('--candidate', help='full commit in the warm build receipt')
    parser.add_argument('--generation', type=int)
    parser.add_argument('--timeout', type=float, default=60,
                        help='seconds to wait for Ready, a restart needs the cold boot time')
    parser.add_argument('--probe-url', help='compare greedy /generate token IDs across the replacement')
    prompts = parser.add_mutually_exclusive_group()
    prompts.add_argument('--cold-corpus', type=Path, help='same JSONL corpus as the cold 128/1 run')
    prompts.add_argument('--prompt', default='What is the capital of France?')
    args = parser.parse_args()
    if not 0 < args.timeout < float('inf'):
        parser.error('timeout must be finite and positive')
    with channel(args.device) as buf:
        from eval import checkpoint
        path = args.device.with_suffix('.json')
        current = json.loads(path.read_text())
        if not (args.candidate or args.rollback or args.commit):
            print(json.dumps(dict(status(buf), update=current.get('undo', {}).get('phase'),
                                  recovery='restart' if current.get('refusal') else 'checkpoint',
                                  checkpoint_refusal=current.get('refusal'),
                                  receipt_generation=current['generation'])))
            return
        if current['generation'] != args.generation:
            parser.error('provide the current receipt --generation')
        if args.rollback or args.commit:
            if 'undo' not in current:
                parser.error('no retained or pending update')
            with checkpoint.monitor(current['monitor'], args.device, args.timeout) as call:
                checkpoint.Recovery(call, path, buf, args.timeout).finish(current, args.rollback)
                print(json.dumps(status(buf)))
            return
        if 'undo' in current:
            parser.error('commit or roll back the previous change first')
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
            body = probe_body(args.cold_corpus, args.prompt)
            budget = json.loads(body)['sampling_params']['max_new_tokens']
            before, _, before_text = probe(args.probe_url, body, time.monotonic(), args.timeout)
        trace = args.device.with_suffix('.trace')
        sample = reset_sample(trace)
        with checkpoint.monitor(current['monitor'], args.device, args.timeout) as call:
            point = checkpoint.Recovery(call, path, buf, args.timeout)
            record = point.begin(current)
            try:
                start = time.monotonic()
                publish(buf, data, args.generation, reuse)
                row = wait(buf, args.generation + 1, args.timeout,
                           lambda: point.running() and not point.fault(record))
                if row['ticks_per_second'] != frequency:
                    raise RuntimeError(f"clock mismatch after warm entry: {row}")
                result = dict(row, application='warm-reuse' if reuse else 'warm-reload',
                              seconds_to_ready=time.monotonic() - start,
                              running=current['running'], candidate=args.candidate)
                if args.probe_url:
                    after, elapsed, after_text = probe(args.probe_url, body, start, args.timeout)
                    count, first = difference(before, after)
                    result.update(seconds_to_first_token=elapsed, mismatches=count, first_difference=first,
                                  before_ids=before, after_ids=after, before_text=before_text, after_text=after_text,
                                  full_budget=len(before) == len(after) == budget)
                    if count or before_text != after_text or not result['full_budget']:
                        raise RuntimeError(f"candidate failed output comparison: {result}")
                result['vfio_reset_events'] = reset_events(trace, sample)
                if result['vfio_reset_events']:
                    raise RuntimeError('unexpected device reset')
                point.accept(record, running=args.candidate, generation=row['generation'],
                             reuse_weights=receipt['reuse_weights'])
            except BaseException:
                point.finish(record, True)
                raise
            print(json.dumps(result))


if __name__ == '__main__':
    main()
