"""Device work of one Image run on a null device: counts, never time.

Runs the production Linux library (eval.linux_image.freeze) with every Driver
callback answered on the CPU. Kernel/COPY/flag callbacks are recorded per
retained program key; each launch (program mode 0 or 2) adds that program's
recorded work. The Linux path serves only hybrid Qwen3.5/3.8 and Flash Images,
with max_batch = 1. Readback cells stay zero, so data-dependent control (MTP
acceptance, Flash routing) follows the all-zero path. Work only the native
path issues (resets, page sizes, tiers, MMU writes, QMD push words) is absent
from this table, not zero. Host-only counts are not latency evidence.
"""
import argparse
from collections import Counter
import ctypes as C
import json
import mmap
import os
from pathlib import Path
import sys

from eval.linux_image import (ALLOC, AVAILABLE, COPY, EVENT, FLAG, KERNEL, LOAD, MOVEMENT, PATCH, PROGRAM,
                              SOURCE_READ, SYNC, U32, UPLOAD, Driver, Request)


class NullDevice:
    def __init__(self, room):
        self.room, self.names, self.programs, self.recording = room, {}, {}, None
        self.maps, self.table, self.kernels, self.error = [], Counter(), Counter(), None

    def _map(self, size):
        m = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | getattr(mmap, 'MAP_NORESERVE', 0))
        self.maps.append(m)
        return C.addressof(C.c_char.from_buffer(m))

    def allocate(self, size):
        self.table['allocate_bytes'] += size
        return self._map(size)

    def coherent(self, size):
        if size == 0:
            return self.room
        self.table['coherent_bytes'] += size
        return self._map(size)

    def upload(self, destination, source, size):
        self.table['upload_bytes'] += size
        C.memmove(destination, source, size)

    def load(self, ordinal, data, size, name, name_size):
        self.names[ordinal] = C.string_at(name, name_size).decode()

    def kernel(self, ordinal, parameters, size, grid, block, shared, cluster):
        self.recording['kernels'].append((self.names[ordinal], tuple(grid[:3]), tuple(block[:3]), shared,
                                          tuple(cluster[:3]), size))

    def copy(self, source, destination, size):
        self.recording['copies'].append(size)

    def flag(self, key, address, value, mode):
        if mode == 1:
            self.recording['publish'].append((address, value))
        elif mode == 0:
            self.recording['waits'] += 1
        else:
            self.table['wait_rebinds'] += 1

    def patch(self, key, port, source, destination, size):
        self.programs[key]['copies'][port] = size
        self.table['patches'] += 1

    def program(self, mode, key):
        if mode in (0, 4):
            if key not in self.programs:
                return 1
            if mode == 0:
                self.launch(key)
        elif mode == 1:
            self.recording = dict(kernels=[], copies=[], publish=[], waits=0)
        elif mode == 3:
            self.recording = None
        else:
            self.programs[key], self.recording = self.recording, None
            self.table['recorded_programs'] += 1
            self.launch(key)

    def launch(self, key):
        p = self.programs[key]
        self.table['compute_submissions'] += 1
        self.table['kernel_launches'] += len(p['kernels'])
        self.kernels.update(p['kernels'])
        self.table['copy_nodes'] += len(p['copies'])
        self.table['copy_bytes'] += sum(p['copies'])
        self.table['flag_waits'] += p['waits']
        self.table['flag_publishes'] += len(p['publish'])
        for address, value in p['publish']:  # the device's release, emulated on completion
            U32.from_address(address).value = value

    def movement(self, mode, source, destination, size):
        if mode == 0:
            self.table['move_copies'] += 1
            self.table['move_bytes'] += size
            C.memmove(destination, source, size)
        elif mode == 1:
            self.table['move_fences'] += 1

    def sync(self):
        pass

    def query(self):
        pass

    def available(self):
        return self.room

    def callback(self, kind, function):
        def call(*args):
            try:
                result = function(*args)
                return 0 if result is None else result
            except Exception as error:
                self.error = self.error or f'{function.__name__}: {error}'
                return 0 if kind in (ALLOC, AVAILABLE) else -1
        return kind(call)


def run(config, out, label, compute_units, max_threads, room, workers):
    """Mirror of eval.linux_image.worker with NullDevice in place of Cuda."""
    from tokenizers import Tokenizer
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in Path(config['corpus']).read_text().splitlines() if line.strip()]
    if config['tokenizer']:
        tokenizer = Tokenizer.from_file(config['tokenizer'])
    else:
        from kernels.capture.image.tokenizer_import import tokenizer_part
        tokenizer = Tokenizer.from_str(tokenizer_part(config['image']).decode('utf-8'))
    tokens = [(U32 * len(ids))(*ids) for row in rows for ids in [tokenizer.encode(row['text'], add_special_tokens=False).ids]]
    requests = (Request * len(rows))(*(Request(ids, len(ids), row['output_tokens']) for row, ids in zip(rows, tokens)))
    device = NullDevice(room)
    outputs = []

    def event(kind, index, token, position):
        if kind == 0:
            device.table['requests'] += 1
            outputs.append(0)
        elif kind == 1:
            device.table['output_tokens'] += 1
            outputs[-1] += 1

    callbacks = [device.callback(kind, function) for kind, function in
                 ((ALLOC, device.allocate), (UPLOAD, device.upload), (LOAD, device.load), (KERNEL, device.kernel),
                  (COPY, device.copy), (SYNC, device.sync), (PROGRAM, device.program), (EVENT, event))]
    extra_callbacks = [device.callback(kind, function) for kind, function in
                       ((PATCH, device.patch), (ALLOC, device.coherent), (FLAG, device.flag),
                        (SYNC, device.query), (MOVEMENT, device.movement))]
    disks = config.get('data_disks', [])
    source = open(disks[1]['path'], 'rb', buffering=0) if len(disks) > 1 else None
    source_bytes = os.path.getsize(disks[1]['path']) if source else 0
    def read_source(offset, target, size):
        return 0 if source and os.preadv(source.fileno(), [(C.c_ubyte*size).from_address(target)], offset) == size else -1
    source_read = device.callback(SOURCE_READ, read_source)
    available = device.callback(AVAILABLE, device.available)
    driver = Driver(*callbacks, compute_units, max_threads, *extra_callbacks,
                    workers, source_read, source_bytes, available)
    library = C.CDLL(config['library'])
    entry = library.modelos_linux_image_run
    entry.argtypes = [C.c_void_p, C.c_size_t, C.c_uint64, C.POINTER(Request), C.c_size_t, C.POINTER(Driver)]
    entry.restype = C.c_int
    image = config['image'].encode()
    result = dict(label=label, inputs=dict(image=config['image'], corpus=config['corpus'], compute_units=compute_units,
                                           max_threads=max_threads, room=room, workers=workers),
                  boundary=__doc__, complete=False, error=None, table={}, kernels=[])
    try:
        code = entry(image, len(image), os.path.getsize(config['image']), requests, len(requests), C.byref(driver))
        if code:
            raise RuntimeError(device.error or f'Image inference returned {code}')
        result['complete'] = len(outputs) == len(rows) and all(n == row['output_tokens'] for n, row in zip(outputs, rows))
    finally:
        if source:
            source.close()
        result['error'] = device.error
        result['table'] = dict(sorted(device.table.items()))
        result['kernels'] = [dict(name=name, grid=list(grid), block=list(block), shared=shared, cluster=list(cluster),
                                  parameter_bytes=size, launches=launches)
                             for (name, grid, block, shared, cluster, size), launches in
                             sorted(device.kernels.items(), key=lambda item: (-item[1], item[0]))]
        (out/'device-counts.json').write_text(json.dumps(result, indent=2)+'\n')
        print(f'| {label} | count |\n|---|---:|')
        for name, value in result['table'].items():
            print(f'| {name} | {value} |')
        print('\n| kernel | grid | block | shared | cluster | parameter bytes | launches |\n|---|---|---|---:|---|---:|---:|')
        for row in result['kernels']:
            print(f"| {row['name']} | {dims(row['grid'])} | {dims(row['block'])} | {row['shared']} | "
                  f"{dims(row['cluster'])} | {row['parameter_bytes']} | {row['launches']} |")
    return result


def dims(values):
    return 'x'.join(str(value) for value in values)


def labelled(counts):
    named = dict(counts['table'])
    for row in counts['kernels']:
        name = (f"kernel {row['name']} grid={dims(row['grid'])} block={dims(row['block'])} shared={row['shared']} "
                f"cluster={dims(row['cluster'])} parameters={row['parameter_bytes']}")
        named[name] = named.get(name, 0) + row['launches']
    return named


def compare(a, b):
    """Print only differing rows as numbers; the result never fails anything."""
    first, second = (json.loads(Path(path).read_text()) for path in (a, b))
    print(f"A: {first.get('label')}  B: {second.get('label')}")
    for name in sorted(set(first.get('inputs', {})) | set(second.get('inputs', {}))):
        if first.get('inputs', {}).get(name) != second.get('inputs', {}).get(name):
            print(f"input {name}: A={first.get('inputs', {}).get(name)} B={second.get('inputs', {}).get(name)}")
    left, right = labelled(first), labelled(second)
    names = sorted(set(left) | set(right))
    differ = [name for name in names if left.get(name, 0) != right.get(name, 0)]
    print('| row | A | B | B-A |\n|---|---:|---:|---:|')
    for name in differ:
        print(f'| {name} | {left.get(name, 0)} | {right.get(name, 0)} | {right.get(name, 0)-left.get(name, 0)} |')
    print(f'{len(names)-len(differ)} rows equal, {len(differ)} differ')
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest='command', required=True)
    counted = commands.add_parser('run', help='count one Image run on the null device')
    counted.add_argument('config', help="freeze() output, or the scene inputs freeze() takes (it builds the library)")
    counted.add_argument('out')
    counted.add_argument('--label', required=True)
    counted.add_argument('--compute-units', type=int, required=True, help="the target GPU's SM count")
    counted.add_argument('--max-threads', type=int, required=True, help="the target GPU's threads per SM")
    counted.add_argument('--room', type=int, required=True, help='bytes reported as available RAM and VRAM')
    counted.add_argument('--workers', type=int, required=True)
    compared = commands.add_parser('compare', help='print the rows that differ between two runs')
    compared.add_argument('a')
    compared.add_argument('b')
    args = parser.parse_args(argv)
    if args.command == 'compare':
        return compare(args.a, args.b)
    config = json.loads(Path(args.config).read_text())
    config = config.get('source_control', {}).get('inputs', config)
    if 'library' not in config:
        from eval.linux_image import freeze
        config = freeze(config, None)
    run(config, args.out, args.label, args.compute_units, args.max_threads, args.room, args.workers)
    return 0


if __name__ == '__main__':
    sys.exit(main())
