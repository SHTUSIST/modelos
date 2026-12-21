# SPDX-License-Identifier: MIT
"""One retained whole-machine undo point for a private, migratable QEMU guest."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import tempfile


def provision(command, root):
    """Leave immutable disks untouched. Preserve writable outputs in qcow2."""
    if any(arg.startswith(('vfio-', 'nvme,')) for arg in command):
        raise ValueError('device has no verified snapshot support')
    overlays = {}
    for i, option in enumerate(command):
        if option != '-drive':
            continue
        args = command[i + 1].split(',')
        if 'readonly=on' in args:
            continue
        paths = [Path(a[5:]).resolve() for a in args if a.startswith('file=')]
        if len(paths) != 1 or 'format=raw' not in args or paths[0] in overlays:
            raise ValueError('expected a unique raw writable drive')
        source = paths[0]
        target = root.resolve() / f'warm-{i}.qcow2'
        if ',' in str(target):
            raise ValueError('invalid overlay path')
        target.touch(mode=0o600, exist_ok=False)
        subprocess.run(['qemu-img', 'create', '-q', '-f', 'qcow2', '-F', 'raw',
                        '-b', source, target], check=True)
        overlays[source] = target
        args[args.index('format=raw')] = 'format=qcow2'
        command[i + 1] = ','.join(f'file={target}' if a.startswith('file=') else a for a in args)
    if not overlays:
        raise ValueError('missing snapshot storage')
    return overlays


def store(path, record):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode='w') as f:
        try:
            json.dump(record, f, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
            os.replace(f.name, path)
            fd = os.open(path.parent, os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            Path(f.name).unlink(missing_ok=True)


def validate(row, generation):
    if row['state'] != 1 or row['generation'] != generation:
        raise RuntimeError('checkpoint generation or readiness mismatch')


@contextmanager
def monitor(endpoint, device, timeout):
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(timeout)
        sock.connect(str(endpoint))
        with sock.makefile('rb') as reader:
            if 'QMP' not in json.loads(reader.readline()):
                raise RuntimeError('missing QMP greeting')

            def call(command, **args):
                sock.sendall(json.dumps(dict(execute=command, arguments=args)).encode() + b'\n')
                while True:
                    line = reader.readline()
                    if not line:
                        raise ConnectionError('monitor disconnected')
                    reply = json.loads(line)
                    if 'event' not in reply:
                        break
                if 'error' in reply:
                    raise RuntimeError(reply['error'])
                return reply['return']

            call('qmp_capabilities')
            shared = call('qom-get', path='/objects/warm-os', property='mem-path')
            if not device.samefile(shared):
                raise RuntimeError('monitor belongs to another guest')
            yield call


class Checkpoint:
    """The mailbox lock serializes the snapshot, control receipt and image."""
    def __init__(self, call, path, status):
        self.call, self.path, self.status = call, path, status

    def command(self, operation, tag):
        if len(tag) != 32 or any(c not in '0123456789abcdef' for c in tag):
            raise ValueError('invalid snapshot name')
        message = self.call('human-monitor-command', **{'command-line': f'{operation} {tag}'})
        if message.strip():
            raise RuntimeError(message)

    def begin(self, current):
        if 'undo' in current:
            raise RuntimeError('commit or roll back the previous change first')
        if not self.call('query-status')['running']:
            raise RuntimeError('guest is not running')
        validate(self.status(), current['generation'])
        tag = secrets.token_hex(16)
        record = dict(current, undo=dict(tag=tag, previous=current, phase='preparing'))
        store(self.path, record)
        try:
            self.call('stop')
            validate(self.status(), current['generation'])
            self.command('savevm', tag)
            record['undo']['phase'] = 'pending'
            store(self.path, record)
        finally:
            self.call('cont')
        return record

    def accept(self, record, **changes):
        validate(self.status(), record['generation'] + 1)
        store(self.path, dict(record, **changes, undo=dict(record['undo'], phase='retained')))

    def finish(self, record, rollback):
        undo = record['undo']
        if rollback:
            if undo['phase'] == 'committing':
                raise RuntimeError('commit already started')
            if undo['phase'] == 'preparing':
                # Publication requires a durable pending receipt. The controller
                # may have stopped the guest before savevm completed.
                validate(self.status(), record['generation'])
                if not self.call('query-status')['running']:
                    self.call('cont')
                store(self.path, undo['previous'])
                return
            self.call('stop')
            # Never resume a partial load or release its only recovery point.
            self.command('loadvm', undo['tag'])
            previous = undo['previous']
            validate(self.status(), previous['generation'])
            self.call('cont')
            store(self.path, previous)
        else:
            if undo['phase'] not in ('retained', 'committing'):
                raise RuntimeError('cannot commit an unverified image')
            validate(self.status(), record['generation'])
            store(self.path, dict(record, undo=dict(undo, phase='committing')))
        self.command('delvm', undo['tag'])
        if not rollback:
            store(self.path, {k: v for k, v in record.items() if k != 'undo'})
