# SPDX-License-Identifier: MIT
"""Undo one image publication from a snapshot, or by restarting the cold image."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import tempfile
import time

from eval import replace
from eval.process import GUEST_FATAL_MARKERS


def unsupported(command):
    """Name a device that rules out a snapshot. blocked() asks the running QEMU about the rest."""
    for arg in command:
        driver, *options = arg.split(',')
        if driver.startswith('vfio-'):
            return 'a VFIO device keeps state that QEMU cannot save'
        # QEMU saves one namespace, created by the controller's own drive.
        # Saving a controller without one crashes QEMU 11.2.
        if driver == 'nvme-ns' or driver == 'nvme' and not any(o.startswith('drive=') for o in options):
            return 'an NVMe controller needs its own drive= and no other namespace'
    return None


def provision(command, root):
    """Leave immutable disks untouched. Preserve writable outputs in qcow2."""
    if reason := unsupported(command):
        raise ValueError(reason)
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


def blocked(call):
    """Ask QEMU, not its version, which device state it cannot save."""
    reasons = call('query-migrate').get('blocked-reasons')
    return 'QEMU cannot save this guest: ' + '; '.join(reasons) if reasons else None


class Recovery:
    """The mailbox lock serializes the machine state, control receipt and image."""
    def __init__(self, call, path, buf, timeout):
        self.call, self.path, self.buf, self.timeout = call, path, buf, timeout

    def snapshot(self, operation, tag):
        if len(tag) != 32 or any(c not in '0123456789abcdef' for c in tag):
            raise ValueError('invalid snapshot name')
        message = self.call('human-monitor-command', **{'command-line': f'{operation} {tag}'})
        if message.strip():
            raise RuntimeError(message)

    def running(self):
        return self.call('query-status')['running']

    def holds(self, generation):
        """A refused image leaves its predecessor in service."""
        row = replace.status(self.buf)
        return row['state'] in (replace.READY, replace.REJECTED) and row['generation'] == generation

    def serves(self, generation):
        return self.holds(generation) and self.running()

    def keep(self, pending):
        """Pause a crashed guest while an update is pending. -no-reboot ends QEMU."""
        self.call('set-action', reboot='shutdown', shutdown='pause' if pending else 'poweroff')

    def begin(self, current):
        if 'undo' in current:
            raise RuntimeError('commit or roll back the previous change first')
        if not self.serves(current['generation']):
            raise RuntimeError('guest is not serving the receipt generation')
        tag = None if current.get('refusal') or blocked(self.call) else secrets.token_hex(16)
        printed = Path(current['log']).stat().st_size
        record = dict(current, undo=dict(tag=tag, previous=current, phase='pending', log_start=printed))
        store(self.path, record)
        try:
            if tag:
                self.call('stop')
                self.snapshot('savevm', tag)
            self.keep(True)
        finally:
            self.call('cont')
        return record

    def fault(self, record):
        """Find a fatal line since the update began. The launcher leaves it to this command."""
        with open(record['log'], 'rb') as log:
            log.seek(record['undo']['log_start'])
            printed = log.read()
        return next((m for m in GUEST_FATAL_MARKERS if m.encode() in printed), None)

    def accept(self, record, **changes):
        if marker := self.fault(record):
            raise RuntimeError(f'candidate reported {marker}')
        retained = dict(record, **changes, undo=dict(record['undo'], phase='retained'))
        store(self.path, retained)
        self.keep(False)
        # A guest that crashed before this point is paused. Undo it.
        if not self.serves(record['generation'] + 1):
            raise RuntimeError('candidate stopped serving before it was accepted')

    def finish(self, record, rollback):
        undo = record['undo']
        settled = dict(undo['previous'], log_start=record['log_start'])
        if rollback:
            if undo['phase'] == 'committing':
                raise RuntimeError('commit already started')
            # The controller may have stopped the guest and died before publication.
            if self.holds(settled['generation']) and self.call('query-status')['status'] == 'paused':
                self.call('cont')
            if not self.serves(settled['generation']):
                settled = self.recover(record)
            self.keep(False)
            store(self.path, settled)
            self.release(undo)
        else:
            if undo['phase'] not in ('retained', 'committing'):
                raise RuntimeError('cannot commit an unverified image')
            self.keep(False)
            if not self.serves(record['generation']):
                raise RuntimeError('guest is not serving the receipt generation')
            store(self.path, dict(record, undo=dict(undo, phase='committing')))
            self.release(undo)
            store(self.path, {k: v for k, v in record.items() if k != 'undo'})

    def release(self, undo):
        if undo['tag']:
            self.snapshot('delvm', undo['tag'])

    def reset(self):
        """Even a snapshot cannot resume a crashed guest before a reset."""
        # Firmware may reset again during a restart. Let it.
        self.call('set-action', reboot='reset')
        if self.call('query-status')['status'] == 'prelaunch':
            return
        self.call('system_reset')
        end = time.monotonic() + self.timeout
        while self.call('query-status')['status'] != 'prelaunch':
            if time.monotonic() > end:
                raise TimeoutError('QEMU did not reset the guest')
            time.sleep(.01)

    def recover(self, record):
        """Return the receipt of the image that serves afterwards. May be repeated."""
        undo = dict(record['undo'], phase='pending')
        tag, previous = undo['tag'], undo['previous']
        row = replace.status(self.buf)
        # Only an earlier, interrupted restart leaves the mailbox like this.
        restarted = (not tag and row['generation'] == 0
                     and row['state'] in (replace.OFFLINE, replace.READY) and self.running())
        if not restarted:
            self.keep(True)
            self.call('stop')
            # Faults printed so far belong to the image being removed.
            record = dict(record, undo=undo, log_start=Path(record['log']).stat().st_size)
            store(self.path, record)
            self.reset()
            if tag:
                # Never resume a partial load or release its only recovery point.
                self.snapshot('loadvm', tag)
                self.keep(True)
            else:
                print('Restarting the cold image. Guest RAM and GPU memory are lost.', file=sys.stderr)
                self.buf[8:replace.HEADER] = bytes(replace.HEADER - 8)
            self.call('cont')
        if not tag:
            replace.wait(self.buf, 0, self.timeout, self.running)
            previous = dict(previous, running=previous['cold'], generation=0, reuse_weights=True)
        elif not self.serves(previous['generation']):
            raise RuntimeError('snapshot does not serve the receipt generation')
        return dict(previous, log_start=record['log_start'])
