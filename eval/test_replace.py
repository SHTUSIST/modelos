# SPDX-License-Identifier: MIT
"""The trusted host publishes complete images only to its own idle guest."""
from pathlib import Path
import mmap
import os
import shutil
import struct
import tempfile
import unittest

class WarmTransfer(unittest.TestCase):
    def test_ordered_transfer(self):
        from eval import replace
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'warm'
            argv = replace.attach(path)
            self.assertIn('ivshmem-plain,memdev=warm-os,master=on', argv)
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            with self.assertRaises(FileExistsError):
                replace.attach(path)
            with path.open('r+b') as file, mmap.mmap(file.fileno(), 0) as buf:
                self.assertEqual(buf[:8], b'MOSWARM1')
                for state in (0, 2, 3, 4, 5):
                    struct.pack_into('<Q', buf, 8, state)
                    with self.assertRaises(RuntimeError):
                        replace.publish(buf, b'candidate', 0, False)
                    self.assertEqual(buf[4096:4105], bytes(9))
                struct.pack_into('<QQ', buf, 8, 1, 3)
                with self.assertRaises(RuntimeError):
                    replace.publish(buf, b'candidate', 2, True)
                with self.assertRaises(ValueError):
                    replace.publish(buf, b'', 3, True)
                replace.publish(buf, b'candidate', 3, False)
                self.assertEqual(buf[4096:4105], b'candidate')
                self.assertEqual(struct.unpack_from('<QQQQ', buf, 8), (2, 3, 9, 0))
                with self.assertRaises(RuntimeError):
                    replace.publish(buf, b'overtake!', 3, True)
                self.assertEqual(buf[4096:4105], b'candidate')
                struct.pack_into('<QQ', buf, 8, 1, 4)
                self.assertEqual(replace.wait(buf, 4, 1)['generation'], 4)
                struct.pack_into('<Q', buf, 8, 5)
                with self.assertRaises(RuntimeError):
                    replace.wait(buf, 5, 1)
            os.chmod(path, 0o644)
            with self.assertRaises(PermissionError):
                with replace.channel(path):
                    self.fail("shared control file opened")

    def test_publish_only_the_receipted_build_and_unchanged_disks(self):
        from eval import replace
        from eval.build import metadata
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image, disk = root / 'vmlinux', root / 'weights.raw'
            image.write_bytes(b'new kernel')
            disk.write_bytes(b'read only weights')
            receipt = dict(scope='warm', cold='installed', candidate='next',
                           elf=metadata(image), writes_disks=False)
            output = [replace.disk_identity(disk)]
            self.assertEqual(replace.checked_image(receipt, 'installed', 'next', output), b'new kernel')
            with self.assertRaises(ValueError):
                replace.checked_image(receipt, 'other', 'next', output)
            disk.write_bytes(b'different')
            with self.assertRaises(ValueError):
                replace.checked_image(receipt, 'installed', 'next', output)
            image.write_bytes(b'another kernel')
            with self.assertRaises(ValueError):
                replace.checked_image(receipt, 'installed', 'next', [replace.disk_identity(disk)])

    def test_disk_identity_and_same_size_replacement(self):
        from eval import replace
        from eval.build import metadata
        import json
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            disk, other, image = root / 'disk', root / 'copy', root / 'image'
            disk.write_bytes(b'a')
            image.write_bytes(b'elf')
            replace.session(root / 'device', dict(pass_=True, repo='base'), [disk], root / 'control', root / 'log')
            rows = json.loads((root / 'device.json').read_text())['disks']
            receipt = dict(scope='warm', cold='base', candidate='new', elf=metadata(image), writes_disks=False)
            self.assertEqual(replace.checked_image(receipt, 'base', 'new', rows), b'elf')
            other.write_bytes(b'b')
            os.utime(other, ns=(0, disk.stat().st_mtime_ns))
            other.replace(disk)
            with self.assertRaises(ValueError):
                replace.checked_image(receipt, 'base', 'new', rows)

    def test_first_token_and_divergence(self):
        from eval import replace
        stream = [b'data: null', b'data: {"output_ids":[8],"meta_info":{"completion_tokens":1}}',
                  b'data: {"output_ids":[8,3],"text":"answer","meta_info":{"completion_tokens":2,"finish_reason":{"type":"length"}}}', b'data: [DONE]']
        tokens, elapsed, text = replace.read_probe(stream, 0)
        self.assertEqual((tokens, text), ([8, 3], 'answer'))
        self.assertGreater(elapsed, 0)
        self.assertEqual(replace.difference(tokens, [8, 7, 1]), (2, 1))
        self.assertEqual(replace.difference(tokens, tokens), (0, None))
        with self.assertRaises(ValueError):
            replace.read_probe(stream[:2], 0)

    def test_explicit_host_slot_is_not_a_guest_address(self):
        from eval.guest import warm_devices, SetupError
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            for n, kind in enumerate(('0x030000','0x040300')):
                address = path / ('0000:01:00.' + str(n))
                address.mkdir()
                (address / 'vendor').write_text('0x10de')
                (address / 'class').write_text(kind)
            self.assertEqual(warm_devices('0000:01:00.0', path), ('0000:01:00.0', '0000:01:00.1'))
            for bad in ('../0000:01:00.0', '0000:01:00.1', '0000:01:00.0,rombar=0'):
                with self.assertRaises(SetupError):
                    warm_devices(bad, path)
            (address / 'vendor').write_text('0x1234')
            with self.assertRaises(SetupError):
                warm_devices('0000:01:00.0', path)

    def test_unobserved_trace_cannot_report_zero_resets(self):
        from eval import replace
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / 'warm.trace'
            self.assertIsNone(replace.reset_sample(trace))
            trace.write_text('unrelated\n')
            self.assertIsNone(replace.reset_sample(trace))
            with trace.open('a') as out:
                out.write('vfio_pci_reset 0000:01:00.0\n')
            start = replace.reset_sample(trace)
            self.assertEqual(replace.reset_events(trace, start), [])
            with trace.open('a') as out:
                out.write('vCPU vfio_pci_reset_flr 0000:01:00.0\n')
            self.assertEqual(len(replace.reset_events(trace, start)), 1)
            trace.write_text('')
            self.assertIsNone(replace.reset_events(trace, start))

    def test_guest_reports_whole_replacement_intervals(self):
        from eval import replace
        raw = bytearray(4096)
        struct.pack_into("<QQ", raw, 8, replace.READY, 1)
        struct.pack_into('<8Q', raw, 64, 40, 65, 81, 110, 139, 171, 200, 210)
        row = replace.status(raw)
        self.assertEqual(row['guest_stage_ns'], dict(stage=25, drain=16, seal=29, enter=29, restore=32))
        self.assertEqual((row['reused_bytes'], row['read_bytes']), (200, 210))

    def test_cold_reference_shape_uses_the_same_text_and_budget(self):
        from eval import replace
        import json
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / 'corpus.jsonl'
            corpus.write_text(json.dumps(dict(text='short', input_ids=[1])) + '\n')
            with self.assertRaises(ValueError):
                replace.probe_body(corpus, None)
            with corpus.open('a') as out:
                print(json.dumps(dict(text='first', input_ids=[2] * 128)), file=out)
                print(json.dumps(dict(text='second', input_ids=[3] * 128)), file=out)
            request = json.loads(replace.probe_body(corpus, None))
            self.assertEqual((request['text'], request['sampling_params']['max_new_tokens']), ('first', 1))

    def test_checkpoint_requires_private_snapshot_storage(self):
        from eval.checkpoint import provision
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / 'cache.raw'
            drive.write_bytes(bytes(4096))
            cmd = ['-drive', f'if=none,id=cache,format=raw,file={drive}',
                   '-drive', 'if=none,id=model,format=raw,readonly=on,file=model.raw']
            overlays = provision(cmd, root)
            self.assertIn('format=qcow2', cmd[1])
            self.assertEqual(cmd[3], 'if=none,id=model,format=raw,readonly=on,file=model.raw')
            self.assertTrue(overlays[drive].exists())
            (root / 'warm-0.qcow2').unlink()
            cmd[1] = f'if=none,id=cache,format=raw,file={drive}'
            self.assertTrue(provision([*cmd, '-device', 'nvme,drive=model,serial=system'], root))
            for device in ('vfio-pci,host=0000:00:00.0', 'nvme,serial=empty', 'nvme-ns,drive=model'):
                with self.assertRaises(ValueError):
                    provision(['-device', device], root)

    @unittest.skipUnless(shutil.which('qemu-system-x86_64'), 'requires QEMU')
    def test_crashed_guest_recovers_by_snapshot_or_restart(self):
        from eval import checkpoint, replace
        import json
        import subprocess
        import threading
        import time

        def until(done):
            end = time.monotonic() + 20
            while not done():
                self.assertLess(time.monotonic(), end)
                time.sleep(.01)

        # Report a boot on port 0xe9, wait for a key, then triple fault.
        boot = bytes.fromhex('b042e6e931c0cd16fa31c08ed80f011ef07dcc').ljust(510, b'\0') + b'\x55\xaa'
        # Older versions save no controller. Newer ones refuse this feature.
        unsaved = ['-drive', 'if=none,id=other,format=raw,readonly=on,file=disk',
                   '-device', 'nvme,drive=other,serial=test,cmb_size_mb=1']
        for extra in ([], unsaved):
            with self.subTest(restart=bool(extra)), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                device, control, log = root / 'warm', root / 'control', root / 'log'
                (root / 'disk').write_bytes(boot.ljust(1 << 20, b'\0'))
                command = ['qemu-system-x86_64', '-nodefaults', '-no-reboot', '-display', 'none',
                           *replace.attach(device), '-drive', f'format=raw,file={root}/disk',
                           '-debugcon', f'file:{log}', '-qmp', f'unix:{control},server=on,wait=off', *extra]
                checkpoint.provision(command, root)
                boots = lambda: log.read_bytes().count(b'B') if log.exists() else 0
                with replace.channel(device) as buf, subprocess.Popen(command, cwd=root) as guest:
                    try:
                        until(lambda: control.exists() and boots())
                        buf[8] = replace.READY
                        replace.session(device, dict(pass_=True, repo='base'), [root / 'disk'], control, log)
                        receipt = device.with_suffix('.json')
                        fresh = json.loads(receipt.read_text())
                        with checkpoint.monitor(control, device, 20) as call:
                            point = checkpoint.Recovery(call, receipt, buf, 20)
                            record = point.begin(fresh)
                            self.assertEqual(record['undo']['tag'] is None, bool(extra))
                            self.assertEqual(boots(), 1)
                            buf[8] = replace.TRANSFERRING
                            call('human-monitor-command', **{'command-line': 'sendkey a'})
                            until(lambda: call('query-status')['status'] == 'shutdown')

                            def cold():
                                until(lambda: boots() == 2)
                                self.assertEqual(buf[8:replace.HEADER], bytes(replace.HEADER - 8))
                                buf[8] = replace.READY
                            owner = threading.Thread(target=cold)
                            if extra:
                                owner.start()
                            point.finish(record, True)
                            if extra:
                                owner.join()
                            self.assertEqual(json.loads(receipt.read_text()), dict(fresh, log_start=1))
                            self.assertEqual(boots(), 2 if extra else 1)
                            # Outside an update a crash ends QEMU again.
                            call('human-monitor-command', **{'command-line': 'sendkey a'})
                        guest.wait(20)
                    finally:
                        guest.kill()

    def test_publisher_may_die_between_any_two_steps(self):
        from eval import checkpoint, replace
        from itertools import count
        from unittest import mock

        class Dead(Exception):
            pass

        class Machine:
            """Model the QMP states observed in QEMU 10.2.1 and 11.2.0."""
            def __init__(self, generation, refusal):
                self.buf, self.saved, self.state, self.left = bytearray(replace.HEADER), {}, 'running', None
                self.published = False
                self.actions = dict(reboot='shutdown', shutdown='poweroff')
                self.ready(generation)
                self.receipt = dict(cold='cold', running='warm' if generation else 'cold', generation=generation,
                                    reuse_weights=not generation, log=__file__, log_start=0, refusal=refusal)

            def ready(self, generation):
                struct.pack_into('<QQ', self.buf, 8, replace.READY, generation)

            def step(self):
                if self.left is not None:
                    self.left -= 1
                    if self.left < 0:
                        raise Dead

            def store(self, path, record):
                self.step()
                self.receipt = record

            def call(self, command, **args):
                self.step()
                if command == 'query-status':
                    return dict(status=self.state, running=self.state == 'running')
                if command == 'set-action':
                    self.actions.update(args)
                elif command == 'stop' and self.state == 'running':
                    self.state = 'paused'
                elif command == 'system_reset':
                    assert self.actions['reboot'] == 'reset'
                    self.state = 'prelaunch'
                elif command == 'cont':
                    assert self.state != 'shutdown'
                    if self.state == 'prelaunch' and not self.buf[8]:
                        assert self.actions['reboot'] == 'reset'
                        self.ready(0)
                    self.state = 'running'
                elif command == 'human-monitor-command':
                    operation, tag = args['command-line'].split()
                    if operation == 'savevm':
                        self.saved[tag] = bytes(self.buf)
                    elif operation == 'loadvm':
                        assert self.state == 'prelaunch'
                        self.buf[:] = self.saved[tag]
                    else:
                        self.saved.pop(tag, None)
                    return ''
                return {}

        def update(machine, crash, commit):
            point = checkpoint.Recovery(machine.call, None, machine.buf, 1)
            record = point.begin(machine.receipt)
            machine.step()
            machine.published = True
            if crash:
                struct.pack_into('<Q', machine.buf, 8, replace.TRANSFERRING)
                machine.state = 'shutdown' if machine.actions['shutdown'] == 'pause' else 'gone'
            else:
                machine.ready(record['generation'] + 1)
            machine.step()
            if not crash:
                point.accept(record, running='next', generation=record['generation'] + 1, reuse_weights=False)
            point.finish(machine.receipt, not commit)

        for refusal, generation, crash, commit in [
                (r, g, c, k) for r in (None, 'unsaved') for g in (0, 3)
                for c, k in ((True, False), (False, False), (False, True))]:
            for first in count():
                machine = Machine(generation, refusal)
                before = dict(machine.receipt)
                with mock.patch.object(checkpoint, 'store', machine.store), mock.patch('builtins.print'):
                    machine.left = first
                    try:
                        update(machine, crash, commit)
                        finished = True
                    except Dead:
                        finished = False
                        # The first rollback dies as well, one step later each time.
                        for second in count():
                            if 'undo' not in machine.receipt:
                                break
                            machine.left = second
                            rollback = machine.receipt['undo']['phase'] != 'committing'
                            try:
                                checkpoint.Recovery(machine.call, None, machine.buf, 1).finish(machine.receipt, rollback)
                            except Dead:
                                # A guest that was reset has no image to commit.
                                if machine.state == 'prelaunch':
                                    self.assertEqual(machine.receipt['undo']['phase'], 'pending')
                with self.subTest(refusal=refusal, generation=generation, crash=crash, commit=commit, first=first):
                    after = machine.receipt
                    self.assertEqual((machine.state, after['generation']),
                                     ('running', replace.status(machine.buf)['generation']))
                    self.assertEqual(machine.actions, dict(reboot='shutdown', shutdown='poweroff'))
                    if after['running'] != 'next':
                        cold = dict(before, running='cold', generation=0, reuse_weights=True)
                        # Faults of a removed image stay with it, also if a rollback was repeated.
                        self.assertEqual(after['log_start'], os.path.getsize(__file__) if machine.published else 0)
                        # Before publication there is nothing to restart.
                        self.assertIn(dict(after, log_start=0), [before, cold] if refusal and machine.published else [before])
                if finished:
                    break

    def test_guest_fault_waits_for_the_update(self):
        from eval import checkpoint, replace
        from eval.process import GuestFaultWatch, GuestFault
        import json
        import time
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            disk, log, receipt = root / 'disk', root / 'log', root / 'warm.json'
            disk.touch()
            log.touch()
            replace.session(root / 'warm', dict(pass_=True, repo='base'), [disk], root / 'control', log)
            fresh = json.loads(receipt.read_text())

            def fault():
                with log.open('a') as out:
                    out.write('ROLE_EXCEPTION halted\n')
                time.sleep(.5)

            pending = dict(fresh, undo=dict(tag=None, previous=fresh, phase='pending'))
            for outcome in (dict(fresh, log_start=22), dict(pending, undo=dict(pending['undo'], phase='retained'))):
                log.write_text('')
                checkpoint.store(receipt, pending)
                watch = GuestFaultWatch(log, receipt).start()
                try:
                    # The publisher may be gone. Record the fault and keep the machine.
                    fault()
                    self.assertTrue(json.loads((root / 'guest-fault.json').read_text())['update_pending'])
                    with self.assertRaises(GuestFault):
                        checkpoint.store(receipt, outcome)
                        time.sleep(.5)
                        # Recovery finished. Only a new fault belongs to this image.
                        self.assertTrue(outcome['log_start'])
                        fault()
                finally:
                    watch.close()
            # A fault held for the update command fails the update.
            log.write_text('serving\n')
            checkpoint.store(receipt, pending)
            fault()
            update = dict(pending, undo=dict(pending['undo'], log_start=8))
            with self.assertRaisesRegex(RuntimeError, 'ROLE_EXCEPTION'):
                checkpoint.Recovery(None, receipt, None, 1).accept(update, generation=1)
            self.assertEqual(json.loads(receipt.read_text()), pending)

    def test_status_names_the_recovery_method(self):
        from eval import replace
        import json
        import subprocess
        import sys
        with tempfile.TemporaryDirectory() as tmp:
            device, disk = Path(tmp) / 'warm.bin', Path(tmp) / 'disk'
            replace.attach(device)
            disk.touch()
            for refusal, method in ((None, 'checkpoint'), ('a VFIO device', 'restart')):
                device.with_suffix('.json').unlink(missing_ok=True)
                replace.session(device, dict(pass_=True, repo='base'), [disk], 'control', 'log', refusal)
                row = json.loads(subprocess.check_output([sys.executable, '-m', 'eval.replace', device]))
                self.assertEqual((row['recovery'], row['checkpoint_refusal'], row['update']), (method, refusal, None))
