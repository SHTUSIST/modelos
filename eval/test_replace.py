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
            self.assertIn('ivshmem-plain,memdev=warm-os', argv)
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
            replace.session(root / 'device', dict(pass_=True, repo='base'), [disk])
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
    def test_running_qemu_refuses_unsaved_device_before_checkpoint(self):
        from eval import checkpoint, replace
        import json
        import subprocess
        import time
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            device, control, disk = root / 'warm', root / 'control', root / 'disk'
            disk.write_bytes(bytes(1 << 20))
            command = ['qemu-system-x86_64', '-nodefaults', '-display', 'none',
                       *replace.attach(device, checkpoint=True),
                       '-drive', f'if=none,id=system,format=raw,file={disk}',
                       # Older versions save no controller. Newer ones refuse this feature.
                       '-device', 'nvme,drive=system,serial=test,cmb_size_mb=1',
                       '-qmp', f'unix:{control},server=on,wait=off']
            checkpoint.provision(command, root)
            current = dict(generation=0)
            checkpoint.store(root / 'receipt', current)
            with replace.channel(device) as buf, subprocess.Popen(command) as guest:
                try:
                    buf[8] = replace.READY
                    end = time.monotonic() + 10
                    while not control.exists() and time.monotonic() < end:
                        time.sleep(.01)
                    with checkpoint.monitor(control, device, 10) as call:
                        point = checkpoint.Checkpoint(call, root / 'receipt', lambda: replace.status(buf))
                        with self.assertRaisesRegex(RuntimeError, 'QEMU cannot save this guest: .*(nvme|CMB)'):
                            point.begin(current)
                    self.assertEqual(json.loads((root / 'receipt').read_text()), current)
                finally:
                    guest.kill()

    def test_checkpoint_gate_rejects_undurable_or_foreign_state(self):
        from eval.checkpoint import validate
        for row in [dict(state=1, generation=4), dict(state=2, generation=3)]:
            with self.assertRaises(RuntimeError):
                validate(row, 3)
        validate(dict(state=1, generation=3), 3)

    def test_no_candidate_publication_without_a_checkpoint_monitor(self):
        from eval import replace
        import json
        import subprocess
        import sys
        with tempfile.TemporaryDirectory() as tmp:
            device = Path(tmp) / 'warm.bin'
            replace.attach(device)
            with replace.channel(device) as buf:
                buf[8] = replace.READY
            disk = Path(tmp) / 'disk'
            disk.touch()
            for refusal in (None, 'old QEMU'):
                device.with_suffix('.json').unlink(missing_ok=True)
                replace.session(device, dict(pass_=True, repo='base'), [disk], refusal and 'control', refusal)
                run = subprocess.run([sys.executable, '-m', 'eval.replace', device,
                                      '--generation', '0', '--candidate', 'next'], capture_output=True)
                self.assertIn((refusal or 'no checkpoint monitor').encode(), run.stderr)
            with replace.channel(device) as buf:
                self.assertEqual(replace.status(buf)['state'], replace.READY)
                self.assertEqual(buf[4096:4104], bytes(8))
