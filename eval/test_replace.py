# SPDX-License-Identifier: MIT
"""The trusted host publishes complete images only to its own idle guest."""
from pathlib import Path
import mmap
import os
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
                  b'data: {"output_ids":[8,3],"meta_info":{"completion_tokens":2,"finish_reason":{"type":"length"}}}', b'data: [DONE]']
        tokens, elapsed = replace.read_probe(stream, 0)
        self.assertEqual(tokens, [8, 3])
        self.assertGreater(elapsed, 0)
        self.assertEqual(replace.difference(tokens, [8, 7, 1]), (2, 1))
        self.assertEqual(replace.difference(tokens, tokens), (0, None))
        with self.assertRaises(ValueError):
            replace.read_probe(stream[:2], 0)
