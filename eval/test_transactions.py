# SPDX-License-Identifier: MIT
"""Exercise the journal against real filesystem changes, including abrupt exit."""
import json
import os
from pathlib import Path
import tempfile
import unittest

from eval.transactions import Transactions


class FileUnit:
    actions = ('write',)

    def __init__(self, path, requires=()):
        self.path, self.requires = path, requires

    def prepare(self, action, payload):
        return {'old': self.path.read_text()}

    def apply(self, action, payload, undo):
        self.path.write_text(payload['value'])
        if payload.get('crash'):
            os._exit(31)
        if payload.get('fail'):
            raise ValueError('partial write')

    def undo(self, action, undo):
        self.path.write_text(undo['old'])


    def restored(self, action, undo):
        return self.path.read_text() == undo["old"]


class TransactionsTest(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.directory = Path(root.name)
        self.file = self.directory / 'data'
        self.file.write_text('old')
        self.units = {'disk': FileUnit(self.file), 'model': FileUnit(self.file, ('disk',))}
        self.journal = self.directory / 'state'
        self.change = [('model', 'write', {'value': 'model'}), ('disk', 'write', {'value': 'disk'})]

    def open(self):
        return Transactions(self.journal, 'guest', self.units)

    def test_dependency_order_reverse_undo_and_rejected_trial_preserves_prior(self):
        with self.open() as tx:
            self.assertTrue(tx.run(self.change, lambda: self.file.read_text() == 'model'))
            self.assertFalse(tx.run([('disk','write',{'value':'other'})], lambda: False))
            self.assertEqual(self.file.read_text(), 'model')
        with self.open() as tx:
            tx.rollback()
            self.assertEqual(self.file.read_text(), 'old')
            with self.assertRaises(ValueError):
                tx.rollback()

    def test_partial_write_and_evaluation_exception(self):
        with self.open() as tx:
            with self.assertRaises(ZeroDivisionError):
                tx.run(self.change, lambda: 1 / 0)
            self.assertEqual(self.file.read_text(), 'old')
            self.change[0][2]['fail'] = True
            with self.assertRaisesRegex(ValueError, 'partial write'):
                tx.run(self.change, lambda: True)
            self.assertEqual(self.file.read_text(), 'old')

    def test_process_death_before_apply_returns(self):
        child = os.fork()
        if child == 0:
            with self.open() as tx:
                self.change[0][2]['crash'] = True
                tx.run(self.change, lambda: True)
            os._exit(2)
        self.assertEqual(os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]), 31)
        self.assertEqual(self.file.read_text(), 'model')
        self.assertEqual(len(json.loads(self.journal.read_text())['pending']), 2)
        with self.open():
            self.assertEqual(self.file.read_text(), 'old')

    def test_fences(self):
        with self.open() as tx:
            with self.assertRaises(BlockingIOError), self.open():
                self.fail()
            with self.assertRaises(ValueError):
                tx.run(self.change + [('disk', 'erase', {})], lambda: True)
        self.units['disk'].requires = ('model',)
        with self.assertRaises(ValueError), self.open():
            self.fail()

    def test_failed_inverse_retained_and_wrong_guest_refused(self):
        with self.open() as tx:
            tx.run(self.change, lambda: True)
            self.file.unlink()
            self.file.mkdir()
            with self.assertRaises(IsADirectoryError):
                tx.rollback()
        self.file.rmdir()
        with self.assertRaises(ValueError), Transactions(self.journal, 'other', self.units):
            self.fail()
        with self.open():
            self.assertEqual(self.file.read_text(), 'old')

    def test_successive_keeps_have_separate_undo_points(self):
        with self.open() as tx:
            tx.run(self.change, lambda: True)
            tx.run([('disk', 'write', {'value':'last'})], lambda: True)
            tx.rollback()
            self.assertEqual(self.file.read_text(), 'model')
            tx.rollback()
            self.assertEqual(self.file.read_text(), 'old')

    def test_apply_cannot_rewrite_the_registered_inverse(self):
        class Mutator(FileUnit):
            def apply(self, action, payload, undo):
                super().apply(action, payload, undo)
                undo['old'] = 'corrupted'
        self.units['disk'] = Mutator(self.file)
        with self.open() as tx:
            tx.run(self.change, lambda: True)
        with self.open() as tx:
            tx.rollback()
        self.assertEqual(self.file.read_text(), 'old')

    def test_rollback_all_resumes_after_interrupted_undo(self):
        with self.open() as tx:
            tx.run(self.change, lambda: True)
            tx.run([('disk', 'write', {'value': 'latest'})], lambda: True)
        class Stop(FileUnit):
            def undo(self, action, undo):
                super().undo(action, undo)
                os._exit(42)
        child = os.fork()
        if not child:
            self.units['disk'] = Stop(self.file)
            with self.open() as tx:
                tx.rollback_all()
            os._exit(3)
        self.assertEqual(os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]), 42)
        with self.open() as tx:
            self.assertFalse(tx.data['retained'])
            self.assertEqual(self.file.read_text(), 'old')

    def test_silent_undo_failure_blocks_until_readback(self):
        class NoWrite(FileUnit):
            def undo(self, action, undo):
                undo['old'] = self.path.read_text()
        self.units['disk'] = NoWrite(self.file)
        with self.open() as tx:
            with self.assertRaisesRegex(RuntimeError, 'readback'):
                tx.run(self.change, lambda: False)
            self.assertEqual(tx.data['pending'][0][2]['old'], 'old')
        self.units['disk'] = FileUnit(self.file)
        with self.open():
            self.assertEqual(self.file.read_text(), 'old')
