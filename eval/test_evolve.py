# SPDX-License-Identifier: MIT
import tempfile
import unittest
from pathlib import Path
from eval.evolve import cycle, registry
from eval.transactions import Transactions
from eval.test_transactions import FileUnit


class Evolution(unittest.TestCase):
    def test_accept_reject_and_compare_actual_input(self):
        with tempfile.TemporaryDirectory() as root:
            file = Path(root) / 'service'
            file.write_text('old')
            target = {'service': FileUnit(file)}
            with Transactions(Path(root)/'state', 'guest', target) as tx:
                def run(value, speeds):
                    def sample():
                        return dict(tokens_per_second=next(speeds), models=[[1, 2, 'test']],
                                    admitted=10, first_tokens=10, seconds=1, mean_ttft_s=.1, rejected=0,
                                    prompt_tokens=100, completion_tokens=100, start=dict.fromkeys(keys, 2),
                                    end=dict.fromkeys(keys, 2))
                    keys = 'admitted rejected prompt_tokens completion_tokens first_tokens ttft_ns'.split()
                    return cycle(tx, 1, sample, lambda before: [('service', 'write', {'value':value})], .05)
                self.assertTrue(run('good', iter([12, 15]))['kept'])
                self.assertEqual(file.read_text(), 'good')
                self.assertFalse(run('bad', iter([15, 13]))['kept'])
                self.assertEqual(file.read_text(), 'good')
                with self.assertRaises(StopIteration):
                    run('lost', iter([15]))
                self.assertEqual(file.read_text(), 'good')
                tx.rollback()
                self.assertEqual(file.read_text(), 'old')

    def test_plugin_cannot_replace_builtin(self):
        with self.assertRaises(ValueError):
            registry('http://localhost', 1, ['eval.units'])

    def test_runtime_actions_are_limited_by_the_running_image(self):
        from eval.evolve import bind
        adapters = registry('http://localhost', 1, [])
        bind(adapters, {'disk': {'actions': [['disk', 'patch']], 'dependencies': []}})
        self.assertEqual(adapters['disk'].actions, ('patch',))
        self.assertEqual(adapters['scheduler'].actions, ())
        self.assertEqual(adapters['tuning'].actions, ())
        with self.assertRaises(ValueError):
            bind(adapters, {'disk': {'actions': [], 'dependencies': ['missing']}})
