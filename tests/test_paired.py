"""Paired resident windows: their schedule, and statistics on recorded receipts."""
import json
import math
import statistics
import unittest
from pathlib import Path

from eval import paired
from eval.counters import FIELDS

ROOT = Path(__file__).resolve().parents[1]
# Two guests, each parked and woken five times in a row with one 128-token
# request after every wake (scene activation-modelos-qwen).
ACTIVATION = ('20261203T040006Z-735c31710-modelos-g485.json',
              '20261203T050006Z-7e87b877c-modelos-g485.json')


def activation_ttft(name):
    data = json.loads((ROOT / 'results/bench' / name).read_text())
    scene = next(s for s in data['scenes'] if s.get('scene') == 'activation-modelos-qwen')
    return [s['observed'][0]['ttft_ms'] for s in scene['measurements']['activation']['samples']]


def index_rows(*ids):
    rows = {}
    for line in (ROOT / 'results/index.jsonl').read_text().split('\n'):
        if line.strip():
            row = json.loads(line)
            if row.get('id') in ids:
                rows[row['id']] = row
    return [rows[i] for i in ids]


def with_values(rows, metric, values):
    for row, number in zip(rows, values):
        row['measurements'] = {metric: number}
    return rows


class PairedSchedule(unittest.TestCase):
    def test_each_arm_takes_each_block_position_equally_often(self):
        rows = paired.windows('c.jsonl', blocks=4, aa_blocks=2, warmup=1,
                              incumbent={'policy_object': {'bytes': 1}}, candidate={'policy_object': {'bytes': 2}})
        self.assertEqual(len(rows), 1 + 2 * 4 + 4 * 4)
        self.assertEqual([r['discard'] for r in rows], [True] + [False] * 24)
        self.assertEqual({r['arm'] for r in rows[1:9]}, {'A1', 'A2'})
        for arm in ('A', 'B'):
            self.assertEqual(sorted(i % 4 for i, r in enumerate(rows[9:]) if r['arm'] == arm),
                             [0, 0, 1, 1, 2, 2, 3, 3])
        self.assertTrue(all((r['policy_object'] == {'bytes': 2}) == (r['arm'] == 'B') for r in rows))
        named = paired.windows('c.jsonl', blocks=1, aa_blocks=0, warmup=0, candidate={'policy': 'lru'})
        self.assertEqual([(r['arm'], r['policy']) for r in named], [('A', None), ('B', 'lru'), ('B', 'lru'), ('A', None)])


class PairedStatistics(unittest.TestCase):
    def test_linear_drift_cancels_inside_every_block(self):
        rows = paired.windows('c.jsonl', blocks=4)
        with_values(rows, 'tpot_p50_ms', [8.0 * math.exp(0.01 * i) for i in range(len(rows))])
        metric = paired.report(rows, metrics=('tpot_p50_ms',))['metrics']['tpot_p50_ms']
        for side in ('candidate_minus_incumbent', 'incumbent_a_a'):
            self.assertEqual(len(metric[side]['blocks']), 4 if side == 'candidate_minus_incumbent' else 2)
            for block in metric[side]['blocks']:
                self.assertAlmostEqual(block['delta'], 0, places=12)
        self.assertAlmostEqual(metric['drift_percent_per_window'], 100 * math.expm1(0.01), places=9)

    def test_a_true_difference_is_recovered_under_drift(self):
        rows = paired.windows('c.jsonl', blocks=4)
        with_values(rows, 'tpot_p50_ms', [8.0 * math.exp(0.01 * i) * (1.05 if r['arm'] == 'B' else 1)
                                          for i, r in enumerate(rows)])
        side = paired.report(rows, metrics=('tpot_p50_ms',))['metrics']['tpot_p50_ms']['candidate_minus_incumbent']
        self.assertEqual(side['n'], 4)
        self.assertAlmostEqual(side['mean_percent'], 5.0, places=9)
        self.assertAlmostEqual(side['sd_log'], 0, places=12)

    def test_a_position_effect_is_reported_apart_from_the_difference(self):
        rows = paired.windows('c.jsonl', blocks=4)
        # The middle two windows of every block run 2% slower, whatever their arm.
        with_values(rows, 'tpot_p50_ms', [8.0 * (1.02 if i and (i - 1) % 4 in (1, 2) else 1)
                                          for i in range(len(rows))])
        metric = paired.report(rows, metrics=('tpot_p50_ms',))['metrics']['tpot_p50_ms']
        self.assertAlmostEqual(metric['candidate_minus_incumbent']['mean_percent'], 0, places=9)
        self.assertAlmostEqual(metric['candidate_minus_incumbent']['position_percent'], 2.0, places=9)
        self.assertAlmostEqual(metric['incumbent_a_a']['position_percent'], 2.0, places=9)

    def test_recorded_park_wake_series_gives_the_hand_computed_a_a_numbers(self):
        for name in ACTIVATION:
            ttft = activation_ttft(name)
            self.assertEqual(len(ttft), 5)
            rows = with_values(paired.windows('c.jsonl', blocks=0, aa_blocks=1, warmup=1),
                               'ttft_p50_ms', ttft)
            metric = paired.report(rows, metrics=('ttft_p50_ms',))['metrics']['ttft_p50_ms']
            logs = [math.log(v) for v in ttft]
            delta = (logs[2] + logs[3]) / 2 - (logs[1] + logs[4]) / 2
            block = metric['incumbent_a_a']['blocks'][0]
            self.assertAlmostEqual(block['delta'], delta, places=12)
            self.assertEqual(metric['incumbent_a_a']['n'], 1)
            self.assertIsNone(metric['incumbent_a_a']['t95_percent'])
            self.assertAlmostEqual(metric['warmup_percent'][0],
                                   100 * math.expm1(logs[0] - statistics.median(logs[1:])), places=9)

    def test_recorded_same_commit_alternation_gives_the_hand_computed_interval(self):
        auto1, fixed1, auto2, fixed2 = index_rows(
            'bench-flash-share-strata-r2-auto-ab-1', 'bench-flash-share-strata-r2-fixed450-ab-1',
            'bench-flash-share-strata-r2-auto-ab-2', 'bench-flash-share-strata-r2-fixed450-ab-2')
        self.assertEqual(len({r['commit'] for r in (auto1, fixed1, auto2, fixed2)}), 1)
        tpot = lambda r: r['values']['measurements']['measurements']['tpot_p50_ms']
        deltas = [math.log(tpot(fixed1) / tpot(auto1)), math.log(tpot(fixed2) / tpot(auto2))]
        result = paired.interval(deltas)
        mean = sum(deltas) / 2
        half = 12.706 * statistics.stdev(deltas) / math.sqrt(2)
        self.assertAlmostEqual(result['mean'], mean, places=12)
        self.assertAlmostEqual(result['t95'][0], mean - half, places=12)
        self.assertAlmostEqual(result['t95'][1], mean + half, places=12)
        self.assertLessEqual(result['bootstrap95'][0], result['bootstrap95'][1])


class PairedCounters(unittest.TestCase):
    def test_per_step_value_is_the_recorded_snapshot_difference(self):
        (row,) = index_rows('perfaudit-20261110-prompt-inclusive-expert-routes')
        before = next(p for p in row['profiles_before'] if p['instance'] == 2)['engine_profile']
        after = next(p for p in row['instance_profiles'] if p['instance'] == 2)['engine_profile']
        # Wire 11: a field at array index i is present when mask bit i is set
        # (eval/counters.py decode); steps is index 2, step_elapsed_ns index 3.
        self.assertEqual((before[0], after[0], before[1] >> 2 & 3, after[1] >> 2 & 3), (11, 11, 3, 3))
        window = dict(instance=2, profiles=dict(before=row['profiles_before'], after=row['instance_profiles']))
        self.assertEqual(paired.value(window, 'step_elapsed_ns/steps'),
                         (after[3] - before[3]) / (after[2] - before[2]))

    def test_an_instance_missing_from_a_snapshot_gives_no_value(self):
        (row,) = index_rows('perfaudit-20261110-prompt-inclusive-expert-routes')
        window = dict(instance=2, profiles=dict(before=[], after=row['instance_profiles']))
        self.assertIsNone(paired.value(window, 'step_elapsed_ns/steps'))
        self.assertTrue(all(v is None for v in paired.counter_delta(window).values()))
        self.assertEqual(set(paired.counter_delta(window)), set(FIELDS))


class PairedRecords(unittest.TestCase):
    def test_a_refused_or_waiting_arm_measures_no_arm(self):
        rows = with_values(paired.windows('c.jsonl', blocks=1, aa_blocks=0, warmup=0),
                           'tpot_p50_ms', [8.0, 8.1, 8.2, 8.3])
        # The PolicyObject route's refusal (os/server/serve.rs).
        rows[1]['attach'] = dict(status=200, body='{"accepted":false,"error":3}')
        # An object accepted while a Step was in flight waits for its boundary.
        rows[2]['attach'] = dict(status=200, body='{"accepted":true,"installed":false}')
        rows[3]['policy_reply'] = dict(accepted=False, error=3)
        result = paired.report(rows, metrics=('tpot_p50_ms',))
        self.assertEqual(result['unattached'], [r['label'] for r in rows[1:]])
        self.assertIsNone(paired.value(rows[1], 'tpot_p50_ms'))
        self.assertIsNone(result['metrics']['tpot_p50_ms']['candidate_minus_incumbent']['blocks'][0]['delta'])

    def test_the_report_holds_numbers_and_no_verdict(self):
        rows = with_values(paired.windows('c.jsonl', blocks=2), 'tpot_p50_ms', [8.0] * 17)
        keys = set()
        def walk(value):
            if isinstance(value, dict):
                keys.update(value); [walk(v) for v in value.values()]
            elif isinstance(value, list):
                [walk(v) for v in value]
        walk(paired.report(rows, metrics=('tpot_p50_ms',)))
        self.assertFalse(keys & {'pass_', 'passed', 'regression', 'winner', 'better', 'significant', 'accept'})


if __name__ == '__main__':
    unittest.main()
