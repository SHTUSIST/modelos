#!/usr/bin/env python3
"""Pair each committed bench record with the previous one of the same point and runner.

    python3 -m eval.bench.history [--root DIR] [--summary] [--json]

Reads results/bench/<time>T<time>Z-*.json through paper_summary.collect, so a
receipt reused by several summaries counts once and records keep their original
job order. For each (point, runner, metric) with tpot_ms or ttft_ms p50, every
record is paired with the previous record. source_changed comes from
`git diff --quiet A B -- os models kernel kernels`, cached per commit pair; a
missing or unknown commit counts as changed.

--summary prints, per (point, runner, metric), the same-code spread. Records
with exit code 0 or none recorded and no partial or censored result are reduced
to one value per CI run (the median of that run's jobs, e.g. per-request
sample20 jobs). A stretch is at least six consecutive CI runs whose source did
not change; cv is the median over stretches of their coefficient of variation
(sample stdev / mean). smallest_change is 4 x cv, the change one run per arm can
show: two single runs differ by sqrt(2) x sigma, and (1.96 + 0.84) x sqrt(2) =
3.96 gives a two-sided 5% test with 80% power.

Report only: no verdicts, exit codes from comparisons, or files written.
"""
import argparse
import csv
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

from eval.bench import paper_summary as paper

METRICS = ('tpot_ms', 'ttft_ms')
SOURCE = ('os', 'models', 'kernel', 'kernels')
FACTOR = 4
MIN_RUN = 6
RECORD = re.compile(r'results/bench/2026\d{4}T\d{6}Z-[^/]*\.json$')
PAIR = ('point', 'runner', 'metric', 'commit', 'previous_commit', 'source_changed',
        'value', 'previous_value', 'ratio', 'exitcode', 'completed', 'partial', 'censored', 'baseline',
        'run_id', 'job')
SUMMARY = ('point', 'runner', 'metric', 'records', 'stretches', 'ci_runs', 'cv', 'cv_max', 'smallest_change')


def history(root):
    records, documents = paper.collect(root)
    runner = {source: doc.get('runner') for source, doc in documents}
    groups = {}
    for r in sorted(records, key=paper.order):
        reports = [s for s in r.get('reports', []) if RECORD.search(s)]
        if r['metric'] in METRICS and r['statistic'] == 'p50' and reports and paper.numeric(r['value']):
            rows = groups.setdefault((r['point'], runner.get(reports[0]), r['metric']), {})
            rows.setdefault(r.get('job'), r)  # one record per job
    return {key: list(rows.values()) for key, rows in groups.items()}


def changed(root, cache, a, b):
    if a and a == b:
        return False
    if not a or not b:
        return True
    if (a, b) not in cache:
        run = subprocess.run(['git', '-C', str(root), 'diff', '--quiet', a, b, '--', *SOURCE],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        cache[a, b] = run.returncode != 0
    return cache[a, b]


def pairs(root, groups):
    cache = {}
    for (point, runner, metric), rows in sorted(groups.items(), key=lambda g: tuple(map(str, g[0]))):
        previous = None
        for r in rows:
            value = r['value']
            prior = previous['value'] if previous else None
            yield dict(point=point, runner=runner, metric=metric, commit=r.get('commit'),
                previous_commit=previous.get('commit') if previous else None,
                source_changed=changed(root, cache, previous.get('commit'), r.get('commit')) if previous else None,
                value=value, previous_value=prior, ratio=round(value/prior, 4) if prior else None,
                exitcode=r.get('exitcode'), completed=(r.get('requests') or {}).get('complete'),
                partial=r.get('partial', False), censored=r.get('censored', False), baseline=r.get('baseline'),
                run_id=r.get('run_id'), job=r.get('job'))
            previous = r


def summary(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row['point'], row['runner'], row['metric']), []).append(row)
    for (point, runner, metric), rows in groups.items():
        stretches, current = [], []
        for row in rows:
            if row['source_changed'] is not False:
                stretches.append(current)
                current = []
            if row['exitcode'] in (0, None) and not row['partial'] and not row['censored']:
                if current and row['run_id'] and row['run_id'] == current[-1][0]:
                    current[-1][1].append(row['value'])
                else:
                    current.append((row['run_id'], [row['value']]))
        stretches = [[statistics.median(values) for _, values in s] for s in [*stretches, current]]
        stretches = [s for s in stretches if len(s) >= MIN_RUN and statistics.fmean(s)]
        cvs = [statistics.stdev(s)/statistics.fmean(s) for s in stretches]
        cv = statistics.median(cvs) if cvs else None
        yield dict(point=point, runner=runner, metric=metric, records=len(rows), stretches=len(stretches),
            ci_runs=sum(map(len, stretches)), cv=round(cv, 4) if cvs else None,
            cv_max=round(max(cvs), 4) if cvs else None,
            smallest_change=round(FACTOR*cv, 4) if cvs else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, default=paper.ROOT, help='Receipt tree and git checkout')
    parser.add_argument('--summary', action='store_true', help='Same-code spread per point, runner and metric')
    parser.add_argument('--json', action='store_true', help='JSON lines instead of CSV')
    args = parser.parse_args()
    rows = list(pairs(args.root, history(args.root)))
    rows, fields = (list(summary(rows)), SUMMARY) if args.summary else (rows, PAIR)
    if args.json:
        for row in rows:
            print(json.dumps(row))
    else:
        out = csv.DictWriter(sys.stdout, fields)
        out.writeheader()
        out.writerows(rows)


if __name__ == '__main__':
    main()
