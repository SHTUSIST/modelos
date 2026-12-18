#!/usr/bin/env python3
"""The two-hour paper suite. --dry-run reads existing receipts; it never boots.

Run from an execution worktree: python3 eval/bench/suite.py --out /absolute/new-dir
Budget censoring is recorded separately from completing the frozen experiment.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from eval.result import save
from eval.bench import bench
from eval.bench.stages import FIELDS as STAGE_FIELDS, SCENES as M1_SCENES, collect as collect_stages
from tools.paths import paths

PARTS = {"RQ1": 2700, "RQ4": 1500, "RQ2": 900, "RQ3": 900, "RQ5-M1": 900}
SOURCE = ('os', 'models', 'kernel', 'kernels')
BATCHES = {"RQ1-small": "RQ1", "RQ1-large": "RQ1", **{p: p for p in PARTS if p != "RQ1"}}
ONCE = Path(os.environ.get('MODELOS_EVIDENCE', '/workspaces/modelos/evidence'))/'baseline-once'/os.environ.get('MODELOS_BASELINE_CAMPAIGN', 'remaining-20261204')


def once_marker(name, selection=None):
    suffix = '-'+selection if selection and selection != name else '-declared-disk' if name == 'cold-start-27b-sglang-sample20' else ''
    marker = ONCE/bench.manifest()[name].get('baseline_campaign', '')/(name+suffix+'.json')
    if marker.is_file():
        attempted = json.loads(marker.read_text()).get('commit')
        if attempted:
            cfg = scene(name)
            revision = subprocess.check_output(['git', '-C', str(ROOT), 'log', '-1', '--format=%h', '--',
                str(bench.scene_path(name).relative_to(ROOT)), 'eval/guest.py',
                'eval/stock.py',
                *(['eval/source_control.py', cfg['source_control']['module'].replace('.', '/')+'.py']
                  if cfg.get('source_control') else ['eval/perf.py', 'eval/lifecycle.py']),
                *(a['path'].replace('bench/', 'eval/bench/', 1) for a in cfg.get('artifacts', [])
                  if a['path'].startswith('bench/scripts/'))], text=True).strip()
            if subprocess.run(['git', '-C', str(ROOT), 'merge-base', '--is-ancestor', revision, attempted], capture_output=True).returncode == 1:
                return marker.with_name(marker.stem+'-'+revision+'.json')
    return marker


def receipts(prior=()):
    found = {}
    for line in (ROOT / "results/index.jsonl").read_text().split('\n'):
        if not line.strip():
            continue
        row = json.loads(line)
        name = row.get("bench", {}).get("experiment", row.get("case", ""))
        found.setdefault(name.removesuffix("-window300"), []).append(row)
    for report in prior:
        for part in report.get('parts', {}).values():
            for job in part['jobs']:
                if job.get('job'):
                    for name in [job['selection']] if job.get('selection') else job['points']:
                        found.setdefault(name.removesuffix("-window300"), []).append(dict(id=Path(job['job']).name,
                            scene=job['points'][0],
                            selection=job.get('selection'),
                            raw_data=job.get('raw_data'), commit=report.get('commit'),
                            runner=report.get('runner'), run_url=report.get('run_url'), run_id=report.get('run_id'),
                            censored=job.get('censored'), missing_outputs=job.get('missing_outputs'),
                            stages=job.get('stages'), stage_fields=job.get('stage_fields'),
                            stages_attempted=job.get('stages_attempted'),
                            values={'pass': job.get('exitcode') == 0}))
    return found


def scene(name):
    return bench.substitute(json.loads(bench.scene_path(name).read_text()), bench.data())


def absolute(value):
    return str(ROOT / "eval" / value) if value.startswith("bench/") else value


def timing(names, history):
    """Latest measured setup/traffic boundary, including submission and build."""
    for name in names:
        for row in reversed(history.get(name.removesuffix("-window300"), [])):
            job = paths["jobs"] / row["id"]
            request = next((job / path for path in ("requests-config.json", "window-0-config.json",
                "client-start.json", "cold-0/client-start.json") if (job / path).is_file()), None)
            if request is None:
                continue
            ready = json.loads(request.read_text())["end"]
            suffix = row["id"].rsplit("-", 1)[-1]
            if not suffix.isdigit():
                continue
            done = job / "done.json"
            if not done.exists():
                continue
            result = json.loads(done.read_text())
            end = result["end"]
            return dict(job=str(job), setup_s=round(ready-int(suffix)/1e9, 3),
                        before_job_start_s=round(result['start']-int(suffix)/1e9, 3),
                        job_start_to_ready_s=round(ready-result['start'], 3),
                        traffic_and_teardown_s=round(end-ready, 3),
                        boundary=f"submission (build/queue included) to {request.relative_to(job)}; remainder through final done includes traffic, subsequent cold guests and teardown")
    return dict(setup_s=None, traffic_and_teardown_s=None, boundary="no observed setup boundary")


def passed(name, row):
    """A successful, complete observation; an attempt alone is never success."""
    if row.get('values', {}).get('pass') is not True or row.get('censored') or row.get('missing_outputs'):
        return False
    if row.get('missing_outputs') == [] and row.get('censored') is False:
        return True
    cfg = scene(Path(row.get('scene') or row.get('bench', {}).get('scene') or name).name.removesuffix('.json'))
    if (cfg.get('lifecycle') or {}).get('windows'):
        return not outputs(cfg, paths['jobs']/row['id'])
    if row['values'].get('strata_baseline', {}).get('pass_') is True:
        return True
    if name in M1_SCENES or name.endswith(('-sessions20', '-linux-image-sample20')) or name.startswith('w2-'):
        return not outputs(cfg, paths['jobs']/row['id'])
    measured = row['values'].get('measurements')
    if measured is None:
        path = paths['jobs']/row['id']/'perf-done.json'
        try:
            measured = json.loads(path.read_text())
        except (OSError, ValueError):
            return False
    if not isinstance(measured, dict):
        return False
    samples = measured.get('cold_start') or measured.get('lifecycle')
    if samples:
        field = 'qemu_to_first_ns' if measured.get('cold_start') else 'activation_to_first_ns'
        cfg = cfg.get('lifecycle') if 'engine' not in cfg else cfg
        expected = cfg.get('cold_start', cfg.get('lifecycle', {})).get('samples', 5)
        return len(samples) == expected and all(r.get('completed') is True and r.get(field) is not None for r in samples)
    while isinstance(measured.get('measurements'), dict):
        measured = measured['measurements']
    if measured.get('closed_loops'):
        return all(r.get('protocol_completed') and r.get('client_ttft_s') is not None
                   and r.get('client_stream_tail_s') is not None for r in measured['closed_loops'])
    return (not measured.get('partial') and bool(measured.get('requests'))
        and measured.get('complete') == measured['requests']
        and all(measured.get(k) is not None for k in ('ttft_p50_ms', 'ttft_p99_ms', 'tpot_p50_ms', 'tpot_p99_ms'))
        and (not name.startswith('rq1-') or (measured.get('scaled_slo') or {}).get('attainment') is not None))


def plan(history):
    jobs = {part: [] for part in PARTS}
    reused = []

    def add(part, names, seconds, window=10, vendor=False):
        if isinstance(names, str):
            names = [names]
        if vendor and (rows := [r for r in history.get(names[0].removesuffix("-window300"), []) if not r.get('selection') and passed(names[0], r)]):
            for r in rows if names[0] in M1_SCENES else rows[-1:]:
                reused.append(dict(part=part, scene=names[0], receipt=r["id"],
                               raw_data=r.get("raw_data"), commit=r.get("commit"), pass_=r.get("values", {}).get("pass"),
                               **{k: r[k] for k in ('runner', 'run_url', 'run_id', 'censored', 'missing_outputs', 'stages', 'stage_fields', 'stages_attempted') if k in r}))
            return
        if vendor and os.environ.get('RUNNER_NAME') in ('modelos-g485', 'modelos-lab') and os.environ['RUNNER_NAME'] != bench.manifest()[names[0]].get('baseline_runner', 'modelos-g485'):
            return
        jobs[part].append(dict(names=names, limit_s=seconds, window_s=window,
                               vendor=vendor, timing=timing(names, history)))

    for fixed in ("", "-fixed"):
        add("RQ1", [f"rq1-count-{n}{fixed}-modelos" for n in (2, 4, 6, 8)]
            + [f"rq1-rate-{r}{fixed}-modelos" for r in ("0_125", "0_25", "1", "2", "4")]
            + [f"rq1-slo-{s}{fixed}-modelos" for s in ("0_5", "0_3")]
            + [f"rq1-count-{n}{fixed}-modelos" for n in (12, 16)], 690 if fixed else 510)
    add("RQ1", [f"rq1-large-count-{n}-modelos-sample20" for n in (2, 4, 6, 8)], 660, window=None)
    for model in ("27b", "flash"):
        add("RQ4", f"agentx-{model}-modelos-sample20", 900 if model == 'flash' else 540, window=None)
        floor = jobs['RQ4'][-1]
        shapes = ('128/128-c1', '2048/128-c1', '128/128-c16') if model == '27b' else ('sharegpt-c1', 'sharegpt-c4')
        jobs['RQ4'].extend(dict(floor, selection=f'rq4-{model}-{shape}', limit_s=540 if model == '27b' else 840) for shape in shapes)
        add("RQ5-M1", f"rq5-{model}-modelos-sample20", 900 if model == 'flash' else 540, window=None)
        add("RQ2", f"cold-start-{model}-modelos-sample20", 210 if model == "27b" else 180, window=None)
        add("RQ2", f"activation-modelos-{model}", 300, window=None)
    add("RQ2", "agentx-flash-modelos-sessions20", 210, window=None)
    for model in ("27b", "flash"):
        for mechanism in ("copy", "pages", "faults", "counters"):
            for state in ("off", "on"):
                add("RQ3", f"rq3-{mechanism}-{model}-{state}-sample20",
                    420 if model == 'flash' and mechanism == 'copy' else
                    90 if state == 'off' and mechanism == 'copy' and os.environ.get('RUNNER_NAME') != 'modelos-lab' else 70, window=2)
    for model in ("flash", "27b"):
        for state in ("on", "no-priority", "no-preemption"):
            add("RQ3", f"rq3-chat-{model}-{state}-sample20", 240, window=None)
    for state in ('off', 'on'):
        add("RQ3", f"rq3-budget-large-{state}-sample20", 420, window=None)
    for name, entry in bench.manifest().items():
        if part := entry.get('baseline_part'):
            cfg = scene(name)
            add(part, name, 1740 if 'source_control' in cfg else cfg.get('whole_run_timeout_s', 1200),
                window=None, vendor=True)
    return jobs, reused


def hourly_jobs(batch, jobs, history):
    """Reserve complete job caps for missing points in the existing hourly slot."""
    part = BATCHES[batch]
    items = jobs[part]
    if batch == 'RQ1-small':
        items = items[:2] + [j for j in items if j.get('vendor')]
    elif batch == 'RQ1-large':
        items = [j for j in items[2:] if not j.get('vendor')]
    if part == 'RQ4':
        points = []
        for item in items:
            name = item['names'][0]
            if item.get('selection'):
                points.append(item)
            elif not item.get('vendor') and name.startswith('agentx-'):
                model = '27b' if '27b' in name else 'flash'
                points.extend(dict(item, selection=f'w2-{model}-{variant}-rate-{rate:g}',
                    limit_s=420 if model == 'flash' else 300)
                    for variant in ('1x', 'in2x', 'out2x') for rate in (.125, .25, .5, 1, 2, 4))
                points.extend(dict(item, selection=label, limit_s=1740) for label in
                    (name, name.replace('-sample20', '-sessions20')))
            elif name in ('agentx-27b-vllm-sample20', 'agentx-27b-sglang-sample20'):
                points.extend(dict(item, selection=w['label']) for w in scene(name)['lifecycle']['windows'])
            else:
                points.append(item)
        items = points
    elif part == 'RQ2':
        items = [point for item in items for point in
                 ([dict(item, selection=f'flash-sessions-{n}') for n in (1, 2, 4)]
                  if item['names'] == ['agentx-flash-modelos-sessions20'] else [item])]
    revision = subprocess.check_output(['git', '-C', str(ROOT), 'log', '-1', '--format=%H', '--',
        'os', 'models', 'kernel'], text=True).strip() if part == 'RQ1' else None
    current = {}
    candidates = []
    for item in items:
        if item.get('vendor') and once_marker(item['names'][0], item.get('selection')).exists():
            continue
        if os.environ.get('RUNNER_NAME') == 'modelos-lab' and ('flash' in item['names'][0]
                or bench.data()['strata_pack']['path'] in [a['path'] for a in scene(item['names'][0]).get('artifacts', [])]):
            continue
        if part in ('RQ4', 'RQ5-M1') and not item.get('vendor') and '27b' in item['names'][0] and os.environ.get('RUNNER_NAME') == 'modelos-g485':
            continue
        def priority(name):
            rows = history.get(name, [])
            if part == 'RQ4' and name.startswith('w2-'):
                rows = [r for r in rows if Path(r.get('scene') or r.get('bench', {}).get('scene') or item['names'][0]).stem == item['names'][0]]
            complete = False
            for row in rows:
                if not passed(name, row):
                    continue
                if not item.get('vendor') and name.startswith(('rq1-count-2-', 'rq1-count-8-', 'rq1-large-')):
                    commit = row.get('commit')
                    if commit not in current:
                        current[commit] = bool(commit) and subprocess.run(['git', '-C', str(ROOT),
                            'merge-base', '--is-ancestor', revision, commit], capture_output=True).returncode == 0
                    if not current[commit]:
                        continue
                complete = True
                break
            last = max((int(r['id'].rsplit('-', 1)[-1]) if r.get('id', '').rsplit('-', 1)[-1].isdigit()
                        else len(rows) for r in rows), default=0)
            if part == 'RQ1':
                core = not (name.startswith(('rq1-count-2-', 'rq1-count-8-', 'rq1-rate-0_125-', 'rq1-large-'))
                    and '-fixed-' not in name)
            elif part == 'RQ4':
                core = (0 if item.get('vendor') and name.startswith('w2-') else
                        1 if item.get('vendor') and name.startswith('agentx-') else 2)
            elif part == 'RQ2':
                # Reserve the full baseline cap before short native/session jobs.
                core = (0 if item.get('vendor') and name.startswith('activation-27b-') else
                        1 if item.get('vendor') and name.startswith('cold-start-') else 2)
            elif part == 'RQ5-M1':
                core = 0 if 'linux-image' in name else 1 if not item.get('vendor') else 2
            else:
                core = 0
            return complete, core, bool(rows), last
        if part == 'RQ1' and not item.get('vendor'):
            names = item['names']
            name = min(names, key=priority)
            item = dict(item, names=[name], rotating_points=names, timing=timing([name], history))
            if batch == 'RQ1-small':
                item['window_s'] = 7.6
            else:
                item['limit_s'] = 1740
        if part == 'RQ5-M1' and item['names'][0].startswith('rq5-') and (not item.get('vendor') or 'linux-image' in item['names'][0]):
            item = dict(item, limit_s=1740)
        order = priority(item.get('selection', item['names'][0]))
        if not item.get('vendor') or not order[0]:
            candidates.append((order, item))
    selected, deferred, remaining = [], [], 1740
    for _, item in sorted(candidates, key=lambda entry: entry[0]):
        if item['limit_s'] <= remaining:
            selected.append(item)
            remaining -= item['limit_s']
        else:
            deferred.append(item)
    return selected, deferred


def session_rows(source, n):
    rows = [json.loads(line) for line in Path(source).read_text().splitlines() if line.strip()]
    sessions, tails = {}, [None] * n
    for row in rows:
        session = row['prefix_group']
        if session not in sessions:
            lane = len(sessions) % n
            sessions[session] = lane
            if tails[lane]:
                row['after'] = [*row.get('after', []), tails[lane]]
        lane = sessions[session]
        row['client'] = f'session-{lane}'
        tails[lane] = row['case_id']
    return rows


def prepare(item, out, real_traffic=False):
    """Only parameter changes to existing scenes and original request prefixes."""
    names = item["names"]
    cfg = scene(names[0])
    selection = item.get('selection', '')
    if selection.startswith('rq4-'):
        if selection.startswith('rq4-27b-'):
            cfg = scene('qwen38-27b-nvfp4-modelos')
            shape, batch = selection.removeprefix('rq4-27b-').split('-c')
            cfg.update(closed_shapes=[[shape, int(batch)]], closed_repeats=1, figure_point=selection)
        else:
            n = int(selection.rsplit('-c', 1)[1])
            cfg = scene(f'flash-sharegpt-{n}client'+('s' if n > 1 else ''))
            cfg['scene']['windows'] = [dict(label=selection, corpus=absolute(cfg['corpus']),
                timeout_ms=cfg['request_timeout_ms'])]
        return cfg
    if item.get('vendor'):
        if item.get('selection'):
            mode = cfg['lifecycle']
            mode['windows'] = [w for w in mode['windows'] if w['label'] == item['selection']]
            cfg['corpus'] = mode['corpus'] = mode['windows'][0]['corpus']
        if names == ['agentx-flash-strata-sessions20']:
            target = out/'flash-strata-sessions-1.jsonl'
            target.write_text(''.join(json.dumps(r)+'\n' for r in session_rows(absolute(cfg['corpus']), 1)))
            cfg['corpus'] = cfg['lifecycle']['corpus'] = str(target)
            cfg['artifacts'].append(dict(path=str(target), immutable=True))
            cfg['boundary'] += ' RQ2 N=1: the same session-tail serialization as native flash-sessions-1; all original turns, gaps and request lengths retained.'
        return cfg
    if 'source_control' in cfg:
        return cfg
    cfg.update(closed_repeats=1, open_repeats=1)
    if cfg.get("cold_start"):
        cfg["cold_start"]["samples"] = 1 if real_traffic else 3
    if names[0] in ("activation-modelos-27b", "activation-modelos-flash"):
        cfg["scene"]["activation_samples"] = 1
    windows = []
    for name in names:
        point = scene(name)
        mode=point.get('scene') or point.get('lifecycle', {})
        if not point.get('scene') and not mode.get('recorded_replay'):
            continue
        source = Path(absolute(point["corpus"]))
        rows = [json.loads(line) for line in source.read_text().split('\n') if line.strip()]
        if item["window_s"] is not None:
            duration = item["window_s"] / (2 * float(name.split('-')[2].replace('_', '.'))
                if real_traffic and name.startswith('rq1-rate-') else 1)
            rows = [r for r in rows if r.get("arrival_ns", 0) < duration*1e9]
        target = out / (name+".jsonl")
        target.write_text("".join(json.dumps(r)+"\n" for r in rows))
        cfg.setdefault("artifacts", []).append(dict(path=str(target), immutable=True))
        windows.append(dict(label=name, corpus=str(target), slo=mode.get("slo"),
                            timeout_ms=point.get('request_timeout_ms', 120000)))
        if len(names) > 1:
            windows[-1]['instances'] = {key: point['scene'].get(key) or {} for key in
                ('model_names', 'model_instances', 'source_copies', 'instance_classes', 'vram_shares')}
    if windows:
        cfg["corpus"] = windows[0]["corpus"]
        if cfg.get('lifecycle'):
            cfg['lifecycle']['corpus']=windows[0]['corpus']
        else:
            cfg["scene"]["windows"] = windows
        if len(names) > 1:
            cfg['scene'].pop('model_instances', None)
    if names[0].endswith("-sessions20"):
        mode = cfg['scene']
        cfg.pop('session_sample_manifest', None)
        cfg['result_metrics'] = dict(requests='values.measurements.measurements.windows.measurements.request_timings',
            sessions='values.measurements.measurements.windows.measurements.jobs.sessions',
            throughput='values.measurements.measurements.windows.measurements.jobs.jobs_per_hour_per_gpu')
        mode['windows'] = []
        for n in (1, 2, 4):
            rows = session_rows(windows[0]["corpus"], n)
            target = out / f"flash-sessions-{n}.jsonl"
            target.write_text("".join(json.dumps(r)+"\n" for r in rows))
            cfg["artifacts"].append(dict(path=str(target), immutable=True))
            mode['windows'].append(dict(label=f"flash-sessions-{n}", corpus=str(target),
                source_corpus=absolute(scene(names[0])['corpus']), concurrent_clients=n,
                timeout_ms=cfg['request_timeout_ms'], closed_clients=True, window_s=15 if real_traffic else 30))
    if names[0].startswith("agentx-") and "modelos" in names[0] and not names[0].endswith("-sessions20"):
        model = "27b" if "27b" in names[0] else "flash"
        if real_traffic:
            cfg.setdefault("build_options", []).append("--trace")
        # Replay one original source prefix at every rate. W2's frozen
        # corpora are Poisson at 1 rps; scaling arrivals preserves that process.
        source_window = 2 if real_traffic else 10
        budget = scene('rq3-budget-large-on-sample20')['scene']
        logical = next(key for key, name in budget['model_names'].items() if name == cfg['scene']['model'])
        for variant in ('1x', 'in2x', 'out2x'):
            source = ROOT/'eval/bench/corpora'/f'sharegpt-{variant}-{model}.jsonl'
            rows = [json.loads(line) for line in source.read_text().split('\n') if line.strip()]
            slo = dict(budget['slo'], models={rows[0]['model_id']: budget['slo']['models'][logical]})
            for rate in (.125, .25, .5, 1, 2, 4):
                label = f'w2-{model}-{variant}-rate-{rate:g}'
                target = out/(label+'.jsonl')
                scaled = [dict(r, arrival_ns=round(r['arrival_ns']/rate)) for r in rows if r['arrival_ns'] < source_window*1e9]
                target.write_text(''.join(json.dumps(r)+'\n' for r in scaled))
                cfg['artifacts'].append(dict(path=str(target), immutable=True))
                cfg['scene']['windows'].append(dict(label=label, corpus=str(target),
                    source_corpus=str(source), poisson_rate=rate, source_window_s=source_window,
                    closed_clients=False, slo=slo, timeout_ms=cfg.get('request_timeout_ms', 120000)))
        session_name = f"agentx-{model}-modelos-sessions20"
        session = scene(session_name)
        cfg["artifacts"].extend(session["artifacts"])
        cfg["scene"]["windows"].append(dict(label=session_name, corpus=absolute(session["corpus"]),
            timeout_ms=session["request_timeout_ms"], closed_clients=session["scene"]["closed_clients"]))
        if item.get('selection'):
            cfg['scene']['windows'] = [w for w in cfg['scene']['windows'] if w['label'] == item['selection']]
            cfg['corpus'] = cfg['scene']['windows'][0]['corpus']
    if real_traffic:
        cfg.pop('closed_shapes', None)
        if cfg.get('lifecycle'):
            cfg['lifecycle'].pop('closed_shapes', None)
    mode = cfg.get('scene') or cfg.get('lifecycle') or {}
    if selection and mode.get('windows'):
        mode['windows'] = [w for w in mode['windows'] if w['label'] == selection]
        cfg['corpus'] = mode['windows'][0]['corpus']
    cfg["boundary"] = (cfg.get("boundary", "") +
        " Quote565 suite: original request lengths; arrival prefix only; one repeat. "
        "W2 source-prefix arrivals are divided by the labelled Poisson rate. "
        "Session windows retain every sessions20 turn and tool gap; session tails serialize admission to the labelled client count. "
        f"Each session window observes {15 if real_traffic else 30} seconds, retaining interrupted snapshots and all planned turns as the jobs denominator; partial windows are not completed runs. "
        "Consecutive windows share the boot and its cache state. Budget termination is censored, not completion.")
    if len(names) > 1:
        cfg['boundary'] += " Retained copies require matching source, creation class and placement quota, with drained requests; changed copies are unloaded and recreated. Published unloaded/live=0 is required before reusing their capacity. Base quotas are restored then reapplied. Warm state is not a cold-state equivalence claim. Original per-point response limits and input/output lengths are retained."
    return cfg


def processes(job):
    result = subprocess.run(["pgrep", "-f", re.escape(str(job))], capture_output=True, text=True)
    return [int(p) for p in result.stdout.split() if int(p) != os.getpid()]


def kill(pids, sig):
    for pid in pids:
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            pass


def group(pid, sig):
    try:
        os.killpg(pid, sig)
    except ProcessLookupError:
        pass


def outputs(cfg, job):
    """Account for figure inputs, independently of the performance verdict."""
    job, missing = Path(job), []
    if not cfg.get('corpus'):
        cfg = cfg.get('lifecycle') or cfg

    def read(name):
        path = job/name
        try:
            return json.loads(path.read_text())
        except (OSError, ValueError) as error:
            missing.append(f'{path}: {error}')
            return {}

    def fields(row, names, label):
        missing.extend(f'{label}.{name}' for name in names if row.get(name) is None)

    def replay(window, stem):
        label = window.get('label', stem)
        try:
            planned = [json.loads(line) for line in Path(absolute(window['corpus'])).read_text().split('\n') if line.strip()]
        except (KeyError, OSError, ValueError) as error:
            missing.append(f'{label}: planned corpus: {error}')
            return
        measured = read(stem+'.json')
        fields(measured, ('requests', 'complete', 'ttft_p50_ms', 'ttft_p99_ms',
                         'tpot_p50_ms', 'tpot_p99_ms'), label)
        if not planned or measured.get('partial') or measured.get('requests') != len(planned):
            missing.append(label+': full planned request accounting')
        raw = job/(stem+'-observed.jsonl')
        # The initial replay historically uses observed.jsonl; windows use the stem.
        if stem == 'requests' and not raw.exists():
            raw = job/'observed.jsonl'
        try:
            observed = [json.loads(line) for line in raw.read_text().split('\n') if line.strip()]
        except (OSError, ValueError) as error:
            observed = []
            missing.append(f'{raw}: {error}')
        if len(observed) != len(planned) or {r.get('case_id') for r in observed} != {r['case_id'] for r in planned}:
            missing.append(label+': every planned request observation')
        for row in observed:
            fields(row, ('case_id', 'input_tokens', 'output_tokens', 'complete', 'done_offset_ns'),
                   label+'/'+str(row.get('case_id')))
            if row.get('complete'):
                fields(row, ('ttft_ms', 'tpot_ms'), label+'/'+str(row.get('case_id')))
        roles = {r.get('model_id') for r in planned}
        if roles in ({'rq3-chat', 'rq3-agent'}, {'rq3-chat-06b', 'rq3-agent-27b'}):
            models = {r['model_id']: r for r in measured.get('models') or []}
            fields(models.get(next(r for r in roles if r.startswith('rq3-chat')), {}), ('due_to_first_p99_ms',), label+'.chat')
            fields(models.get(next(r for r in roles if r.startswith('rq3-agent')), {}), ('requests', 'complete'), label+'.agent')
        if window.get('slo'):
            fields(measured.get('scaled_slo') or {}, ('attainment', 'requests'), label+'.scaled_slo')
        if any(r.get('prefix_group') for r in planned):
            jobs = measured.get('jobs') or {}
            fields(jobs, ('jobs_per_hour_per_user', 'jobs_per_hour_per_gpu'), label+'.jobs')
            sessions = {r['prefix_group'] for r in planned if r.get('prefix_group')}
            actual = jobs.get('sessions') or []
            if {r.get('session') for r in actual} != sessions:
                missing.append(label+': every planned session')
            for row in actual:
                fields(row, ('planned_turns', 'complete_turns', 'miss'), label+'/'+str(row.get('session')))
                if row.get('complete'):
                    fields(row, ('completion_time_s',), label+'/'+str(row.get('session')))
            timings = measured.get('request_timings') or []
            if len(timings) != len(planned) or {r.get('case_id') for r in timings} != {r['case_id'] for r in planned}:
                missing.append(label+': per-turn session timings')

    if cfg.get('source_control', {}).get('module') == 'eval.linux_image':
        result = read('source-control/data/done.json')
        fields(result, ('tpot_ns', 'cpu_cycles', 'threads', 'interrupts', 'same_image_linux', 'kernel_text_bytes', 'kernel_modules_text_bytes'), 'RQ5.Linux')
        if not result.get('complete'):
            missing.append('RQ5.Linux: complete original requests')
        planned = [json.loads(line) for line in Path(absolute(cfg['source_control']['inputs']['corpus'])).read_text().split('\n') if line.strip()]
        actual = result.get('requests') or []
        if [row.get('case_id') for row in actual] != [row['case_id'] for row in planned]:
            missing.append('RQ5.Linux: every original request')
        for row, source in zip(actual, planned):
            fields(row, ('tpot_ns', 'cpu_cycles', 'threads_end', 'interrupts'), 'RQ5.Linux/'+source['case_id'])
            if len(row.get('output_ids', [])) != source['output_tokens']:
                missing.append('RQ5.Linux: complete output '+source['case_id'])
        return missing
    perf = read('perf-done.json')
    if any(w.get('label', '').startswith('rq5-') for w in cfg.get('scene', {}).get('windows', [])):
        fields(perf, ('cpu_cycles', 'threads', 'interrupts', 'kernel_text_bytes'), 'RQ5.ModelOS')
    if cfg.get('cold_start'):
        samples = read('cold-start.json').get('samples') or []
        if len(samples) != cfg['cold_start']['samples']:
            missing.append('cold_start: every fresh guest sample')
        for n, sample in enumerate(samples):
            fields(sample, ('qemu_to_first_ns', 'guest_resume_to_first_ns', 'completed'), f'cold_start.{n}')
    elif cfg.get('lifecycle') and not any(cfg['lifecycle'].get(key) for key in ('recorded_replay', 'together')):
        samples = read('lifecycle/activation.json').get('samples') or []
        if len(samples) != cfg['lifecycle'].get('samples', 5):
            missing.append('lifecycle: every activation sample')
        for n, sample in enumerate(samples):
            fields(sample, ('activation_to_first_ns', 'control_to_ready_ns', 'completed'), f'lifecycle.{n}')
        read('lifecycle/idle-cost.json')
    else:
        for n, window in enumerate((cfg.get('scene') or cfg.get('lifecycle') or {}).get('windows') or []):
            replay(window, f'window-{n}')
        if not cfg.get('closed_shapes') and not (cfg.get('scene') or cfg.get('lifecycle') or {}).get('windows'):
            replay(cfg, 'requests')
        if cfg.get('closed_shapes'):
            loops = (read('closed.json').get('result') or {}).get('closed_loops') or []
            for shape, batch in cfg['closed_shapes']:
                ins, outs = map(int, shape.split('/'))
                rows = [r for r in loops if (r.get('input_tokens'), r.get('output_tokens'), r.get('batch')) == (ins, outs, batch)]
                if len(rows) != cfg.get('closed_repeats', 1):
                    missing.append(f'closed: {shape} B{batch} repeats')
                for row in rows:
                    fields(row, ('client_ttft_s', 'client_stream_tail_s', 'completion_token_counts'), f'closed.{shape}.B{batch}')
    if cfg.get('timeline_capture'):
        stages = perf.get('stages') or {}
        fields(dict(stages, weight_load_components_s=stages.get('weight_load_components_s') or None),
               cfg['timeline_capture'].get('stage_fields', STAGE_FIELDS), 'M1.stages')
        graphs = stages.get('graphs') or []
        if stages.get('graph_count') != len(graphs):
            missing.append('M1: every captured graph')
        for n, graph in enumerate(graphs):
            fields(graph, ('capture_s', 'memory_bytes'), f'M1.graphs.{n}')
    return missing


def figure_inputs(report, history=()):
    if 'RQ3' in report['parts']:
        rq3 = report['parts']['RQ3']
        rq3['page_observations'] = []
        for job in rq3['jobs']:
            for name in job['points']:
                if not name.startswith('rq3-pages-') or not job.get('job'):
                    continue
                path = Path(job['job'])/'window-0.json'
                data = json.loads(path.read_text()) if path.is_file() else {}
                raw = path.with_name('window-0-observed.jsonl')
                observed = [json.loads(line) for line in raw.read_text().split('\n') if line.strip()] if raw.is_file() else []
                rq3['page_observations'].append(dict(scene=name, source=str(path),
                    commit=report['commit'], censored=job.get('censored'),
                    measurements={key: data.get(key) for key in
                        ('partial', 'requests', 'complete', 'tpot_p50_ms', 'tpot_p99_ms')},
                    request_source=str(raw), request_timings=[{key: row.get(key) for key in
                        ('case_id', 'input_tokens', 'output_tokens', 'complete', 'tpot_ms')} for row in observed],
                    weight_tlb_misses=None,
                    tlb_evidence='eval/bench/evidence/rq3-tlb-public-sources.json'))
    rq2 = report['parts'].get('RQ2', dict(park_wake_sources=[]))
    rq2['park_wake_samples'] = []
    for source in rq2['park_wake_sources']:
        for filename in ('parking.json', 'activation-cost.json'):
            path = Path(source)/filename
            if path.is_file():
                rq2['park_wake_samples'].extend(dict(source=str(path), **row)
                    for row in json.loads(path.read_text()).get('samples', []))
        perf = Path(source)/'perf-done.json'
        data = json.loads(perf.read_text()) if perf.is_file() else {}
        activation = data.get('activation') or {}
        rq2['park_wake_samples'].extend(dict(source=str(perf), **row)
            for row in [*(activation.get('samples') or []), *(activation.get('parks') or [])] if 'park' in row)
        if not activation.get('samples'):
            report['missing_outputs'].append(f'{perf}: RQ2 activation stage CDF samples')
        breakdown = data.get('request_breakdown') or []
        if source in rq2.get('rq1_sources', rq2['park_wake_sources']) and (not breakdown or any(any(row.get(key) is None for key in
                ('case_id', 'queue_ns', 'activation_ns', 'prefill_ns', 'decode_ns')) for row in breakdown)):
            report['missing_outputs'].append(f'{perf}: RQ1 per-request queueing/activation/prefill/decode')
    if 'RQ2' in report['parts'] and not all(any(row.get(action+'_profile') for row in rq2['park_wake_samples']) for action in ('park', 'wake')):
        report['missing_outputs'].append('RQ2: park/wake stage CDF samples')
    for n, row in enumerate(rq2['park_wake_samples']):
        for action in (('park' if row['park'] else 'wake',) if 'park' in row else ('park', 'wake')):
            stages = row.get(action+'_profile') or {}
            report['missing_outputs'].extend(f'RQ2.sample{n}.{action}_{stage}_ns'
                for stage in ('submit', 'copy', 'map', 'fence', 'ready')
                if stages.get(f'{action}_{stage}_ns') is None)
    rq5 = report['parts'].get('RQ5-M1', dict(native_counter_sources=[]))
    if 'RQ5-M1' in report['parts']:
        rq5['baseline_stages'] = []
        stage_history = receipts(history)
        for name in M1_SCENES:
            path = ROOT/'eval/bench/evidence'/(name+'.json')
            evidence = json.loads(path.read_text())
            observations = [dict(source=str(path.relative_to(ROOT)), commit=evidence['commit'],
                                 stages=evidence['stages'])]
            observations.extend(dict(source=r.get('job') or r.get('receipt') or r.get('id'), commit=r.get('commit', report['commit']),
                                     stages=r['stages']) for r in
                [*stage_history.get(name, []), *report['reused'], *rq5.get('jobs', [])] if r.get('stages')
                and (r.get('id') or r.get('scene') == name or name in r.get('points', [])))
            selected = {}
            for field in STAGE_FIELDS:
                selected[field] = next((dict(source=r['source'], commit=r['commit'], value=r['stages'][field])
                    for r in observations if r['stages'].get(field) is not None and r['stages'][field] != []), None)
                if selected[field] is None:
                    report['missing_outputs'].append(f'M1.{name}.{field}')
            rq5['baseline_stages'].append(dict(scene=name, fields=selected, observations=observations))
    rq5['native_counters'] = []
    native_images = []
    for source in rq5['native_counter_sources']:
        path = Path(source)/'perf-done.json'
        data = json.loads(path.read_text()) if path.is_file() else {}
        counters = data.get('counters') or {}
        rq5['native_counters'].append(dict(source=str(path), counters=counters, measurements=data.get('measurements'),
            **{field: data.get(field) for field in ('cpu_cycles', 'threads', 'interrupts',
                'cycle_boundary', 'thread_boundary', 'interrupt_boundary')}))
        inputs = Path(source)/'inputs.json'
        if inputs.is_file():
            native_images.extend(dict(disk, input_receipt=str(inputs)) for disk in
                                 (json.loads(inputs.read_text()).get('build') or {}).get('model_disks', []))
        if (counters.get('engine') or {}).get('reused_input_bytes') is None:
            report['missing_outputs'].append(f'{path}: RQ4 prefix reuse')
        report['missing_outputs'].extend(f'{path}: RQ5 {field}'
            for field in ('cpu_cycles', 'threads', 'interrupts')
            if data.get(field) is None)
    rq5['linux_image'] = []
    for job in [*rq5.get('jobs', []), *report.get('reused', [])]:
        names = [name for name in job.get('points', [job.get('scene')]) if name in ('rq5-27b-linux-image-sample20', 'rq5-flash-linux-image-sample20')]
        source = job.get('job') or (str(paths['jobs']/job['receipt']) if job.get('scene') else None)
        if not names or not source:
            continue
        path = Path(source)/'source-control/data/done.json'
        data = json.loads(path.read_text()) if path.is_file() else {}
        image = data.get('same_image_linux') or {}
        matches = [disk for disk in native_images if image.get('image')
                   and Path(disk['path']).resolve() == Path(image['image']).resolve()
                   and disk.get('bytes') == image.get('bytes')]
        rq5['linux_image'].append(dict(model='27b' if '27b' in names[0] else 'flash', source=str(path), observation=data, native_image_sources=matches))
        if not matches:
            report['missing_outputs'].append(f'{path}: matching ModelOS Image path and capacity receipt')
    if 'RQ5-M1' in report['parts']:
        for model in ('27b', 'flash'):
            observations = [row for row in rq5['linux_image'] if row['model'] == model]
            if not observations:
                report['missing_outputs'].append(f'RQ5.{model}: same-Image Linux inference observation')
            for row in observations:
                report['missing_outputs'].extend(f"{row['source']}: RQ5.{model} {field}"
                    for field in ('tpot_ns', 'cpu_cycles', 'threads', 'interrupts')
                    if row['observation'].get(field) is None)
    if 'RQ5-M1' in report['parts'] and not rq5['native_counters']:
        report['missing_outputs'].append('RQ5: serving counters and same-Image Linux comparison')


def figure_numbers(report, history=()):
    """Keep figure values with their original timing boundary and receipt, without running jobs."""
    indexed = receipts()

    def read(path):
        try:
            if path.suffix == '.jsonl':
                return dict(samples=[json.loads(line) for line in path.read_text().splitlines() if line.strip()])
            return json.loads(path.read_text())
        except (OSError, ValueError):
            return {}

    def identity(name, cfg):
        cfg = cfg.get('source_control', {}).get('inputs', cfg)
        cfg = cfg if 'engine' in cfg else cfg.get('lifecycle', cfg)
        mode = cfg.get('scene') or cfg.get('lifecycle') or cfg
        text = (name+' '+(str(mode.get('model', ''))+' '+str((mode.get('models') or [{}])[-1].get('name', '')) if name.startswith(('activation-', 'cold-start-')) else '')).lower()
        return dict(model='27b' if '27b' in text else 'flash' if 'flash' in text else
                '0.6b' if name.startswith(('cold-start-', 'activation-')) else 'mixed',
                corpus=mode.get('activation_corpus') or (mode['models'][-1].get('corpus') if mode.get('models') and not mode.get('recorded_replay') else mode.get('corpus', cfg.get('corpus'))))

    def summarize(part, name, job, commit, fallback=None, provenance=None):
        folder = Path(job)
        linux = read(folder/'source-control/data/done.json')
        perf = read(folder/'perf-done.json') or linux or fallback or {}
        cfg = read(folder/'inputs.json').get('perf') or scene(name)
        if 'engine' not in cfg and cfg.get('lifecycle'):
            cfg = cfg['lifecycle']
        mode = cfg.get('scene') or cfg.get('lifecycle') or cfg
        metadata = identity(name, cfg)
        model = metadata['model']
        windows = perf.get('windows') or perf.get('measurements') or {}
        while isinstance(windows, dict) and isinstance(windows.get('measurements'), dict):
            windows = windows['measurements']
        windows = windows.get('windows', []) if isinstance(windows, dict) else windows
        if not windows:
            frozen = read(folder/'inputs.json').get('perf') or {}
            planned = (frozen.get('scene') or frozen.get('lifecycle') or {}).get('windows') or []
            windows = [dict(label=w['label'], measurements=read(folder/f'window-{n}.json'))
                       for n, w in enumerate(planned) if (folder/f'window-{n}.json').is_file()]
        # A batched job owns many point labels; never attribute another window to this point.
        selected = [w for w in windows if w.get('label') == name]
        if name.startswith(('agentx-', 'w2-')):
            selected = windows
        if not selected and len(windows) == 1 and not name.startswith('rq1-'):
            selected = windows
        if not windows:
            selected = [dict(label=cfg.get('figure_point', name), measurements=perf.get('measurements') or perf)]
        rows = []
        for window in selected:
            label = window.get('label', cfg.get('figure_point', name))
            measured = read(folder/'requests.json') if not windows else {}
            measured = measured or window.get('measurements') or {}
            while isinstance(measured.get('measurements'), dict):
                measured = measured['measurements']
            row = dict(part=part, point=label, scene=name, model=model, commit=commit, job=job,
                       source=str(folder/'perf-done.json') if (folder/'perf-done.json').is_file() else str(folder/'source-control/data/done.json') if linux else provenance,
                       boundary=perf.get('boundary'),
                       corpus=metadata['corpus'],
                       replay=(measured.get('config') or {}).get('replay'), partial=measured.get('partial', False), metrics={})
            if label.endswith('-sessions20'):
                row['corpus'] = scene(label)['corpus']
            if label.startswith('w2-'):
                row['corpus'] = f"bench/corpora/sharegpt-{label.split('-')[2]}-{model}.jsonl"
            metrics = row['metrics']

            def samples(key, values, unit, boundary, source):
                values = sorted(v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool))
                if values:
                    # Same nearest-rank convention as the replay receipts; median is the usual midpoint.
                    n = len(values)
                    metrics[key] = dict(median=(values[(n-1)//2]+values[n//2])/2,
                        p50=values[max(0, (50*n+99)//100-1)], p99=values[max(0, (99*n+99)//100-1)],
                        n=n, unit=unit, boundary=boundary, source=source)

            def scalar(key, value, unit, n, boundary, source):
                if value is not None:
                    metrics[key] = dict(value=value, median=None, p50=None, p99=None,
                                        n=n, unit=unit, boundary=boundary, source=source)

            for filename, data in (
                ('cold-start.json', dict(samples=perf.get('cold_start'))),
                ('activation-cost.json', perf.get('activation') or {}),
                ('lifecycle/idle-cost.jsonl', {}),
                ('parking.json', perf.get('parking') or dict(samples=(perf.get('activation') or {}).get('parks'),
                    boundary=(perf.get('activation') or {}).get('boundary'))),
                ('lifecycle/activation.json', perf.get('activation') or dict(samples=perf.get('lifecycle') if isinstance(perf.get('lifecycle'), list) else [], boundary=perf.get('boundary')))):
                data = read(folder/filename) or data
                observations = [s for s in data.get('samples') or [] if s.get('completed') is not False and not s.get('initial')]
                boundary = data.get('boundary', perf.get('boundary'))
                source = str(folder/filename) if (folder/filename).is_file() else row['source']
                for key in ('qemu_to_first_ns', 'guest_resume_to_first_ns', 'qemu_initialization_ns',
                            'qemu_to_complete_ns', 'activate_to_ready_ns', 'activate_to_first_token_ns',
                            'deactivate_to_inactive_ns', 'park_target_ns', 'activation_to_first_ns', 'control_to_ready_ns'):
                    canonical = dict(activation_to_first_ns='activate_to_first_token_ns',
                                     control_to_ready_ns='activate_to_ready_ns',
                                     park_target_ns='deactivate_to_inactive_ns').get(key, key)
                    samples(canonical.removesuffix('_ns')+'_s',
                        [s[key]/1e9 for s in observations if s.get(key) is not None], 's',
                        'Guest target park/stop call; excludes resource sampling and active-model startup' if key == 'park_target_ns' else boundary, source)
                for action in ('park', 'wake'):
                    for key in ('ns', 'submit_ns', 'copy_ns', 'map_ns', 'fence_ns', 'ready_ns'):
                        field = action+'_'+key
                        samples(field.removesuffix('_ns')+'_s',
                            [s[action+'_profile'][field]/1e9 for s in observations
                             if (s.get(action+'_profile') or {}).get(field) is not None], 's', data.get('phase_boundary', boundary), source)
            source = str(folder/f"window-{windows.index(window)}.json") if windows and (folder/f"window-{windows.index(window)}.json").is_file() else row['source']
            n = measured.get('requests')
            if isinstance(n, list):
                n = len(n)
            raw = folder/(f"window-{windows.index(window)}-observed.jsonl" if windows else 'requests-observed.jsonl')
            if not raw.exists() and not windows:
                raw = folder/'observed.jsonl'
            observed = [json.loads(line) for line in raw.read_text().split('\n') if line.strip()] if raw.is_file() else measured.get('request_timings') or []
            if part == 'RQ1' and not row['partial'] and observed and len(observed) == n:
                row['request_cohort'] = [[r.get(k) for k in ('case_id', 'model_id', 'due_offset_ns')] for r in observed]
            row['requests'] = dict(offered=n, complete=(n if linux.get('complete') else None) if linux else measured.get('complete'))
            if linux:
                for key in ('ttft', 'tpot'):
                    samples(key+'_ms', [r[key+'_ns']/1e6 for r in linux.get('requests') or []
                        if r.get(key+'_ns') is not None], 'ms', linux.get('boundary'), row['source'])
                row['same_image_linux'] = linux.get('same_image_linux')
            for metric in ('ttft', 'tpot', 'complete_latency'):
                p50, p99 = (measured.get(metric+suffix) for suffix in ('_p50_ms', '_p99_ms'))
                if p50 is not None or p99 is not None:
                    values = sorted(r[metric+'_ms'] for r in observed if r.get(metric+'_ms') is not None)
                    median = (values[(len(values)-1)//2]+values[len(values)//2])/2 if values and len(values) == n else None
                    metrics[metric+'_ms'] = dict(median=median, p50=p50, p99=p99, n=n, unit='ms',
                        boundary=measured.get('dispatch_boundary', measured.get('boundary')), source=source)
            samples('cached_input_tokens', [r['cached_input_tokens'] for r in observed
                if r.get('cached_input_tokens') is not None], 'tokens',
                'Server-reported prefix cache hits per request; absent is unreported', source)
            if part == 'RQ3':
                for model_row in measured.get('models') or []:
                    role = model_row.get('model_id')
                    if role in ('rq3-chat', 'rq3-chat-06b'):
                        metrics['chat_ttft_ms'] = dict(median=None,
                            p50=model_row.get('due_to_first_p50_ms'), p99=model_row.get('due_to_first_p99_ms'),
                            n=model_row.get('requests'), unit='ms', source=source,
                            boundary='Chat model due-to-first-token interval; original replay model summary')
                    span = max((r.get('done_offset_ns') or 0 for r in observed), default=0)
                    if role in ('rq3-agent', 'rq3-agent-27b') and span and not measured.get('partial'):
                        scalar('agent_requests_per_hour', model_row['complete']*3600e9/span,
                            'requests/hour', model_row.get('requests'),
                            'Completed independent agent requests over the replay arrival window plus response drain; not full sessions', source)
            requests = {(r.get('case_id'), r.get('request_index')): r for r in observed}
            breakdown = [r for r in perf.get('request_breakdown') or []
                if r.get('source', str(raw)) == str(raw)
                and (r.get('case_id'), r.get('request_index')) in requests]
            phase_boundary = perf.get('request_phase_boundary', 'Per-request owner stage duration')
            for key in ('queue_ns', 'activation_ns', 'prefill_ns', 'decode_ns'):
                samples(key.removesuffix('_ns')+'_s', [r[key]/1e9 for r in breakdown if r.get(key) is not None],
                    's', phase_boundary, row['source'])
            if 'cached_input_tokens' not in metrics:
                samples('cached_input_tokens', [r.get('cached_input_tokens') for r in breakdown], 'tokens',
                    'Guest committed prefix tokens at the first Request submit; joined by trace_id', row['source'])
            closed = (perf.get('closed') or {}).get('closed_loops', [])
            samples('ttft_ms', [r['client_ttft_s']*1000 for r in closed if r.get('client_ttft_s') is not None],
                'ms', 'Closed batch send to first token; one observation per batch repeat', row['source'])
            samples('tpot_ms', [r['client_stream_tail_s']*1000/(r['output_tokens']-1) for r in closed
                if r.get('client_stream_tail_s') is not None and r.get('output_tokens', 0) > 1],
                'ms', 'Closed batch first token through final SSE divided by output tokens minus one', row['source'])
            slo = measured.get('scaled_slo') or {}
            if label.startswith('rq1-'):
                row['measurements'] = {key: measured.get(key) for key in
                    ('ttft_p50_ms', 'ttft_p99_ms', 'tpot_p50_ms', 'tpot_p99_ms')}
                row['measurements'].update(slo_attainment=slo.get('attainment'),
                    slo_models_at_90pct=slo.get('models_at_90pct'))
            for key in ('attainment', 'models', 'models_at_90pct'):
                scalar('slo_'+key, slo.get(key), 'fraction' if key == 'attainment' else 'models',
                       slo.get('requests'), slo.get('boundary'), source)
            if slo:
                targets = (measured.get('config') or {}).get('slo') or {}
                row['slo'] = dict(scale=slo.get('scale', targets.get('scale')), targets=targets)
                count = re.match(r'rq1-(?:large-)?count-(\d+)', label)
                intended = int(count[1]) if count else len(mode.get('model_names') or mode.get('models') or []) or slo.get('models')
                if intended and slo.get('models') == slo.get('models_at_90pct') == intended:
                    scalar('capacity_at_90pct', slo.get('models'), 'models', slo.get('requests'),
                           'Observed count with every intended model represented and at >=90% per-model SLO attainment; no extrapolation', source)
            jobs = measured.get('jobs') or {}
            for key in ('jobs_per_hour_per_user', 'jobs_per_hour_per_gpu'):
                scalar(key, jobs.get(key), 'jobs/hour', jobs.get('offered'), jobs.get('boundary'), source)
            if jobs:
                row['jobs'] = {k: jobs.get(k) for k in ('offered', 'complete', 'misses', 'measured_span_s')}
            for key, unit in (('cpu_cycles', 'cycles'), ('threads', 'threads'), ('interrupts', 'interrupts'),
                              ('kernel_text_bytes', 'bytes'), ('kernel_modules_text_bytes', 'bytes')):
                scalar(key, perf.get(key), unit, 1, perf.get(dict(cpu_cycles='cycle_boundary',
                    threads='thread_boundary', interrupts='interrupt_boundary', kernel_text_bytes='kernel_text_boundary').get(key, 'boundary')), row['source'])
            engine = (perf.get('counters') or {}).get('engine') or {}
            scalar('reused_input_bytes', engine.get('reused_input_bytes'), 'bytes', 1,
                   'Engine counter over serving snapshots', row['source'])
            stages = perf.get('stages') or (read(ROOT/'eval/bench/evidence'/(name+'.json')).get('stages', {}) if name in M1_SCENES else {})
            row['weight_load_components_s'] = stages.get('weight_load_components_s') or []
            for key in STAGE_FIELDS:
                if key != 'weight_load_components_s':
                    scalar(key, stages.get(key), 's' if key.endswith('_s') else 'bytes' if key.endswith('_bytes') else 'graphs',
                           1, stages.get('boundary'), row['source'])
            if metrics:
                rows.append(row)
            # The breakdown figure has one coordinate per model, while the
            # SLO figure above retains the whole mixed-model window.
            if re.fullmatch(r'rq1-large-count-\d+-modelos-sample20', label):
                for model in ('27b', 'flash'):
                    model_ids = {key for key, name in mode.get('model_names', {}).items() if model in name.lower()}
                    members = [r for r in observed if r.get('model_id') in model_ids]
                    phases = [r for r in breakdown
                        if requests[r.get('case_id'), r.get('request_index')].get('model_id') in model_ids]
                    metrics = {}
                    for key in ('queue_ns', 'activation_ns', 'prefill_ns', 'decode_ns'):
                        samples(key.removesuffix('_ns')+'_s', [r[key]/1e9 for r in phases if r.get(key) is not None],
                            's', phase_boundary, row['source'])
                    if metrics:
                        rows.append(dict({k: v for k, v in row.items() if k not in ('measurements', 'jobs')},
                            point=label.replace('-modelos-sample20', '-'+model), model=model,
                            metrics=metrics, requests=dict(offered=len(members), complete=sum(bool(r.get('complete')) for r in members))))
        return rows

    numbers = []
    for part, result in report['parts'].items():
        for job in result['jobs']:
            if not job.get('job'):
                continue
            for name in job['points']:
                rows = summarize(part, name, job['job'], report['commit'])
                for row in rows:
                    row.update(run_id=report.get('run_id'), exitcode=job.get('exitcode'), censored=job.get('censored'),
                               missing_outputs=job.get('missing_outputs'))
                numbers.extend(rows)
    if 'RQ3' in report['parts']:
        related = {}
        for prior in history:
            if prior.get('runner') != report.get('runner'):
                continue
            for row in prior.get('figure_numbers', []):
                name = row['scene']
                if row.get('metrics') and (name.startswith('rq3-budget-large-')
                        or name in ('activation-modelos-27b', 'activation-modelos-flash')):
                    if not any(current['scene'] == name for current in numbers):
                        related[name] = dict(row, related_mechanism='vram_budget' if name.startswith('rq3-budget-') else 'os_physical_memory')
        numbers.extend(related.values())
        report['parts']['RQ3']['related_sources'] = list(related.values())
    vendors = [dict(job, scene=job['points'][0], part=part, commit=report['commit'], run_id=report.get('run_id'))
               for part, result in report['parts'].items() for job in result['jobs']
               if job.get('job') and job['points'] in [j['names'] for j in result['planned_jobs'] if j.get('vendor')]]
    baselines = [row for row in numbers if row['scene'] in [v['scene'] for v in vendors]
                 or re.match(r'rq3-.*-(off|no-priority|no-preemption)-sample20$', row['scene'])]
    for prior in history:
        baselines.extend(row for row in prior.get('baselines', []) if row.get('metrics') and any(
            r.get('related_mechanism') and (row['part'], row['model']) == (r['part'], r['model'])
            and (row['part'] == 'RQ2' or Path(row.get('corpus') or '').name == Path(r.get('corpus') or '').name)
            for r in numbers))
    references = [*report.get('reused', []), *vendors]
    if 'RQ4' in report['parts']:
        references.extend(dict(part='RQ4', scene=name) for name, entry in bench.manifest().items()
            if (entry.get('baseline_part') == 'RQ4' or name == 'agentx-flash-strata-sessions20')
            and not any(r.get('part') == 'RQ4' and r.get('scene') == name for r in references))
    references.extend(dict(scene=name, part='RQ2') for name in indexed if 'RQ2' in report['parts']
        and bench.manifest().get(name, {}).get('baseline_part') == 'RQ2')
    for reused in references:
        name = reused.get('scene') or reused.get('baseline')
        if not name or 'modelos' in name:
            continue
        for receipt in indexed.get(name, []) or ([dict(id=reused.get('receipt') or reused.get('job'), commit=reused.get('commit'))]
                if name in bench.manifest() and (reused.get('receipt') or reused.get('job')) else []):
            baselines.extend(summarize(reused['part'], name, str(paths['jobs']/receipt['id']),
                receipt.get('commit'), (receipt.get('values') or {}).get('together') or (receipt.get('values') or {}).get('measurements'),
                ('results/index.jsonl#' if indexed.get(name) else '')+receipt['id']))
        for prior in history:
            baselines.extend(dict(row, part=reused['part'], original_part=row.get('original_part', row['part']))
                for row in prior.get('baselines', prior.get('figure_numbers', [])) if row.get('scene') == name and row.get('metrics'))
        if not any(row['scene'] == name for row in baselines):
            baselines.append(dict(reused, scene=name, point=name, model='27b' if '27b' in name else 'flash' if 'flash' in name else 'mixed',
                                  metrics={}, n=0))
    report['baselines'] = list({(row['part'], row['scene'], row.get('job', row.get('receipt')), row['point']): row for row in baselines}.values())
    for row in report['baselines']:
        row.setdefault('run_id', next((p.get('run_id') or (p.get('run_url') or '').rsplit('/', 1)[-1] for p in history
            if any(Path(j.get('job') or '').name == Path(row.get('job') or row.get('receipt') or '').name for v in p.get('parts', {}).values() for j in v['jobs'])), None))
        row['n'] = {key: value.get('n') for key, value in row['metrics'].items()} if row['metrics'] else 0
    def comparison(row):
        point = row['point']
        rq1 = re.match(r'rq1-(?:large-)?(?:count|rate|slo)-[\d_]+', point)
        if row['part'] == 'RQ2':
            # RQ2 compares decision mechanisms. Keep each original workload and
            # boundary visible, including the 128/1 and AgentX activation pair.
            return ('sessions-1' if point == 'flash-sessions-1' or point == 'agentx-flash-strata-sessions20'
                    else 'cold-start' if point.startswith('cold-start-') else point.split('-')[0],)
        ablation = re.match(r'rq3-(?:copy|pages|faults|counters|budget)-', point)
        return (rq1[0] if rq1 else ablation[0] if ablation else point if point.startswith('w2-') else point.split('-')[0], Path(row.get('corpus') or '').name,
                (row.get('slo') or {}).get('scale'))

    for row in numbers:
        row['strongest_baseline'] = {}
        for key, metric in row['metrics'].items():
            field = 'value' if 'value' in metric else 'p99' if row['part'] == 'RQ3' and key.endswith('ttft_ms') else 'p50'
            candidates = [b for b in baselines if b['part'] == row['part'] and b['model'] == row['model']
                and b['metrics'].get(key, {}).get(field) is not None
                and comparison(b) == comparison(row)]
            if candidates:
                best = sorted(candidates, key=lambda b: b['metrics'][key][field],
                    reverse=key.startswith(('jobs_per_hour', 'agent_requests_per_hour', 'slo_', 'capacity_', 'reused_input')))[0]
                row['strongest_baseline'][key] = {k: best.get(k) for k in
                    ('point', 'model', 'commit', 'job', 'source', 'boundary', 'corpus',
                     'partial', 'exitcode', 'censored', 'missing_outputs')}
                row['strongest_baseline'][key].update(measurement=best['metrics'][key], selection_statistic=field,
                    same_corpus=Path(best.get('corpus') or '').name == Path(row.get('corpus') or '').name)
        row['baseline_selection'] = ('Existing receipts only; lowest latency or cost, highest attainment/capacity/throughput per metric; '
            'RQ2 matches model and decision mechanism; original corpora, boundaries and same_corpus are retained. Other RQs also match point family, corpus basename and SLO scale. Empty means no measured matching baseline.')
    for row in numbers:
        row.setdefault('previous', None if row.get('related_mechanism') else previous_reading(row, report, history))
    report['figure_numbers'] = numbers


def previous_reading(row, report, history):
    """This point's latest earlier row on this runner, as numbers only; never a verdict."""
    for prior in reversed(history):
        if prior.get('runner') != report.get('runner') or not prior.get('commit'):
            continue
        match = next((r for r in prior.get('figure_numbers', []) if (r.get('point'), r.get('scene')) == (row['point'], row['scene'])
            and not r.get('related_mechanism') and Path(r.get('corpus') or '').name == Path(row.get('corpus') or '').name
            and (r.get('requests') or {}).get('offered') == (row.get('requests') or {}).get('offered')), None)
        if match is None:
            continue
        # git diff --quiet: 0 = same os/models/kernel/kernels content, 1 = differs, 128 = commit unknown here.
        commit = match.get('commit') or prior['commit']
        code = subprocess.run(['git', '-C', str(ROOT), 'diff', '--quiet', commit, report['commit'], '--', *SOURCE],
                              capture_output=True).returncode if report.get('commit') else None
        metrics = {}
        for key, metric in row['metrics'].items():
            field = 'value' if 'value' in metric else 'p99' if row['part'] == 'RQ3' and key.endswith('ttft_ms') else 'p50'
            old, new = (match.get('metrics', {}).get(key) or {}).get(field), metric.get(field)
            if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (old, new)) and old:
                metrics[key] = dict(field=field, previous=old, current=new, ratio=new/old)
        return dict(commit=commit, run_id=match.get('run_id', prior.get('run_id')), job=match.get('job'), time=prior.get('time'),
                    exitcode=match.get('exitcode'), requests=match.get('requests'), output_validity=match.get('output_validity'),
                    source_changed={0: False, 1: True}.get(code), metrics=metrics)
    return None


def run_job(item, cfg, out, deadline, build):
    name = item["names"][0]
    job = paths["jobs"] / f"bench-{name}-{time.time_ns()}"
    if item.get('vendor'):
        marker = once_marker(name, item.get('selection'))
        marker.parent.mkdir(parents=True, exist_ok=True)
        try:
            with marker.open('x') as marker:
                json.dump(dict(id=job.name, commit=subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
                    run_id=os.environ.get('GITHUB_RUN_ID', job.name), runner=os.environ.get('RUNNER_NAME'),
                    raw_data=[str(job)], values={}), marker)
        except FileExistsError:
            return dict(points=item['names'], status='baseline_already_attempted')
    args = SimpleNamespace(experiment=name, output=job, build=build, wait=True, dry_run=False)
    def submit():
        os.setsid()
        with (out/(job.name+".log")).open("w") as log:
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
            raise SystemExit(bench.cmd_run(args, scene_override=cfg))
    start = time.monotonic()
    end = min(deadline, start+item["limit_s"])
    child = multiprocessing.get_context("fork").Process(target=submit)
    child.start()
    termed = False
    client_gone = False
    errors = []
    try:
        while child.is_alive() or processes(job):
            now = time.monotonic()
            if not child.is_alive() and not client_gone:
                client_gone = True
                end = min(end, now+70)  # run20: 60 s for a detached job after its client exits.
            if now >= end-10 and not termed:
                termed = True
                pids = processes(job)
                perf = []
                for p in pids:
                    try:
                        if b"eval/perf.py" in Path(f"/proc/{p}/cmdline").read_bytes():
                            perf.append(p)
                    except FileNotFoundError:
                        pass
                kill(perf or pids, signal.SIGTERM)
                if not perf:
                    group(child.pid, signal.SIGTERM)
            if now >= end-2:
                break
            child.join(.2)
            if not child.is_alive():
                time.sleep(.1)
    except KeyboardInterrupt:
        termed = True
        errors.append('Device batch interrupted at its time limit')
    finally:
        kill(processes(job), signal.SIGTERM)
        group(child.pid, signal.SIGTERM)
        grace = min(end, time.monotonic()+5)
        while time.monotonic() < grace and (child.is_alive() or processes(job)):
            child.join(.1)
        kill(processes(job), signal.SIGKILL)
        group(child.pid, signal.SIGKILL)
        if child.is_alive():
            child.kill()
        child.join(timeout=max(0, end-time.monotonic()))
    # Each consecutive window keeps the original figure's case key in the index.
    with (ROOT/'results/index.jsonl').open('a') as index:
        fcntl.flock(index, fcntl.LOCK_EX)
        for n, window in enumerate((cfg.get('scene') or cfg.get('lifecycle') or {}).get('windows', [])):
            raw = job/f'window-{n}.json'
            if not raw.exists():
                continue
            try:
                values = json.loads(raw.read_text())
            except (OSError, ValueError) as error:
                errors.append(f'{raw}: {error}')
                continue
            row = dict(id=f'{job.name}-window-{n}', case=window['label'],
                date=datetime.fromtimestamp(raw.stat().st_mtime, timezone.utc).isoformat(), status='current',
                table=bench.manifest().get(window['label'], bench.manifest()[name])['claim'],
                boundary='Consecutive suite window; same boot/cache state; see original raw receipt',
                raw_data=[str(raw), str(job/f'window-{n}-observed.jsonl')],
                commit=subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
                job_id=job.name, host_load=os.getloadavg(),
                bench=dict(experiment=window['label'], suite_job=str(job),
                           scene=str(bench.scene_path(name).relative_to(ROOT))),
                values=dict(measurements=dict(measurements=values),
                    **{'pass': values.get('requests') is not None and not values.get('partial')
                       and values.get('complete') == values['requests']}))
            setup = job/f'window-{n}-setup'
            if setup.exists():
                row['raw_data'].append(str(setup))
            index.write(json.dumps(row)+'\n')
    files = [str(path) for path in (job, out/(job.name+".log")) if path.exists()]
    receipt = job / "inputs.json"
    try:
        runtime = json.loads(receipt.read_text()).get("build", {}).get("runtime", {}) if receipt.is_file() else {}
    except (OSError, ValueError) as error:
        runtime = {}
        errors.append(f'{receipt}: {error}')
    try:
        missing = outputs(cfg, job)
    except Exception as error:
        missing = [f'Output accounting: {type(error).__name__}: {error}']
    if termed or child.exitcode:
        errors.append('Point time limit reached' if termed else f'Point exited with status {child.exitcode}')
    return dict(build_options=cfg.get("build_options", []), cargo_features=runtime.get("cargo_features"),
                **(dict(selection=item['selection']) if item.get('selection') else {}),
                points=item["names"], job=str(job), censored=termed, exitcode=child.exitcode,
                missing_outputs=missing, **(dict(error='; '.join(errors)) if errors else {}),
                elapsed_s=round(time.monotonic()-start, 3), raw_data=files,
                **(dict(stages=collect_stages(job), stages_attempted=(job/'guest/eval-boot.log').is_file()) if name in M1_SCENES else {}))


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--prepare-inputs", action="store_true", help="Fetch absent declared inputs from the read-only runner transfer")
    parser.add_argument("--build", default=str(paths["build"]))
    parser.add_argument("--part", choices=BATCHES, help="One hourly batch of the frozen suite")
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    history, history_read_errors = [], []
    for path in sorted((ROOT/'results/bench').glob('*.json')):
        try:
            history.append(json.loads(path.read_text()))
        except (OSError, ValueError) as error:
            issue = dict(path=str(path), error=str(error))
            history_read_errors.append(issue)
            try:
                history.append(json.loads(subprocess.check_output(
                    ['git', '-C', str(ROOT), 'show', f'HEAD:{path.relative_to(ROOT)}'],
                    text=True, stderr=subprocess.PIPE)))
                issue['recovered_from'] = 'HEAD'
            except (OSError, ValueError, subprocess.CalledProcessError) as recovery:
                issue['recovery_error'] = str(recovery)
    prior = [r for r in history if args.part and r.get('runner') == os.environ.get('RUNNER_NAME', 'local')]
    jobs, reused = plan(receipts(history))
    selected = dict(PARTS)
    if args.part:
        part = BATCHES[args.part]
        items, deferred = hourly_jobs(args.part, jobs, receipts(history))
        if items:
            items[0]['deferred_jobs'] = deferred
        jobs, selected = {part: items}, {part: 1800}
    else:
        for part, items in jobs.items():
            if part == 'RQ3' and os.environ.get('RUNNER_NAME') != 'modelos-lab':
                continue
            native = [j for j in items if not j.get('vendor')]
            scale = (selected[part]-60)/sum(j['limit_s'] for j in native) if native else 1
            if part != 'RQ3':
                scale = min(1, scale)
            for item in native:
                item['limit_s'] = int(item['limit_s']*scale)
                if item['window_s'] is not None and part != 'RQ3':
                    item['window_s'] *= scale
    report = dict(dry_run=args.dry_run, gpu_started=False, reused=reused, parts={}, missing_outputs=[],
                  history_read_errors=history_read_errors,
                  margin_s=0 if args.part else 300, complete=False,
                  batch=args.part, commit=subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
                  run_id=os.environ.get('GITHUB_RUN_ID'),
                  runner=os.environ.get('RUNNER_NAME'), time=datetime.now(timezone.utc).isoformat(),
                  run_url=(f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{os.environ['GITHUB_RUN_ID']}"
                           if os.environ.get('GITHUB_RUN_ID') else None), receipt=str(args.out),
                  unavailable=["RQ3 LithOS: no full artifact; released libsmctrl TMD0000/CUDA13040 masking refusal",
                               "RQ4 KTransformers: installed 0.7.2 lacks the full Flash qwen4exp GGUF server",
                               "RQ3 TLB miss collection: runtime backend incomplete"])
    for part, baseline, filename, key, outcome, kind in (
        ('RQ3', 'LithOS', 'libsmctrl-function-r2.json', 'native_function_pass', False, 'recorded_native_function_failure'),
        ('RQ4', 'KTransformers', 'ktransformers-v0.7.2-architecture.json', 'supported', False, 'recorded_source_support_limitation'),
        ('RQ3', 'XSched', 'xsched-function-r3.json', 'exit', 1, 'recorded_native_function_failure')):
        path = ROOT/'eval/bench/evidence'/filename
        evidence = json.loads(path.read_text())
        if evidence[key] == outcome:
            reused.append(dict(part=part, baseline=baseline, receipt=str(path.relative_to(ROOT)),
                commit=evidence.get('commit'), recording_commit=subprocess.check_output(['git', '-C', str(ROOT),
                    'log', '-1', '--format=%H', '--', str(path.relative_to(ROOT))], text=True).strip(), kind=kind,
                performance_measurement=False, pass_=False,
                boundary=evidence.get('scope', evidence.get('boundary')),
                raw_data=[str(path.relative_to(ROOT)), *evidence.get('raw_receipts', []),
                    *(test['log'] for test in evidence.get('tests', {}).values()),
                    *(str(Path(evidence['source_root'])/row['file']) for row in evidence.get('evidence', [])),
                    *([evidence['job']] if evidence.get('job') else [])]))
    report['unavailable'] = [v for v in report['unavailable'] if v.split()[0] in selected]
    report['reused'][:] = [r for r in report['reused'] if r['part'] in selected]
    report['baseline_status'] = [r for r in report['reused'] if r.get('performance_measurement') is False]
    report['cpu'] = []
    for script, extra in (('m3_agentx_state.py', []),
                          ('rq5_static.py', ['lines', '--repo', str(ROOT)])):
        if args.part and 'RQ5-M1' not in selected:
            continue
        command = [sys.executable, str(ROOT/'eval'/script), *extra,
                   '--out', str(args.out/script.removesuffix('.py'))]
        existing = ROOT/'eval/bench/evidence'/(script.removesuffix('.py').replace('_', '-')+'.json')
        if existing.is_file():
            report['cpu'].append(dict(receipt=str(existing.relative_to(ROOT)),
                                     observation=json.loads(existing.read_text())))
        elif args.dry_run:
            report['cpu'].append(dict(command=command, status='CPU only; run before first GPU boot'))
        else:
            with (args.out/(script+'.log')).open('w') as log:
                try:
                    code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=120).returncode
                    report['cpu'].append(dict(command=command, exitcode=code))
                    artifact = args.out/script.removesuffix('.py')/dict(
                        m2_model_idle='m2-model-idle.json', m3_agentx_state='m3-agentx-state.json',
                        rq5_static='lines-per-model.json')[script.removesuffix('.py')]
                    if code or not artifact.is_file():
                        report['missing_outputs'].append(str(artifact))
                    if artifact.is_file():
                        report['cpu'][-1].update(receipt=str(artifact), observation=json.loads(artifact.read_text()))
                except subprocess.TimeoutExpired:
                    report['cpu'].append(dict(command=command, censored=True))
                    report['missing_outputs'].append(script+': CPU budget exhausted')
    report['M4'] = dict(reused_directory='/workspaces/modelos/jobs/m4-uvm-20261125/r2',
                         boundary='Existing UVM receipt; no GPU rerun')
    from eval.bench.inputs import provision
    start = time.monotonic()
    for part, seconds in selected.items():
        full_cap = bool(args.part) or part in ('RQ3', 'RQ4')
        deadline = started+seconds-20 if args.part else min(start+6900, time.monotonic()+seconds)
        folder = args.out/part
        folder.mkdir()
        result = dict(budget_s=seconds, jobs=[], planned_jobs=jobs[part],
                      deferred_jobs=jobs[part][0].get('deferred_jobs', []) if jobs[part] else [])
        report["parts"][part] = result
        for n, item in enumerate(jobs[part]+result['deferred_jobs'][:]):
            if item in result['deferred_jobs']:
                if args.dry_run or time.monotonic()+item['limit_s'] > deadline:
                    continue
                result['deferred_jobs'].remove(item)
                jobs[part].append(item)
            observation = dict(points=item['names'], missing_outputs=[],
                **(dict(selection=item['selection']) if item.get('selection') else {}))
            result['jobs'].append(observation)
            save(args.out/'suite.json', report)
            try:
                if not args.dry_run and full_cap and item.get('vendor') and time.monotonic()+item['limit_s'] > deadline:
                    observation.update(status='deferred_full_baseline_cap',
                        missing_outputs=['full baseline cap does not fit before batch deadline; no attempt marker consumed'])
                    result['deferred_jobs'].append(item)
                    continue
                if not args.dry_run and time.monotonic() >= deadline-12:
                    observation.update(status='part_budget_exhausted', censored=True,
                                       missing_outputs=['point not run before batch deadline'])
                    continue
                inputs = folder/str(n)
                inputs.mkdir()
                configs = [(name, scene(name)) for name in item['names']]
                for name, _ in list(configs):
                    if name.startswith('agentx-') and 'modelos' in name and not name.endswith('sessions20'):
                        model = '27b' if '27b' in name else 'flash'
                        configs.append((name, scene(f'agentx-{model}-modelos-sessions20')))
                        configs.extend((name, dict(corpus=f'bench/corpora/sharegpt-{variant}-{model}.jsonl'))
                                       for variant in ('1x', 'in2x', 'out2x'))
                        if not args.part:
                            configs.extend((name, scene(extra)) for extra in
                                (['qwen38-27b-nvfp4-modelos'] if model == '27b' else
                                 ['flash-sharegpt-1client', 'flash-sharegpt-4clients']))
                missing = provision(ROOT, configs, inputs, fetch=args.prepare_inputs)
                if missing:
                    observation.update(error='Missing declared inputs',
                        missing_outputs=[f"{row['path']}: {row['error']}" for row in missing])
                    continue
                cfg = prepare(item, inputs, real_traffic=bool(args.part))
                code = bench.cmd_run(SimpleNamespace(experiment=item['names'][0], build=args.build,
                    output=paths['jobs']/('suite-dry-'+str(time.time_ns())), wait=True,
                    dry_run=True), scene_override=cfg)
                if code:
                    raise RuntimeError(f'Point dry run exited with status {code}')
                if args.dry_run:
                    observation['status'] = 'resolved'
                elif time.monotonic() < deadline-12 and (not full_cap or not item.get('vendor') or time.monotonic()+item['limit_s'] <= deadline):
                    report["gpu_started"] = True
                    observation.update(run_job(item, cfg, args.out, deadline, args.build))
                else:
                    observation.update(status='deferred_full_baseline_cap' if item.get('vendor') else 'part_budget_exhausted',
                        censored=not item.get('vendor'), missing_outputs=['point not run before batch deadline; no attempt marker consumed'])
                    if item.get('vendor'):
                        result['deferred_jobs'].append(item)
            except (Exception, SystemExit, KeyboardInterrupt) as error:
                observation.update(error=f'{type(error).__name__}: {error}',
                                   missing_outputs=['point did not produce a complete receipt'])
                if isinstance(error, KeyboardInterrupt):
                    observation['censored'] = True
                    deadline = min(deadline, time.monotonic())
            finally:
                save(args.out/'suite.json', report)
        result["sum_job_caps_s"] = sum(j["limit_s"] for j in jobs[part])
        result["hard_bound_s"] = seconds
        result['unverified_timing'] = [j['names'] for j in jobs[part] if j['timing']['setup_s'] is None]
        result['setup_exceeds_cap'] = [j for j in jobs[part]
            if j['timing']['setup_s'] is not None and j['timing']['setup_s'] >= j['limit_s']-10]
    report["total_hard_bound_s"] = sum(selected.values())+report['margin_s']
    def sources(part):
        if part in report['parts']:
            return [j for j in report['parts'][part]['jobs'] if 'job' in j]
        batches = {}
        for previous in reversed(prior):
            if part in previous.get('parts', {}):
                batches.setdefault(previous.get('batch') or part, previous['parts'][part]['jobs'])
        return [j for jobs in batches.values() for j in jobs if 'job' in j]
    for part, key, source in (('RQ2', 'park_wake_sources', 'RQ1'),
                              ('RQ5-M1', 'native_counter_sources', 'RQ4'),
                              ('RQ4', 'session_sources', 'RQ4')):
        if part in report['parts']:
            report['parts'][part][key] = [j['job'] for j in (sources(source) + (sources(part) if key == 'native_counter_sources' else []))
                if (key != 'session_sources' or scene(j['points'][0]).get('engine') == 'modelos')
                and (key != 'native_counter_sources' or scene(j['points'][0]).get('engine') == 'modelos')]
    if 'RQ2' in report['parts']:
        rq2 = report['parts']['RQ2']
        rq2['rq1_sources'] = list(rq2['park_wake_sources'])
        rq2['park_wake_sources'].extend(j['job'] for j in sources('RQ2')
            if j['points'] in (['activation-modelos-27b'], ['activation-modelos-flash']))
    for reused in report['reused']:
        if 'scene' in reused:
            evidence = ROOT/'eval/bench/evidence'/(reused['scene']+'.json')
            if evidence.is_file():
                reused['observation'] = json.loads(evidence.read_text())
            if reused['scene'] in M1_SCENES and not reused.get('stages'):
                reused['stages'] = reused.get('observation', {}).get('stages', {})
    from eval.m2_model_idle import audit_w3
    try:
        report['M2'] = audit_w3(ROOT/'eval/traces', [*prior, report])
    except (OSError, ValueError) as error:
        report['M2'] = dict(missing_outputs=[f'M2 receipt collection: {error}'])
    save(args.out/'m2-w3.json', report['M2'])
    if args.dry_run:
        report['missing_outputs'].append('Dry run resolves configurations; no new measurements produced')
    figure_inputs(report, history)
    figure_numbers(report, history)
    report["elapsed_s"] = round(time.monotonic()-(started if args.part else start), 3)
    jobs_complete = all(j.get('exitcode') == 0 and not j.get('censored') and not j.get('error')
        and j.get('missing_outputs') == [] for p in report['parts'].values() for j in p['jobs'])
    report['complete'] = (not args.dry_run and not report['unavailable'] and not report['missing_outputs']
        and set(report['parts']) == set(PARTS) and jobs_complete
        and all(len(p['jobs']) == len(p['planned_jobs']) for p in report['parts'].values()))
    if args.part:
        report['batch_complete'] = (not args.dry_run
            and not any(row.get('exitcode') or row.get('censored') for row in report['cpu'])
            and jobs_complete)
    save(args.out/"suite.json", report)
    for row in report.get('figure_numbers', []):
        for key, m in ((row.get('previous') or {}).get('metrics') or {}).items():
            print(f"previous {row['point']} {key}.{m['field']}: {m['previous']:.6g} -> {m['current']:.6g} "
                  f"({m['ratio']:.3f}x; source changed: {row['previous']['source_changed']})")
    print(json.dumps(report, indent=1))
    if args.dry_run:
        return int(any(j.get('status') != 'resolved'
            for part in report['parts'].values() for j in part['jobs']))
    return 0 if report['batch_complete' if args.part else 'complete'] else 1


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    raise SystemExit(main())
