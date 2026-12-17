"""Performance guest worker, scheduled and leased by eval.job."""

import json
from contextlib import closing, contextmanager, ExitStack
import os
import operator
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.paths import paths
from eval.guest import launch, client_affinity, vendor, STOP, requested_role_memory
from eval.result import save
from eval.artifacts import verify
from eval.process import client_group
from eval.counters import stages, LIFECYCLE_BOUNDARY


def served_model(base, cfg):
    """Use the canonical owner's readiness contract, not an unsupported API."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    if cfg["engine"] in ("modelos", "modelos-control"):
        model = cfg.get("served_model")
        if not isinstance(model, str) or not model:
            raise ValueError("ModelOS perf requires pinned served_model in the manifest")
        with opener.open(base + "/server_info", timeout=2) as reply:
            data = json.load(reply)
        if not isinstance(data.get("internal_states"), list):
            raise ValueError("Malformed ModelOS readiness response")
        return model
    query=urllib.request.Request(base + "/v1/models", headers=cfg.get("headers", {}))
    with opener.open(query, timeout=2) as reply:
        model = json.load(reply)["data"][0]["id"]
    if not isinstance(model, str) or not model:
        raise ValueError("Missing baseline model identity")
    return model


def model_state(control,target,state,timeout,poll_seconds=.001):
    """Return the owner snapshot and the final host completion bracket."""
    deadline=time.monotonic()+timeout
    previous_incomplete=None
    while True:
        query_begin=time.monotonic_ns()
        stats=control('GET','/modelos/control/stats')
        # A row appears when the boot registers that Image, which can be
        # after the readiness line: an absent row is a state to wait out,
        # not a missing model. Polling is the same wait the state loop does.
        row=next((row for row in stats['models'] if row['id']==target),None)
        if row is None:
            if time.monotonic()>=deadline:
                raise RuntimeError('Model never registered: '+target)
            previous_incomplete=query_begin
            time.sleep(poll_seconds)
            continue
        if row['state']==state:
            seen=time.monotonic_ns()
            return stats,dict(last_incomplete_query_start_ns=previous_incomplete,
                complete_response_ns=seen,
                interval_ns=seen-previous_incomplete if previous_incomplete is not None else None)
        if row['state']=='failed' or time.monotonic()>=deadline:
            raise RuntimeError('Model transition did not complete: '+target+' '+row['state'])
        previous_incomplete=query_begin
        time.sleep(poll_seconds)


def lifecycle_offset(job):
    path = job/'guest/eval-boot.log'
    return path.stat().st_size if path.is_file() else 0


def lifecycle_profile(job, instance, action, offset=0):
    data = stages(job, requests=False, offset=offset)['activation']
    rows = data['parks' if action == 'park' else 'samples']
    return next((row[action+'_profile'] for row in reversed(rows) if row['instance'] == instance), {})


def parked_cost(control, requests, target, samples, job, timeout, corpus):
    """Observe real parked object tiers and verify wake by completed Requests.

    `corpus` is the bounded traffic a wake must complete. Without one the helper replays the scene's whole
    replay (178 hour-trace requests in the many-model scene) once per sample, so the pass condition in
    `perf` -- which compares each sample's traffic against `len(cases)` -- never described what the parked
    Instance actually served. A parking scene therefore names its own small corpus."""
    from urllib.parse import quote
    poll_seconds=.001
    observation={}
    result=dict(diagnostic=True,phase_boundary=LIFECYCLE_BOUNDARY,samples=[],cases=len([line for line in Path(corpus).read_text().splitlines() if line.strip()]),control_poll_interval_ns=int(poll_seconds*1e9),
        boundary='One target Instance across park/wake cycles. Object-tier deltas use the final unloaded state; global shared reservations are retained. This does not establish a many-instance capacity maximum.')
    def wait(state):
        stats,event=model_state(control,target,state,timeout,poll_seconds)
        observation.clear();observation.update(event)
        return stats
    try:
        for index in range(samples):
            active=wait('ready');model=next(row for row in active['models'] if row['id']==target)
            suffix='/'+quote(target) if model.get('instance') else ''
            offset=lifecycle_offset(job)
            begin=time.monotonic_ns();control('POST','/modelos/control/park'+suffix)
            parked=wait('retained')
            row=dict(sample=index,active=active,parked=parked,
                park_to_retained_ns=time.monotonic_ns()-begin,
                park_completion_observation=dict(observation),
                observed_parked_instances=sum(model['state']=='retained' for model in parked['models']))
            row['park_profile']=lifecycle_profile(job,model.get('instance'),'park',offset)
            result['samples'].append(row);save(job/'parking.json',result)
            offset=lifecycle_offset(job)
            begin=time.monotonic_ns();control('POST','/modelos/control/load'+suffix)
            row['restored']=wait('ready');row['wake_to_ready_ns']=time.monotonic_ns()-begin
            row['wake_completion_observation']=dict(observation)
            row['wake_profile']=lifecycle_profile(job,model.get('instance'),'wake',offset)
            row['phase_boundary']=LIFECYCLE_BOUNDARY
            row['traffic']=requests('parking-'+str(index)+'-wake',corpus)
            save(job/'parking.json',result)
        control('POST','/modelos/control/unload'+suffix)
        result['unloaded']=wait('unloaded')
        for row in result['samples']:
            row['parked_delta_bytes']={tier:[value-base for value,base in zip(values,result['unloaded']['bytes'][tier])]
                for tier,values in row['parked']['bytes'].items()}
        return result
    finally:
        save(job/'parking.json',result)


def _paired_start(control, vm, job, target, window, timeout=600):
    """Bring the target Instance to the start of one paired window (eval/paired.py).

    Drained; the window's policy object attached and named policy selected;
    parked and woken, so the wake
    rebinds the model and the object starts again from a fresh mapping of its
    own bytes (bind_model_reactivation -> restart_placement); prefix lookups
    flushed. Every reply is kept. A refusal is recorded, not raised: the
    report leaves that window out and lists it (AGENTS.md: no gate)."""
    from urllib.parse import quote
    from eval.boot import attach_policy
    deadline = time.monotonic() + timeout
    while any(model.get('live') for model in control('GET', '/modelos/control/stats')['models']):
        if time.monotonic() >= deadline:
            raise RuntimeError('Paired window did not drain: ' + window['label'])
        time.sleep(.1)
    stats = control('GET', '/modelos/control/stats')
    instance = next(row['instance'] for row in stats['models'] if row['id'] == target)
    start = dict(arm=window['arm'], block=window.get('block'), discard=bool(window.get('discard')),
                 instance=instance, controls=[])
    if window.get('policy_object'):
        start['attach'] = attach_policy(vm, deadline, instance, window['policy_object'])
    if window.get('policy'):
        start['policy_reply'] = control('POST', '/modelos/control/policy/%d/%s' % (instance, window['policy']))
    if 'park_activate' in window.get('reset', ()):
        for action, state in (('park', 'retained'), ('load', 'ready')):
            start['controls'].append([action, control('POST', '/modelos/control/%s/%s' % (action, quote(target)))])
            model_state(control, target, state, max(0, deadline - time.monotonic()))
    if 'flush_cache' in window.get('reset', ()):
        start['controls'].append(['flush_cache', control('POST', '/flush_cache')])
    start['log_offset'] = lifecycle_offset(job)
    start['profiles'] = dict(before=control('GET', '/modelos/control/stats').get('instance_profiles', []))
    return start


def gap_cost(control, requests, target, spec, job, timeout):
    """Multi-turn tool-gap sessions on one Instance.

    Each session sends turn 1, then one of: stays resident for the gap
    (`resident`), parks to RAM, waits the gap and wakes (`park`), posts
    prefix-flush and waits the gap (`flush`), or skips turn 1 entirely
    (`cold`, full prefill of turn 2). Turn 2 extends turn 1 by a tool call and
    observation. Host wall clocks bracket control POST to the polled state."""
    from urllib.parse import quote
    result = dict(diagnostic=True, gap_s=spec['gap_s'], sessions=[],
        boundary='Host wall: control POST to polled state (1 ms poll); TTFT from the compiled client per turn; '
                 'object-tier bytes from owner stats snapshots before park, while retained and after wake.')
    def snap():
        stats = control('GET', '/modelos/control/stats')
        row = dict(next(row for row in stats['models'] if row['id'] == target))
        row['owner_bytes'] = stats.get('bytes')
        return row, stats
    def idle():
        due = time.monotonic() + timeout
        while True:
            row, _ = snap()
            if row['state'] == 'ready' and row.get('live') == 0:
                return row
            if time.monotonic() >= due:
                raise RuntimeError('Instance did not drain: ' + json.dumps(row))
            time.sleep(.001)
    def post(verb, suffix):
        due = time.monotonic() + timeout; replies = []
        while True:
            reply = control('POST', '/modelos/control/' + verb + suffix); replies.append(reply)
            if reply.get('accepted') is not False or time.monotonic() >= due:
                return reply, replies
            time.sleep(.001)
    try:
        for session in spec['sessions']:
            mode = session['mode']; name = 'gap-%s-%d' % (mode, session['index'])
            row = dict(mode=mode, index=session['index']); result['sessions'].append(row)
            model_state(control, target, 'ready', timeout)
            model, _ = snap(); suffix = '/' + quote(target) if model.get('instance') else ''
            if mode != 'cold':
                row['turn1'] = requests(name + '-t1', session['turn1'])
            row['before'] = idle()
            if mode == 'park':
                offset = lifecycle_offset(job)
                begin = time.monotonic_ns(); row['park_reply'], row['park_replies'] = post('park', suffix)
                row['parked_stats'], row['park_observation'] = model_state(control, target, 'retained', timeout)
                row['park_to_retained_ns'] = time.monotonic_ns() - begin
                row['park_profile'] = lifecycle_profile(job, model.get('instance'), 'park', offset)
                row['parked'], _ = snap()
            elif mode == 'flush':
                begin = time.monotonic_ns()
                try:
                    row['flush_reply'] = control('POST', '/modelos/control/prefix-flush' + suffix)
                except RuntimeError as error:
                    row['flush_error'] = repr(error)
                row['flush_ns'] = time.monotonic_ns() - begin
            time.sleep(spec['gap_s'])
            if mode == 'park':
                offset = lifecycle_offset(job)
                begin = time.monotonic_ns(); row['wake_reply'], row['wake_replies'] = post('load', suffix)
                _, row['wake_observation'] = model_state(control, target, 'ready', timeout)
                row['wake_to_ready_ns'] = time.monotonic_ns() - begin
                row['wake_profile'] = lifecycle_profile(job, model.get('instance'), 'wake', offset)
                row['woken'], _ = snap()
            row['turn2'] = requests(name + '-t2', session['turn2'])
            row['after'], _ = snap()
            save(job/'gap-sessions.json', result)
        return result
    finally:
        save(job/'gap-sessions.json', result)


def activation_cost(control,requests,target,resident_corpus,samples,storage,job,timeout,activation_corpus=None):
    """Activate one Instance, after another Model has served over HTTP when
    resident_corpus names that Model's requests; without one the Model is alone."""
    from urllib.parse import quote
    verb,state={'ram':('park','retained'),'disk':('unload','unloaded')}[storage]
    # The activation corpus is a FIXED set of wake cases, and its count is what a sample must complete.
    # `resident_corpus` is the other Model's traffic and never measures this activation.
    corpus=activation_corpus
    cases=len([line for line in Path(corpus).read_text().splitlines() if line.strip()]) if corpus else None
    result=dict(diagnostic=True,storage=storage,phase_boundary=LIFECYCLE_BOUNDARY,samples=[],
        boundary='Control POST to ready and to first observed HTTP token; includes client launch and fresh prefill. '+
            ('Another configured Model serves after deactivation and before each activation. ' if resident_corpus else 'No other Model serves between activations. ')+
            'Object bytes are global owner snapshots, not a capacity maximum.')
    try:
        for index in range(samples):
            active,_=model_state(control,target,'ready',timeout)
            model=next(row for row in active['models'] if row['id']==target)
            suffix='/'+quote(target) if model.get('instance') else ''
            row=dict(sample=index,before=active);result['samples'].append(row)
            offset=lifecycle_offset(job)
            begin=time.monotonic_ns();row['deactivation_response']=control('POST','/modelos/control/'+verb+suffix)
            row['inactive'],row['deactivation_completion_observation']=model_state(control,target,state,timeout)
            row['deactivate_to_inactive_ns']=time.monotonic_ns()-begin
            row['park_profile']=lifecycle_profile(job,model.get('instance'),'park',offset)
            save(job/'activation-cost.json',result)
            row['resident_traffic']=requests('activation-'+str(index)+'-resident',resident_corpus) if resident_corpus else None
            offset=lifecycle_offset(job)
            begin=time.monotonic_ns();row['activation_begin_ns']=begin
            save(job/'activation-cost.json',result)
            control('POST','/modelos/control/load'+suffix)
            row['ready'],row['activation_completion_observation']=model_state(control,target,'ready',timeout)
            row['activate_to_ready_ns']=time.monotonic_ns()-begin
            row['wake_profile']=lifecycle_profile(job,model.get('instance'),'wake',offset)
            name='activation-'+str(index)+'-loaded'
            # A wake is proved by completed Requests. Without its own corpus this replayed the scene's whole
            # trace -- 178 requests per activation sample -- and then compared that count to the sample's cases.
            row['cases']=cases
            row['traffic']=requests(name,corpus) if corpus else requests(name)
            observed=[json.loads(line) for line in (job/(name+'-observed.jsonl')).read_text().split('\n') if line.strip()]
            tokens=[item['first_token_monotonic_ns'] for item in observed if item.get('first_token_monotonic_ns')]
            row['activate_to_first_token_ns']=min(tokens)-begin if tokens else None
            row['observed']=observed
            save(job/'activation-cost.json',result)
        return result
    finally:
        save(job/'activation-cost.json',result)


def _copy_model_ids(corpus, copies):
    """Bind private copies to the actual replay IDs; the first ID uses default."""
    rows=[json.loads(line) for line in Path(corpus).read_text().split('\n') if line.strip()]
    if rows and all('model_id' not in row for row in rows):
        # A single-agent trace uses the client's default identity (""). Its
        # configured copies are resident controls, not extra traffic or agents.
        return [str(index+1) for index in range(copies)]
    ids = sorted({row['model_id'] for row in rows})
    if len(ids) != copies + 1:
        raise ValueError('Scene requires one traffic-bearing logical model per private copy plus the default')
    return ids[1:]


def _copy_path(source, model, shares, classes=None):
    """Carry class and optional share before the new Instance's activation."""
    path = '/modelos/control/copies/post'
    if source is not None:
        path += '/' + str(source)
    classes = classes or {}
    if model in classes or model in shares:
        workload_class = classes.get(model, 'latency')
        path += ('/' if source is not None else '/class/') + workload_class
        if model in shares:
            path += '/' + str(operator.index(shares[model]))
    return path


def _post_traffic_stats(control):
    """The owner's stats after the traffic, or empty ones and the failed read.

    They are a diagnostic of the run, not the run: a read the owner answers
    late keeps the measured requests standing, and the failure is recorded
    (quotes 157-158: a run counts when its requests complete).
    """
    try:
        return control('GET', '/modelos_stats'), control('GET', '/modelos/control/stats'), None
    except RuntimeError as error:
        return {}, {}, repr(error)


def _wait_copies(control, operations, deadline, poll_seconds=.1):
    """Poll all already-posted copies against one absolute readiness deadline."""
    pending = {i for i, op in enumerate(operations)
               if 'operation' in op and op.get('state') not in ('ready', 'failed')}
    while pending and time.monotonic() < deadline:
        for index in tuple(pending):
            if time.monotonic() >= deadline:
                break
            op = control('GET', '/modelos/control/loads/%d' % operations[index]['operation'])
            operations[index] = op
            if op.get('state') in ('ready', 'failed'):
                pending.remove(index)
        if pending:
            time.sleep(min(poll_seconds, max(0, deadline - time.monotonic())))
    return operations


def _activate_copies(control, sources, copy_ids, shares, classes, cfg, job, deadline):
    """Post every copy before waiting; a blocked copy cannot hold later posts."""
    posted = [(source, model) for source, model, _ in sources]
    posted += [(None, model) for model in copy_ids]
    operations = [control('POST', _copy_path(source, model, shares, classes))
                  for source, model in posted]
    if not any(op.get('accepted') is False or op.get('state') == 'failed' for op in operations):
        operations = _wait_copies(control, operations, deadline)
    instances, unready, bindings = {}, [], []
    snapshot = control('GET', '/modelos/control/stats') if sources else {'models': []}
    for (source, model), op in zip(posted, operations):
        if op.get('state') != 'ready' or not op.get('instance'):
            _keep_unready(instances, unready, model, op)
            continue
        instances[model] = op['instance']
        published = 'native-copy-%d' % op['instance']
        row = next((r for r in snapshot['models'] if r['id'] == published), {})
        bindings.append(dict(model=model, source=source, published=published,
                             bound_image=row.get('image'), operation=op))
    save(job/'copies.json', dict(instances=instances, unready=unready,
        source_copies=len(sources), bindings=bindings,
        operations=[dict(model=model, source=source, reply=op)
                    for (source, model), op in zip(posted, operations)],
        readiness_deadline_monotonic=deadline,
        boundary='All copies posted before polling; one setup deadline. Registered unready traffic remains offered; refused or unregistered copies fail setup.'))
    failures = [row for row in unready if row['state'] == 'failed' or not row['instance']]
    if failures:
        raise RuntimeError('Copy setup failed: ' + json.dumps(failures))
    return instances


def _keep_unready(instance_of, unready, model, op):
    """Record a copy that is not Ready at the readiness deadline; its traffic stays its own.

    Its requests are misses of the run, not a void run (quotes 157-158). They
    go to the copy's own registered Instance, which may still become Ready
    while the trace plays. Refused copies and copies without an Instance fail
    setup after the diagnostic has been saved.
    """
    unready.append(dict(model=model, operation=op.get('operation'), state=op.get('state'),
                        status=op.get('status'), instance=op.get('instance')))
    if op.get('instance'):
        instance_of[model] = op['instance']


def _model_vram_shares(control, shares, names, timeout=0, poll_seconds=.1):
    """Write existing Instance placement intent and retain its frozen reply.

    The first Instance can be Ready while later Images still activate, so a
    model the Instance snapshot does not list yet is waited for until the
    scene's readiness deadline, as `_source_copies` waits for later sources.
    """
    if not shares:
        return []
    deadline = time.monotonic() + timeout
    while True:
        instances = {row['id']: row['instance'] for row in control('GET', '/modelos/control/stats')['models']}
        missing = [names.get(model, model) for model in shares if names.get(model, model) not in instances]
        if not missing:
            break
        if time.monotonic() >= deadline:
            raise RuntimeError('Scene names model %s for a VRAM share and the guest lists %s after the readiness wait'
                               % (missing[0], sorted(instances)))
        time.sleep(poll_seconds)
    replies = []
    for model, value in shares.items():
        instance = instances[names.get(model, model)]
        value = operator.index(value)
        reply = control('POST', '/modelos/control/vram-share/%d/%d' % (instance, value))
        replies.append(dict(model=model, instance=instance, bytes=value, reply=reply))
    return replies


def _bind_original_models(control, cfg, excluded, deadline, poll_seconds=.1):
    """Resolve named boot Instances after registration, without requiring Ready."""
    scene = cfg['scene']
    instances = dict(scene.get('model_instances') or {})
    wanted = {model: name for model, name in (scene.get('model_names') or {}).items()
              if model not in excluded and model not in instances}
    while wanted:
        rows = {row['id'].casefold(): row for row in control('GET', '/modelos/control/stats')['models']}
        for model, name in tuple(wanted.items()):
            row = rows.get(name.casefold())
            if row and row.get('instance'):
                instances[model] = row['instance']
                del wanted[model]
        if not wanted:
            break
        if time.monotonic() >= deadline:
            raise RuntimeError('Scene models never registered: ' + json.dumps(wanted))
        time.sleep(min(poll_seconds, max(0, deadline - time.monotonic())))
    scene['model_instances'] = instances


def _source_copies(control, wanted, job, timeout=0, poll_seconds=.1):
    """Resolve each scene-named model Image device to the runtime's own source token.

    `POST /modelos/control/copies/post/<source>` takes a source token, which is `slot+1`
    (`os/platform/image.c:268`), never the device number the scene thinks in. The token moves with the
    segment layout, so read it from the guest's enumeration instead of writing a number down. Returns
    `(source, model, row)` per Image, in the scene's order.
    """
    # The first Instance can be Ready while later catalogue sources are still
    # starting. Enumeration is progressive; a missing later source is not a
    # permanent absence until the scene's existing readiness deadline expires.
    deadline=time.monotonic()+timeout
    observed=None
    while True:
        enumeration = control('GET', '/modelos/control/native-images')
        by_device = {int(row['device']): row for row in enumeration.get('native_sources') or []}
        if job is not None and enumeration!=observed:
            with (job/'source-enumerations.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(observed_monotonic=time.monotonic(),**enumeration))+'\n')
        observed=enumeration
        missing=[device for device in wanted.values() if int(device)not in by_device]
        if not missing:break
        if time.monotonic()>=deadline:
            raise RuntimeError('Scene names model Image device %s and the guest has %s after source readiness wait'
                               % (missing[0], sorted(by_device)))
        time.sleep(poll_seconds)
    rows = []
    for model, device in wanted.items():
        row = by_device[int(device)]
        rows.append((int(row['source']), model, row))
    if job is not None:
        save(job/'native-sources.json', dict(enumerated=enumeration.get('native_sources'), scene=wanted))
    return rows


def _model_routes(base, cases, cfg, models=()):
    """Keep logical trace identity separate from native Image and Instance.

    A direct URL selects each Instance. Homogeneous copies share the actual
    Image name in their HTTP body; the original logical IDs stay in Case rows.
    With a runtime snapshot, resolve exact model names and the scene's default
    to their actual Instance paths. JSON body names do not select a ModelOS
    Instance; unqualified /generate otherwise chooses the registry HEAD.
    """
    scene = cfg.get('scene') or {}
    instances = scene.get('model_instances') or {}
    served = {row['id'].casefold(): row for row in models}
    routes = {}
    if scene.get('unregistered_models'):
        raise RuntimeError('Scene models have no registered Instance: ' + json.dumps(scene['unregistered_models']))
    for row in cases:
        model_id = row.get('model_id','')
        instance = instances.get(model_id)
        url = '%s/generate/%s' % (base, instance) if instance is not None else base + '/generate'
        # The text component selects an Image by its actual model name.
        # Logical trace IDs remain in each Case; Instance identity is its URL. A many-model scene whose
        # Instances carry DIFFERENT Images names each one in `model_names`; without that, `scene.model`
        # is the single Image every Instance shares, which is the homogeneous case.
        target = (scene.get('model_names') or {}).get(model_id)
        if target is None:
            target = scene.get('model', model_id) if scene.get('copies') or instance is not None or 'model_id' not in row else model_id
        if instance is None and served:
            selected = served.get(str(target).casefold())
            if selected is None and model_id not in (scene.get('model_names') or {}):
                selected = served.get(str(scene.get('model', '')).casefold())
            if selected is None:
                raise ValueError('Scene model %r is not a registered Image: %s' % (target, sorted(served)))
            instance = selected['instance']
            target = selected['id']
            url = '%s/generate/%s' % (base, instance)
        routes[model_id] = dict(url=url, model=target)
    return routes



@contextmanager
def _batch_client(job, cfg, log_name, client=None):
    """Start the owned upstream client while its guest boots."""
    previous = job / ('client-before-%d' % time.time_ns())
    for name in ('client-ready.json', 'client-start.json', 'client-done.json', log_name):
        path = job / name
        if path.exists():
            previous.mkdir(exist_ok=True)
            path.rename(previous / name)
    save(job / 'job.json', cfg)
    chosen = Path(client) if client else Path(__file__).with_name('perf_client.py')
    with (job / log_name).open('w') as log, client_group(
            [cfg['python'], str(chosen), str(job)], stdout=log, stderr=subprocess.STDOUT,
            env=dict(os.environ)) as child:
        yield child


def _client_ready(job, child, log_name, timeout, vm=None):
    """Wait for the owned upstream client without releasing its traffic."""
    deadline = time.monotonic() + timeout
    while not (job / 'client-ready.json').exists():
        if child.poll() is not None or time.monotonic() > deadline:
            raise RuntimeError('Benchmark client failed initialization; see ' + log_name)
        if vm is not None and vm.poll() is not None:
            raise RuntimeError('Guest exited during perf client initialization')
        time.sleep(.1)


def _client_result(job, vm, base, model, child, log_name, process_start=None, init_timeout=120):
    """Wait for both owners before releasing any measured traffic."""
    _client_ready(job, child, log_name, init_timeout, vm)
    save(job / 'client-start.json', dict(
        base=base, served_model=model,
        qemu_pids=[vm.pid, *map(int, vm.record['vhost_threads'])],
        launcher=str(vm.run_dir / 'launcher.json'),
        process_start_observed_monotonic_ns=process_start))
    with client_affinity():
        while child.poll() is None:
            if vm.poll() is not None:
                raise RuntimeError('Guest exited during perf requests')
            time.sleep(.1)
    done = job / 'client-done.json'
    if child.returncode:
        error = json.loads(done.read_text()).get('error') if done.exists() else None
        raise RuntimeError(error or 'Benchmark client exited%d; see %s' % (child.returncode, log_name))
    if not done.exists():
        raise RuntimeError('Benchmark client wrote no result; see ' + log_name)
    return json.loads(done.read_text())


def _scene_client(command, vm, log):
    """A stopped guest ends its owned replay client, including grandchildren."""
    with client_group(command, stdout=log, stderr=subprocess.STDOUT) as child:
        while True:
            status = vm.poll()
            if status is not None:
                raise RuntimeError('Scene guest exited%d while its replay client was active' % status)
            try:
                return child.wait(timeout=.05)
            except subprocess.TimeoutExpired:
                pass


def closed_loop(job, inputs, cfg, vm, instance_of, base, child, served_names=None, control=None):
    """The standard closed batch, five repeats, routed to the Instance a scene selected.

    `perf_client.py` is the client the standard closed measurements already use: it reads `closed_shapes`
    and `closed_repeats`, invokes the stock `one_batch_server.run_one_case(batch_size=len(cases))` through
    `eval.boundary.measure`, and gates every stream against the original worker's reference. Two
    things make it reach a SELECTED Instance rather than the default:

    - `http_endpoint=/generate/<id>` -- `perf_client.py:102-117` wraps `requests.post` to rewrite the final
      `/generate`, after `boundary.measure`'s own payload/text wrapper, so the payload accounting is the
      stock accounting and only the URL moves.
    - `model_name` is the Image the Instance actually carries (`Qwen3-8B`), taken from the scene's
      `model_names`, not the carrier's default.
    """
    routes = dict(instance_of or {})
    for model, instance in (cfg['scene'].get('model_instances') or {}).items():
        routes.setdefault(model, instance)
    if not routes:
        # A single-model scene names no Instance because it does not need to:
        # the boot created one and its row says which. Read it rather than
        # demanding the configuration spell out a number the configuration
        # cannot know. `control` is this scene's own connection.
        stats = control('GET', '/modelos/control/stats') if control else {}
        model = cfg['scene'].get('closed_model') or cfg['scene'].get('model')
        rows = [row for row in stats.get('models') or [] if row.get('instance')]
        chosen = next((row for row in rows if row['id'] == model), rows[0] if rows else None)
        if chosen is None:
            raise ValueError('A closed batch needs the Instance it should be routed to')
        routes[chosen['id']] = chosen['instance']
    # One HTTP endpoint cannot fan out, and the standard closed measurement is one model. The scene names it.
    model = cfg['scene'].get('closed_model') or next(iter(routes))
    if model not in routes:
        raise ValueError('closed_model %r is not an Instance this scene activated: %s' % (model, sorted(routes)))
    instance = routes[model]
    # The Image the selected Instance actually carries: the scene's `model_names` maps a logical model to
    # the Image name its Instance holds, and the carrier's `model` is only a fallback.
    names = dict(cfg['scene'].get('model_names') or {})
    names.update(served_names or {})
    served = names.get(model) or model
    current = dict(cfg, engine='modelos', protocol='sglang', model=served,
                   url=base + '/generate', http_endpoint='/generate/%d' % instance,
                   corpus=cfg['corpus'],
                   # The standard client copies `reference_corpus` into the job and, for a engine that is
                   # not ModelOS, builds an open pool from `open_shapes`. This scene measures the closed
                   # batch only, so the original corpus is the reference and both open knobs are empty.
                   reference_corpus=cfg.get('reference_corpus') or cfg['corpus'],
                   open_rates=[], open_shapes=[])
    # The standard client reads `job.json`; this job runs one closed batch, so the closed configuration
    # replaces the replay configuration the scene wrote.
    save(job / 'job.json', current)
    result = _client_result(job, vm, base, served, child, 'closed.log', init_timeout=180)
    save(job / 'closed.json', dict(model=model, instance=instance, served_model=served, result=result))
    return result


def scene(job, inputs, cfg):
    """One configured ModelOS Request scene, using the canonical compiled client.

    Activation and measured traffic are separate. No component, CPU or GPU
    suite runs ahead of measurement; all actual outputs/counters are retained.
    """
    import http.client
    from eval.counters import decode, decode_instances

    disk = Path(inputs['build']['disk'])
    target = cfg['scene']['model']
    data_disks=cfg.get('data_disks')
    if data_disks is None:data_disks=inputs['build'].get('model_disks',[])
    from eval.scene_prefix import cache_disks, probe as prefix_probe
    prefix_function = cfg.get('prefix_function')
    writable_disks = cache_disks(job, prefix_function)
    closed_batch = bool(cfg.get('closed_shapes'))
    with ExitStack() as clients:
        child = clients.enter_context(_batch_client(job, cfg, 'closed.log')) if closed_batch else None
        with launch(['qemu-system-x86_64'], job / 'guest',
                profile=cfg.get('profile', 'small'), timing_disk=disk,
                firmware_disk=disk, nvme=True,
                role_memory_mib=requested_role_memory(inputs['build']),
                data_disks=[entry['path'] for entry in data_disks],
                writable_disks=writable_disks) as vm, clients, closing(
                    http.client.HTTPConnection(vm.host, cfg.get('port', 8000), timeout=30)) as connection:
            def control(method, path):
                try:
                    try:
                        connection.request(method, path, body=b'')
                        response = connection.getresponse(); data = response.read()
                    except (ConnectionResetError, BrokenPipeError, http.client.RemoteDisconnected):
                        # The owner closes a keep-alive idle for 30 s, as a long
                        # measured scene leaves this one; open a new connection.
                        connection.close()
                        connection.request(method, path, body=b'')
                        response = connection.getresponse(); data = response.read()
                    if response.status not in (200, 202):
                        raise RuntimeError('%s %s returned%d: %s' % (method, path, response.status, data.decode(errors='replace')))
                    return json.loads(data)
                except OSError as error:
                    # Retain each failed attempt and three CPU snapshots. Startup
                    # callers may retry within their existing readiness deadline.
                    states = []
                    for _ in range(3):
                        try:
                            states.append(vm.qmp('human-monitor-command', {'command-line': 'info registers -a'}))
                        except Exception as qmp_error:
                            states.append({'qmp_error': repr(qmp_error)})
                        time.sleep(1)
                    save(vm.run_dir / ('control-timeout-%d.json' % time.time_ns()), dict(method=method, path=path, error=repr(error), registers=states))
                    raise RuntimeError('Scene control %s %s failed: %r' % (method, path, error)) from error

            deadline = time.monotonic() + cfg.get('ready_timeout_s', 600)
            while True:
                try: before = control('GET', '/modelos/control/stats'); break
                except RuntimeError as error:
                    if not isinstance(error.__cause__, OSError) or vm.poll() is not None or time.monotonic() >= deadline:
                        raise
                    connection.close()
                    time.sleep(.1)
            from urllib.parse import quote
            for identity in cfg['scene'].get('unload_models', []):
                # HTTP readiness precedes activation. Unload is legal only once
                # this named Instance has actually bound its model; a refused
                # command does not become pending merely because HTTP was 200.
                row=next((row for row in before['models'] if row['id']==identity),None)
                if row is not None and row['state']=='unloaded':continue
                before,_=model_state(control,identity,'ready',max(0, deadline - time.monotonic()))
                # The unscoped route selects registry insertion order rather than
                # the Image the scene named.
                path = '/modelos/control/unload/' + quote(identity)
                reply=control('POST',path)
                with (job/'lifecycle-controls.jsonl').open('a') as record:
                    record.write(json.dumps(dict(model=identity,method='POST',path=path,response=reply))+'\n')
                if reply.get('accepted') is False:
                    raise RuntimeError('Scene unload refused: '+identity+' '+json.dumps(reply))
                while True:
                    before=control('GET','/modelos/control/stats')
                    state=next(row['state'] for row in before['models'] if row['id']==identity)
                    if state=='unloaded':break
                    if state=='failed' or vm.poll() is not None or time.monotonic()>=deadline:
                        raise RuntimeError('Scene model unload failed: '+identity+' '+state)
                    time.sleep(.1)
            active=before
            for identity in [*cfg['scene'].get('load_models',[]),target]:
                # A row can be absent until the boot registers that Image, so
                # read it tolerantly: an absent row is waited out below.
                model=next((row for row in active['models'] if row['id']==identity),None)
                if model is not None and model['state']!='ready':
                    control('POST','/modelos/control/load/'+quote(identity))
                active,_=model_state(control,identity,'ready',max(0, deadline - time.monotonic()))
                save(job/'activation.json',dict(before=before,after=active,target=target))
            # Copies for the many-model host: each is admitted from the same immutable Image with its own private
            # weights and KV. `copies/post` takes no body (http-owner.c:548) and its reply carries the admitted
            # `instance`. It runs AFTER the default model is ready: a copy admitted onto an engine with no model bound
            # is accepted, reports ready, and then rejects every Request with EINVAL (measured: SERVE_READY mm=none,
            # four instances, 16 MODEL_REQUEST_ERROR -22).
            #
            # A heterogeneous scene needs the same thing from a DIFFERENT Image. `POST
            # /modelos/control/copies/post/<source>` activates one from a numbered native source
            # (`activation-control.h:52` -> `mos_engine_native_copy_from_post(source-1, ...)`), where the
            # source is the runtime's own slot for that Image. `source_copies` maps a logical model to
            # that slot, so one guest runs an Instance per Image with each request carrying its own
            # Image name (`model_names`).
            copies = int(cfg['scene'].get('copies') or 0)
            instance_of = {}
            copy_ids = _copy_model_ids(cfg['corpus'], copies) if copies else []
            #
            # The scene names the DEVICE of each Image (`source_copies: {model: device}`); the runtime's
            # source token is not the device, so resolve it from the runtime's own enumeration rather than
            # hardcoding a number that moves with the segment layout. `native-images` reports
            # {source, slot, device, bytes} per Image, where `source` is slot+1 (image.c:268).
            wanted = cfg['scene'].get('source_copies') or {}
            shares = cfg['scene'].get('vram_shares') or {}
            existing_shares = {model: value for model, value in shares.items() if model not in wanted and model not in copy_ids}
            share_replies = _model_vram_shares(control, existing_shares, cfg['scene'].get('model_names') or {},
                                               max(0, deadline - time.monotonic()))
            if share_replies:
                save(job/'vram-shares.json', dict(controls=share_replies, boundary='Existing Instance placement intent; no immediate resident-group migration is implied. Copy shares are passed with queued creation.'))
            _bind_original_models(control, cfg, set(wanted) | set(copy_ids), deadline)
            source_copies = _source_copies(control, wanted, job,max(0, deadline - time.monotonic())) if wanted else []
            instance_of = _activate_copies(control, source_copies, copy_ids, shares,
                cfg['scene'].get('instance_classes'), cfg, job, deadline)
            if cfg['scene'].get('instance_classes'):
                current = control('GET', '/modelos/control/stats')
                bindings = []
                for model, requested in cfg['scene']['instance_classes'].items():
                    identity = cfg['scene'].get('model_names', {}).get(model, model)
                    row = next((r for r in current['models'] if r['id'] == identity), {})
                    instance = instance_of.get(model, row.get('instance'))
                    reply = control('GET', '/modelos/control/class/%d' % instance) if instance else None
                    bindings.append(dict(model=model, instance=instance, requested=requested, reply=reply))
                save(job/'instance-classes.json', dict(bindings=bindings,
                    boundary='Class selected at copy creation; these are actual owner class/channel replies, not a request to migrate a retained binding.'))
            if instance_of:
                # Merge rather than replace: a scene may name some Instances itself (a source copy's number is
                # only known after activation) and let activation fill the rest.
                merged = dict(cfg['scene'].get('model_instances') or {})
                for model, instance in instance_of.items():
                    if instance is not None:
                        merged[model] = instance
                cfg['scene']['model_instances'] = {k: v for k, v in merged.items() if v is not None}
            if not cfg['scene'].get('model_instances'):
                cfg['scene'].pop('model_instances', None)
            if cfg['scene'].get('policy'):
                instance = next(row['instance'] for row in active['models'] if row['id'] == target)
                selection = control('POST', '/modelos/control/policy/%d/%s' % (instance, cfg['scene']['policy']))
                # The reply is the policy and the placement table the Instance
                # now holds, which is what the results line records.
                save(job/'policy.json', selection)
            profile_start = control('GET', '/modelos/control/stats')
            save(job/'profile-start.json', profile_start)
            try:
                execution_start = control('GET', '/modelos_stats')
            except RuntimeError as error:
                execution_start = dict(error=repr(error))
            save(job/'execution-start.json', execution_start)
            from eval.linux_image import Cycles
            owner_cycles = clients.enter_context(closing(Cycles(tid=vm.record['vcpus'][0]['tid'], guest=True)))
            owner_cycles.start()
            cases = [json.loads(line) for line in Path(cfg['corpus']).read_text().split('\n') if line.strip()]
            # A closed corpus carries `shape`/`input_ids`/`references` and NO per-row `model_id`: the batch is one
            # model by construction, and the standard closed client selects rows by shape. A replay maps each row
            # to its own Instance, so only a replay corpus needs routes (a lane Turn88's B16 scenes are closed).
            base = 'http://%s:%d' % (vm.host, cfg.get('port', 8000))
            # A closed scene does no replay setup at all: its corpus has `shape`/`input_ids`/`references` and
            # neither `arrival_ns` nor `model_id`, so building replay routes or a replay config would fail on
            # the very corpus the standard closed client consumes (a lane Turn88).
            config = None if closed_batch else dict(engine='modelos', protocol='sglang', model=target,
                url=base+'/generate', replay=cfg['corpus'],
                # A recorded trace keeps its arrival SHAPE when every arrival and the duration are scaled by the
                # same factor (eval/loadgen/client.py, the replay scale). A scene that wants a bounded diagnostic -- the qwen4 hour
                # trace starts at 166 s and spans 3592 s, so a few minutes of it is almost entirely idle -- sets
                # `replay_time_scale` and states that the arrivals are compressed, not that the trace was shortened.
                replay_time_scale=float(cfg['scene'].get('replay_time_scale') or 1),
                # Recorded agents: each client's next turn waits for its last answer.
                closed_clients=bool(cfg['scene'].get('closed_clients')),
                think_s=float(cfg['scene'].get('think_s') or 0),
                # Per-model TTFT and time-a-token targets times one scale (RQ1); the client judges and
                # sends each request's deadline by them. Absent, the fixed interactive/server tiers stand.
                slo=cfg['scene'].get('slo'),
                model_map=_model_routes(base, cases, cfg, profile_start['models']),
                allow_missing_reference=True, capture_reference=True, diagnostic=True,
                timeout_ms=cfg.get('request_timeout_ms', 120000),
                launcher_manifest=str(vm.run_dir/'launcher.json'),
                qemu_pids=[vm.pid, *map(int, vm.record['vhost_threads'])],
                output=str(job/'requests.json'), raw_output=str(job/'observed.jsonl')) if not closed_batch else None
            # A closed scene's measurement is the standard client's batch, so the
            # replay configuration above is `None`; an activation or parking
            # sample still issues its own replay corpus through this client, and
            # it needs a base configuration of its own. `closed_batch` only
            # decides how the ROUTES are built, not whether a sample may run.
            sample_base = config if config is not None else dict(
                engine='modelos', protocol='sglang', model=target, url=base+'/generate',
                allow_missing_reference=True, diagnostic=True,
                timeout_ms=cfg.get('request_timeout_ms', 120000),
                launcher_manifest=str(vm.run_dir/'launcher.json'),
                qemu_pids=[vm.pid, *map(int, vm.record['vhost_threads'])])
            def requests(name,corpus=None,**options):
                current=dict(sample_base,output=str(job/(name+'.json')),raw_output=str(job/(name+'-observed.jsonl')))
                current.update(options)
                if corpus is not None:
                    current['replay']=corpus
                    rows=[json.loads(line) for line in Path(corpus).read_text().split('\n') if line.strip()]
                    current['model_map']=_model_routes(base, rows, cfg, active['models'])
                path=job/(name+'-config.json');save(path,current)
                log_path=job/(name+'.log')
                with log_path.open('w') as log, client_affinity():
                    code=_scene_client([str(job/'loadgen'),str(path)],vm,log)
                path = Path(current['output'])
                row = json.loads(path.read_text()) if not code or path.exists() else {}
                if code and not (current.get('window_s') and code == 143 and row.get('partial')):
                    raise RuntimeError('Scene client exited%d (%s): %s' %
                        (code,log_path,log_path.read_text(errors='replace')[-3000:]))
                return row
            closed = None
            windows = cfg['scene'].get('windows')
            if not windows and cfg['scene'].get('paired'):
                from eval.paired import windows as paired_windows
                windows = paired_windows(cfg['corpus'], **cfg['scene']['paired'])
            if windows:
                measured = dict(pass_=True, windows=[])
                bound = dict(cfg['scene'].get('model_instances') or {})
                last_shares = dict(cfg['scene'].get('vram_shares') or {})
                copy_specs = {model: (source, cfg['scene'].get('instance_classes', {}).get(model),
                                     last_shares.get(model, 0)) for source, model, _ in source_copies}
                last_limits = {}
                for index, window in enumerate(windows):
                    if window.get('instances'):
                        cfg['scene'].update({key: dict(value) for key, value in window['instances'].items()})
                        point_due = time.monotonic() + cfg.get('ready_timeout_s', 600)
                        shares = cfg['scene']['vram_shares']
                        classes = cfg['scene']['instance_classes']
                        setup = job/('window-%d-setup' % index); setup.mkdir()
                        with (setup/'setup-events.jsonl').open('a', buffering=1) as journal:
                            journal.write(json.dumps(dict(event='begin', label=window['label'], at_ns=time.monotonic_ns()))+'\n')
                            while True:
                                active = control('GET', '/modelos/control/stats')
                                rows = {row['instance']: row for row in active['models']}
                                if all(rows.get(instance, {}).get('live') == 0 for instance in bound.values()):
                                    break
                                if time.monotonic() >= point_due:
                                    raise RuntimeError('Previous window requests did not drain: '+window['label'])
                                time.sleep(.1)
                            journal.write(json.dumps(dict(event='drained', at_ns=time.monotonic_ns(),
                                models=[rows[instance] for instance in bound.values()]))+'\n')
                            sources = _source_copies(control, cfg['scene']['source_copies'], setup,
                                max(0, point_due-time.monotonic())) if cfg['scene']['source_copies'] else []
                            desired = {model: (source, classes.get(model), shares.get(model, 0))
                                       for source, model, _ in sources}
                            retiring = {model: bound[model] for model, spec in copy_specs.items()
                                if desired.get(model) != spec or rows[bound[model]]['state'] not in ('ready', 'parked')}
                            pending = set(retiring.values()); accepted = set()
                            while pending:
                                rows = {row['instance']: row for row in control('GET', '/modelos/control/stats')['models']}
                                for instance in tuple(pending):
                                    row = rows.get(instance, {})
                                    if row.get('state') == 'unloaded' and row.get('live') == 0:
                                        journal.write(json.dumps(dict(event='unloaded', at_ns=time.monotonic_ns(), model=row))+'\n')
                                        pending.remove(instance)
                                    elif row.get('live') == 0 and instance not in accepted:
                                        reply = control('POST', '/modelos/control/unload/%d' % instance)
                                        journal.write(json.dumps(dict(event='unload', at_ns=time.monotonic_ns(), instance=instance, reply=reply))+'\n')
                                        if reply.get('accepted') is not False: accepted.add(instance)
                                if pending:
                                    if time.monotonic() >= point_due:
                                        raise RuntimeError('Copies did not publish unloaded/live=0: '+str(sorted(pending)))
                                    time.sleep(.1)
                            for model in retiring:
                                del bound[model]; del copy_specs[model]
                            cfg['scene']['model_instances'] = {model: bound[model] for model in copy_specs}
                            _bind_original_models(control, cfg, set(cfg['scene']['source_copies']), point_due)
                            limits = {instance: shares.get(model, 0) for model, instance in cfg['scene']['model_instances'].items()
                                      if model not in copy_specs}
                            if limits != last_limits:
                                for instance, value in [*( (instance, 0) for instance in last_limits), *limits.items()]:
                                    reply = control('POST', '/modelos/control/vram-share/%d/%d' % (instance, value))
                                    journal.write(json.dumps(dict(event='share', at_ns=time.monotonic_ns(), instance=instance, bytes=value, reply=reply))+'\n')
                            missing = [row for row in sources if row[1] not in copy_specs]
                            if missing:
                                added = _activate_copies(control, missing, [], shares, classes, cfg, setup, point_due)
                                cfg['scene']['model_instances'].update(added)
                            bound = dict(cfg['scene']['model_instances']); copy_specs = desired; last_limits = limits
                            active = control('GET', '/modelos/control/stats')
                            journal.write(json.dumps(dict(event='end', at_ns=time.monotonic_ns(),
                                bindings=bound, copy_specs=copy_specs, models=active['models']))+'\n')
                    start = _paired_start(control, vm, job, target, window) if window.get('arm') else {}
                    row = requests('window-%d' % index, window['corpus'],
                        **{key: window[key] for key in ('slo', 'closed_clients', 'timeout_ms', 'window_s') if key in window})
                    if start:
                        start['profiles']['after'] = control('GET', '/modelos/control/stats').get('instance_profiles', [])
                    measured['windows'].append(dict(label=window['label'], measurements=row, **start))
                    measured['pass_'] &= not row.get('partial') and row.get('complete') == row.get('requests')
                    save(job/'window-results.json', measured)
                    if row.get('partial') and index + 1 < len(windows):
                        while any(model.get('live') for model in control('GET', '/modelos/control/stats')['models']):
                            time.sleep(.1)
                if any(window.get('arm') for window in windows):
                    from eval.paired import report
                    measured['paired'] = report(measured['windows'])
                    save(job/'window-results.json', measured)
            elif closed_batch:
                # A closed scene's measurement IS the batch; the replay below would be a second, different
                # measurement wearing the scene's name, and its 16 rows are not the batch's inputs.
                measured = dict(pass_=True, boundary='closed batch only; the replay is not run for this scene')
            else:
                measured = requests('requests')
            prefix_result = None
            if prefix_function is not None:
                prefix_result = prefix_probe(job, prefix_function, cases, target,
                    control, requests, model_state, cfg.get('ready_timeout_s', 600),
                    sample_base['model_map'])
            if closed_batch:
                # A closed-loop batch is NOT a replay: the standard client issues the whole batch at one
                # instant, repeats it, and compares each stream against the original worker's reference.
                # The compiled loadgen replays arrivals (`replay`) and knows nothing about closed_shapes,
                # so routing a B16 batch through it produced 16 sequential arrivals and one repeat --
                # sequential open traffic wearing a closed batch's name (a lane Turn88).
                closed = closed_loop(job, inputs, cfg, vm, instance_of, base, child,
                                     served_names=cfg['scene'].get('model_names') or {}, control=control)
            parking=None
            if cfg['scene'].get('park_samples'):
                corpus=cfg['scene'].get('park_corpus') or cfg['scene'].get('reference_corpus')
                if not corpus:
                    raise ValueError('A parking scene needs park_corpus: the traffic a wake must complete')
                parking=parked_cost(control,requests,target,cfg['scene']['park_samples'],job,
                    cfg.get('ready_timeout_s',600),corpus)
            gap=None
            if cfg['scene'].get('gap_sessions'):
                gap=gap_cost(control,requests,target,cfg['scene']['gap_sessions'],job,cfg.get('ready_timeout_s',600))
            activation=None
            if cfg['scene'].get('activation_samples'):
                activation=activation_cost(control,requests,target,cfg['scene'].get('resident_corpus'),
                    cfg['scene']['activation_samples'],cfg['scene']['activation_storage'],job,cfg.get('ready_timeout_s',600),
                    cfg['scene'].get('activation_corpus'))
            stats, management, stats_error = _post_traffic_stats(control)
            guest_cycles = owner_cycles.stop()
            execution = dict.fromkeys(('cpu_cycles', 'threads', 'interrupts'))
            mask = stats.get('cpu_cycle_mask')
            if mask is not None and mask == execution_start.get('cpu_cycle_mask') and all(
                    row.get('cpu_cycles') is not None for row in (execution_start, stats)):
                execution['cpu_cycles'] = (stats['cpu_cycles'] - execution_start['cpu_cycles']) & mask
            if all(row.get('interrupts') is not None for row in (execution_start, stats)):
                execution['interrupts'] = stats['interrupts'] - execution_start['interrupts']
            if all(row.get('threads') is not None for row in (execution_start, stats)):
                execution['threads'] = max(execution_start['threads'], stats['threads'])
            execution.update(
                cycle_boundary='Owner core architectural unhalted cycles between HTTP snapshots; excludes AP workers, includes traffic setup/control and owner waits; missing when the guest has no fixed cycle counter',
                thread_boundary='Acknowledged online permanent execution contexts, including parked APs; observed at the two HTTP snapshots, not configured vCPUs or scheduler tasks',
                interrupt_boundary='All cores: delivered wake/timer and spurious external interrupt entries between HTTP snapshots; exceptions excluded')
            execution['cpu_cycles_perf'] = dict(value=guest_cycles, timing=owner_cycles.timing,
                error=owner_cycles.error, owner_tid=vm.record['vcpus'][0]['tid'], exclude_host=True)
            if execution['cpu_cycles'] is None:
                execution.update(cpu_cycles=guest_cycles,
                    cycle_boundary='Hardware unhalted cycles of guest vCPU 0 via perf_event_open on its pinned QEMU thread; enabled after the initial HTTP snapshot, disabled after the final snapshots; excludes host/KVM execution and AP workers; no time conversion or multiplex scaling')
            scoped = decode_instances(profile_start.get('instance_profiles', []),
                                      management.get('instance_profiles', []))
            save(job/'profile.json', dict(stats=stats, counters=decode(stats),
                                        instance_profiles=scoped, management=management, stats_error=stats_error))
            # A closed batch's verdict is the standard client's own: it gates every stream against the
            # original worker's reference and reports what completed of what was issued. A replay's is the
            # completeness comparison. Never let the replay stub decide a closed scene's pass.
            closed_pass = measured.get('pass_') if windows else None
            if closed is not None:
                closed_pass = closed.get('pass_') is True
            if windows:
                closed_pass = measured['pass_'] and closed_pass is not False
            return dict(pass_=(closed_pass if closed_pass is not None else measured.get('complete')==len(cases)) and (parking is None or all(row['traffic']['complete']==parking['cases'] for row in parking['samples'])) and (activation is None or all(row['traffic']['complete']==row['cases'] and (row['resident_traffic'] is None or row['resident_traffic']['complete']==row['resident_traffic']['requests']) for row in activation['samples'])), diagnostic=True,
                measurements=measured, counters=decode(stats),instance_profiles=scoped,stats_error=stats_error,parking=parking,activation=activation, **execution,
                # Which Image each Instance bound, independent of whether traffic finished: a copy that loaded and
                # then failed to forward still has a `bound_image`, and that is the fact the images table reports.
                copies=json.loads((job/'copies.json').read_text()) if (job/'copies.json').is_file() else None,
                prefix_function=prefix_result,
                gap_sessions=gap,
                closed=closed,
                boundary=('Original replay and separate post-replay prefix disk function probe; '
                    'profile includes probe work, no performance qualification' if prefix_result is not None else
                    'Configured model traffic only, shared canonical owner and compiled HTTP client; activation excluded, other resident models listed in activation.json; request counts accepted and mismatches observed'))


def guest(job):
    import signal

    def interrupted(signum, frame):
        raise SystemExit(f"terminated by signal {signum}")

    for signum in [signal.SIGTERM, signal.SIGINT, signal.SIGHUP]:
        signal.signal(signum, interrupted)
    inputs = json.loads((job / "inputs.json").read_text())
    cfg = inputs.get("perf") or inputs["lifecycle"]
    if (job / "perf-prepared.json").exists():
        cfg = dict(cfg, **json.loads((job / "perf-prepared.json").read_text()))
    result = dict(pass_=False, diagnostic=True, **{k: v for k, v in inputs.get('build', {}).items()
        if k.startswith('kernel_text_')})
    try:
        verify(cfg)
        if cfg.get("scene"):
            result.update(scene(job, inputs, cfg))
            return 0 if result["pass_"] else 1
        keys = ["engine", "python", "oracle_provenance"]
        if not (cfg.get("replay") or cfg.get("replays") or cfg.get("lifecycle") or cfg.get("cold_sample")):
            keys += ["corpus", "long_corpus", "open_rates", "open_duration"]
        for key in keys:
            if key not in cfg:
                raise ValueError("Missing perf manifest field: " + key)
        if cfg["engine"] == "modelos" and not (
            cfg.get("reference_corpus") or cfg.get("replay") or cfg.get("replays") or cfg.get("cold_sample")
        ):
            raise ValueError("ModelOS perf requires own original-worker reference_corpus")
        config = dict(cfg)
        # A same-session interleaved pair may use one repeat per guest turn;
        # the ordinary plan run retains five closed and three open repeats.
        for name, default in (("open_repeats", 3), ("closed_repeats", 5)):
            repeats = config.setdefault(name, default)
            if type(repeats) is not int or repeats < 1:
                raise ValueError("Perf repeat count must be a positive integer: " + name)
        if cfg["engine"] == "modelos" and not cfg.get("payload"):
            config.setdefault("gpu_paths", inputs["build"].get("gpu_paths", []))
        config.setdefault("open_shapes", ["128/128", "mixed"])
        # Ordinary jobs initialize before boot, including cold-start measurements.
        with ExitStack() as clients:
            child = clients.enter_context(_batch_client(job, config, 'client.log'))
            _client_ready(job, child, 'client.log', 120)
            modelos = cfg["engine"] == "modelos"
            payload = ["qemu-system-x86_64"] if modelos else cfg["payload"]
            disk_path = inputs["build"]["disk"] if modelos else cfg.get("disk")
            disk = Path(disk_path) if disk_path else None
            if cfg.get("cold_sample"):
                from eval.cold import sample_files
                result["cold_files"] = sample_files(cfg, payload, disk, job)
            with launch(
                payload,
                job / "guest",
                profile=cfg.get("profile", "small"),
                timing_disk=disk,
                no_disk=disk is None,
                firmware_disk=disk if modelos else None,
                nvme=modelos,
                role_memory_mib=cfg.get("guest_memory_mib"),
                data_disks=[disk["path"] for disk in cfg.get("data_disks",[])],
            ) as vm, clients:  # Close the registered client before the guest; the outer exit is empty.
                base = f"http://{vm.host}:{cfg.get("port",8000)}"
                markers = None
                if cfg.get("cold_sample"):
                    from eval.cold import watch_markers, BOOT_MARKERS
                    watched = dict(BOOT_MARKERS)
                    if cfg["cold_sample"].get("process_marker"):
                        watched["server_process_start"] = cfg["cold_sample"]["process_marker"]
                    markers = watch_markers(vm.run_dir / "eval-boot.log", markers=watched)
                # A lifecycle frontend waits for serial model loading and JIT.
                # Honor Backend.start's existing setup allowance rather than
                # cutting it short at the ordinary HTTP readiness deadline.
                # The suite's whole-job cap still includes setup and traffic.
                deadline = time.monotonic() + max(cfg.get('ready_timeout_s', 600), 1200 if cfg.get('lifecycle') else 0)
                while True:
                    boot_log = (vm.run_dir / "eval-boot.log")
                    if cfg.get("lifecycle") and boot_log.exists() and "Out of memory: Killed process" in boot_log.read_text(errors="replace"):
                        raise RuntimeError("Guest OOM during baseline startup; see guest/eval-boot.log")
                    try:
                        if cfg["engine"].startswith("sglang") and not (cfg.get("cold_sample") or cfg.get("lifecycle")) and (
                            "The server is fired up and ready to roll!"
                            not in (vm.run_dir / "eval-boot.log").read_text(errors="replace")
                        ):
                            raise ValueError("SGLang model warmup is still running")
                        if cfg.get("lifecycle"):
                            ready=job/"lifecycle/ready.json"
                            if not ready.exists():raise ValueError("Lifecycle second engine still warming")
                            state=json.loads(ready.read_text())
                            if state.get("error"):raise RuntimeError("Lifecycle startup failed: "+state["error"])
                        if cfg["engine"] == "modelos" and not (cfg.get("cold_sample") or cfg.get("lifecycle")):
                            # HTTP readiness precedes activation; a warm-engine scene sends its first
                            # timed request only once every Instance has bound its model.
                            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                            with opener.open(base + "/modelos/control/stats", timeout=2) as reply:
                                states = [row["state"] for row in json.load(reply)["models"]]
                            if not states or "activating" in states:
                                raise ValueError("ModelOS Instance is still activating")
                        model = served_model(base, cfg)
                        break
                    except (OSError, ValueError, KeyError, IndexError, TypeError):
                        if vm.poll() is not None or time.monotonic() > deadline:
                            raise RuntimeError(
                                "Perf HTTP readiness failed; see guest/eval-boot.log"
                            )
                        time.sleep(0.2)
                ready_ns = time.monotonic_ns()
                vm.verify()
                measured = _client_result(job, vm, base, model, child, 'client.log',
                    (markers or {}).get('server_process_start'))
                if not measured['pass_']:
                    raise RuntimeError(measured.get('error', 'Benchmark client failed'))
                result.update(measured)
                if cfg.get("cold_sample"):
                    from eval.cold import phases
                    result["cold_start"]["cold_files"] = result["cold_files"]
                    result["cold_start"]["phases"] = phases((vm.run_dir / "eval-boot.log").read_text(errors="replace"))
                    resumed = vm.record["guest_resume_monotonic_ns"]
                    result["cold_start"]["host_markers_after_resume_ns"] = dict(
                        {name: at - resumed for name, at in markers.items()},
                        harness_ready=ready_ns - resumed)
    except BaseException as error:
        result["error"] = repr(error)
    finally:
        if (job/'window-results.json').exists():
            result['windows'] = json.loads((job/'window-results.json').read_text())
        result["vendor_after"] = hex(vendor())
        if result["vendor_after"] == "0xffff":
            STOP.write_text("ModelOS real vendor ffff; last guest " + str(job) + "\n")
        if cfg.get('timeline_capture', {}).get('stages'):
            from eval.bench.stages import collect
            result['stages'] = collect(job)
        if cfg.get("scene"):
            try:
                observed = stages(job)
                result["request_breakdown"] = observed["request_breakdown"]
                result["request_phase_boundary"] = observed["request_phase_boundary"]
                result["activation"] = result.get("activation") or observed["activation"]
            except (OSError, ValueError, KeyError) as error:
                result["stage_error"] = repr(error)
        save(job / "perf-done.json", result)
    return 0 if result["pass_"] else 1


if __name__ == "__main__":
    # The public entry point is ./modelos test perf; this is its flock child.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    raise SystemExit(guest(Path(sys.argv[1])))
