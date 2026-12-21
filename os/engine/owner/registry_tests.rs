// SPDX-License-Identifier: MIT
//! Registry metadata ownership only. The allocation port is the boot's own
//! typed `platform::objects` pool; a test provisions one RAM range and gets
//! the same object numbers, the same `Capacity`/`Busy` refusals and the same
//! direct-map alias a guest sees.
use {super::*, crate::InstanceState};
extern crate std;
use self::std::boxed::Box;
/// Retire and free a retired Instance's workspace and its registry entry.
pub unsafe fn destroy(id: u64) -> Result<()> {
    let p = find(id)?;
    if (*p).ready {
        if (*p).instance.assume_init_ref().state() != InstanceState::Retired {
            return Err(Error::State);
        }
    }
    free_workspace(p)?;
    // The workspace may now be gone even if freeing the Entry is refused.
    // Reject get/reload rather than exposing retired tables that no longer
    // have backing. Retry destruction keeps this metadata-only owner reachable.
    (*p).ready = false;
    let mut previous = null_mut::<Entry>();
    let mut at = *addr_of!(HEAD);
    while at != p {
        previous = at;
        at = (*at).next;
    }
    let next = (*p).next;
    let owner = (*p).owner;
    // A rejected free keeps the entry reachable, including its reset.
    crate::platform::objects::with_memory(|memory| memory.free(owner)).map_err(|_| Error::Engine)?;
    if previous.is_null() {
        addr_of_mut!(HEAD).write(next);
    } else {
        (*previous).next = next;
    }
    Ok(())
}
/// The registry is one process-wide list and `NEXT`, so a test that publishes
/// an Entry and a test that asserts the list is empty cannot interleave. It is
/// the pool's lock too: both hold live objects in the same table.
use crate::platform::objects::SERIAL;
/// The pool is one table too, and its ranges may not overlap, so each test
/// names its own range. 16 MiB holds every Entry and workspace here.
const RAM_BYTES: usize = 16 << 20;
/// The pool stores physical addresses and the caller adds the boot's direct
/// map base, so a host range is registered at `pointer - DIRECT`: the alias
/// the pool hands back is the host allocation itself.
fn provision() -> std::sync::MutexGuard<'static, ()> {
    let serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    use crate::memory::Range;
    extern crate std;
    use self::std::{sync::Mutex, vec, vec::Vec};
    /// One range per test, kept alive: the pool does not own the host bytes,
    /// and a dropped range would leave a live object pointing at freed pages.
    static RANGES: Mutex<Vec<usize>> = Mutex::new(Vec::new());
    unsafe {
        let mut ranges = RANGES.lock().unwrap_or_else(|e| e.into_inner());
        let bytes = vec![0u64; RAM_BYTES / 8].into_boxed_slice();
        let pointer = bytes.as_ptr() as u64;
        core::mem::forget(bytes);
        // A host test's base is zero, so a host pointer IS a physical
        // address and the pool hands back the allocation it was given.
        ranges.push(pointer as usize);
        crate::platform::objects::with_memory(|memory| memory.add_range(crate::memory::Tier::Ram, Range {
            address: pointer,
            bytes: RAM_BYTES as u64,
        }))
        .unwrap();
    }
    serial
}
fn header(key: u64) -> crate::image::Envelope {
    crate::image::Envelope {
        key, bytes: 1 << 20, layers: 8, hidden: 512, kv_heads: 2, vocab: 1000,
        family: 1, programs: 12, sequence: 32, output: 16, batch: 2, rows: 4,
    }
}
fn image() -> Image {
    use crate::Envelope;
    let b = Envelope {
        host: 2590, device: 2590, weights_host: 20, weights_device: 20, request_host: 10, request_device: 10,
        max_prompt: 16, max_output: 16, max_sequence: 32, vocab: 100, max_batch: 257, prefill_quantum: 16,
    };
    Image::candidate(1, b)
}

pub(crate) unsafe fn registered() -> u64 {
    let image = image();
    prepare(image, Policy::Deadline, false).unwrap()
}

unsafe fn retire_fixture(id: u64) {
    get(id).unwrap().quiesce().unwrap();
    get(id).unwrap().retire().unwrap();
    destroy(id).unwrap();
}

#[test]
fn retirement_refusal_keeps_the_live_instance() {
    unsafe {
        let _serial = provision();
        let id = registered();
        let before = get(id).unwrap().state();
        let slots = crate::engine::objects::tests::host::slots();
        get(id).unwrap().engine.planned_slot = Some((crate::Phase::Decode, 0, slots.reserve().unwrap()));
        let mut peer = crate::net::stack::tests::Peer::new(1);
        peer.connect();
        let mut requests = [crate::server::stage::Connection {
            used: true, phase: crate::server::stage::Phase::Body,
            route: crate::server::http::Route::Policy { instance: id, policy: Policy::RoundRobin },
            ..crate::server::stage::Connection::EMPTY
        }];
        crate::server::serve::reply(&mut requests, &mut [0; 512]).unwrap();
        assert_eq!(get(id).unwrap().policy, Policy::RoundRobin);
        assert!(get(id).unwrap().engine.planned_slot.is_none());
        assert!(slots.reserve().is_some(), "the policy route releases its prepared slot immediately");
        // The same retirement refusal that can retain an AP's runtime must
        // retain the same live Instance until its activation actually finishes.
        assert_eq!(crate::engine::stop_for(id), Err(Error::State));
        assert_eq!(get(id).unwrap().state(), before);

        get(id).unwrap().complete_activation();
        crate::engine::stop_for(id).unwrap();
        assert_eq!(get(id).unwrap().state(), InstanceState::Retired);
        destroy(id).unwrap();
    }
}

#[test]
fn activation_uses_the_model_owner_pass_and_preserves_its_ready_instances() {
    unsafe {
        use std::{cell::RefCell, rc::Rc, vec::Vec};
        let activation = |id: u64, turns: Rc<RefCell<Vec<u64>>>| -> Box<dyn FnMut(u64) -> bool> {
            Box::new(move |now| {
                assert_eq!(get(id).unwrap().state(), InstanceState::Ready);
                let mut turns = turns.borrow_mut();
                turns.push(now);
                turns.len() == 1
            })
        };
        let _serial = provision();
        let id = registered();
        // Host execution uses an explicit completed activation proof, as do the
        // original Instance tests; registration itself must never imply Ready.
        get(id).unwrap().complete_activation();
        let turns = Rc::new(RefCell::new(Vec::new()));
        let mut turn = activation(id, turns.clone());
        let budgets = Rc::new(RefCell::new(Vec::new()));
        let published = budgets.clone();
        use crate::gpu::{channel::Engine, runlist::{Preemption, Runlists}};
        let actual = Runlists::of([Engine::Compute, Engine::Copy].into_iter())
            .with_preemption(|_| Some(Preemption::Fence));
        let mut live = crate::engine::Live::new(Some(Box::new(move |now, runlists, schedule, _, budgets_only, handoff| {
            use crate::engine::boot::Handoff;
            if handoff.blocks() { *handoff = Handoff::Running; return false; }
            if budgets_only { published.borrow_mut().push(now); return false; }
            assert_eq!(schedule.priority, now == 10 && !cfg!(feature = "no-runlist-priority"));
            assert_eq!(schedule.preemption, now == 10 && !cfg!(feature = "no-compute-preemption"));
            *runlists = actual;
            turn(now)
        })));
        let first = crate::engine::pass_once(&mut live, 10).unwrap();
        assert!(first.activation && first.active());
        assert_eq!(live.runlists.get(0).unwrap().preemption, Preemption::Fence);
        assert_eq!(live.runlists.get(1).unwrap().engine, crate::gpu::runlist::Engine::Copy(0));
        assert!(live.runlists.get(2).is_none(), "activation supplies the channel count before dispatch");
        assert_eq!((first.events, first.posted), (0, 0));
        assert!(live.published(&first).is_empty());
        live.schedule_table = crate::engine::policy::schedule::Table { priority: false, preemption: false };
        let next = crate::engine::pass_once(&mut live, 20).unwrap();
        assert!(!next.activation && !next.active());
        assert!(budgets.borrow().is_empty());
        assert!(!live.activation_turn(30, true));
        assert_eq!(&*budgets.borrow(), &[30]);
        live.handoff = crate::engine::boot::Handoff::Requested;
        assert_eq!(crate::engine::pass_once(&mut live, 40).unwrap().posted, 0);
        assert_eq!(live.handoff, crate::engine::boot::Handoff::Running);
        assert_eq!(&*turns.borrow(), &[10, 20]);
        assert_eq!(get(id).unwrap().state(), InstanceState::Ready);
        retire_fixture(id);
    }
}

#[test]
fn copies_and_load_of_an_unheld_image_register_before_the_actual_activation_fence() {
    unsafe {
        use crate::engine::{owner::loading::{Queue, Select, State}, policy::schedule::Class};
        let _serial = provision();
        assert!(entries().next().is_none());
        let header = header(17);
        let mut queue = Queue::new();
        queue.publish(7, 17, b"runtime-image").unwrap();
        queue.publish(3, 18, b"other-image").unwrap();
        let before = crate::platform::objects::with_memory(|memory| memory.stats(crate::memory::Tier::Ram).free_bytes);
        assert_eq!(queue.load(Select::Key(99)), Err(Error::Invalid));
        assert_eq!(queue.copy_configured(Some(99), Class::default(), None), Err(Error::Invalid));
        assert_eq!(crate::platform::objects::with_memory(|memory| memory.stats(crate::memory::Tier::Ram).free_bytes), before);
        for copy in [false, true] {
            // No registry Instance holds this published Image at entry.
            assert!(entries().next().is_none());
            let op = if copy {
                queue.copy_configured(None, Class::Batch, Some(u64::MAX)).unwrap()
            } else {
                queue.load(Select::Name(b"runtime-image")).unwrap()
            };
            assert_eq!(op.source, 7, "default source is catalogue order, not device or newest registry id");
            assert_eq!(op.state, State::Queued);
            assert_eq!(op.instance, 0);
            if !copy {
                assert_eq!(queue.load(Select::Key(17)).unwrap().operation, op.operation);
            }
            queue.begin(op.operation).unwrap();
            let id = queue.register(op.operation, &header, b"runtime-image", 1 << 18, Policy::Deadline).unwrap();
            assert_eq!(get(id).unwrap().image().key(), 17);
            assert_eq!(is_copy(id), copy);
            assert_eq!(workload_class(id), Ok(op.class));
            assert_eq!(op.vram_share, copy.then_some(u64::MAX));
            assert_eq!(vram_share(id), Ok(if copy { u64::MAX } else { 0 }));
            // A share set at creation is the operator's.
            assert_eq!(explicit_vram_share(id), Ok(copy.then_some(u64::MAX)));
            assert_eq!(op.class, if copy { Class::Batch } else { Class::Latency });
            assert_eq!(get(id).unwrap().state(), InstanceState::Activating);
            assert_eq!(queue.get(op.operation).unwrap().state, State::Loading);
            get(id).unwrap().complete_activation();
            queue.complete(op.operation).unwrap();
            let done = queue.get(op.operation).unwrap();
            assert_eq!(done.state, State::Ready);
            assert_eq!(done.instance, id);
            if copy {
                let name = std::format!("native-copy-{id}");
                assert_eq!(id_by_name(name.as_bytes()), Ok(id));
            }
            get(id).unwrap().quiesce().unwrap();
            get(id).unwrap().retire().unwrap();
            destroy(id).unwrap();
        }
        assert!(entries().next().is_none());
    }
}
#[test]
fn workspace_charge_survives_a_refused_free() {
    unsafe {
        let _serial = provision();
        // Never construct/use an uninitialized Instance/Gpu; only the registry's
        // two explicitly initialized allocation fields participate in these ports.
        let mut entry = Box::new(MaybeUninit::<Entry>::zeroed());
        let p = entry.as_mut_ptr();
        (*p).workspace_bytes = 0;
        let image = image();
        let expected = InstanceWorkspaceLayout::for_image(&image).unwrap();
        assert_eq!(expected.slots, 257);
        let free = || crate::platform::objects::with_memory(|memory| memory.stats(crate::memory::Tier::Ram).free_bytes);
        let before = free();
        let storage = workspace(p, &image).unwrap();
        assert_eq!((*p).workspace_bytes, expected.bytes as u64);
        // The pool charged exactly the layout and nothing else: the entry is the
        // only object this call created, and the charge is its own bytes.
        assert_eq!(free() + expected.bytes as u64, before);
        drop(storage);
        // Release the Entry's own RAM so the free is the only owner left, then
        // free the same workspace twice: the second one is a no-op, not a second
        // release of a live object.
        free_workspace(p).unwrap();
        assert_eq!((*p).workspace_bytes, 0);
        free_workspace(p).unwrap();
        // The original pool refuses an object larger than what is left
        // and charges nothing.
        let left = free();
        assert!(crate::platform::objects::with_memory(|memory| memory.allocate(crate::memory::Kind::Program, crate::memory::Tier::Ram, left + 4096, 8)).is_err());
        assert_eq!((*p).workspace_bytes, 0);
        // Actual prepare/destroy: a live Instance's Entry is released whole.
        let id = prepare(self::image(), Policy::Deadline, false).unwrap();
        let _p = find(id).unwrap();
        retire_fixture(id);
        assert!(entries().next().is_none());
    }
}

#[test]
fn a_typed_instance_is_created_with_no_context_at_all() {
    // The engine has no C context. Everything the registry needs - format,
    // envelope, name - must come from the Image itself.
    unsafe {
        let _serial = provision();
        let img = image().named(b"typed-image").unwrap();
        let id = prepare(img, Policy::Deadline, false).expect("a typed Instance must be creatable");
        get(id).expect("it is ready, not quarantined");
        assert_eq!(instance_name(id).unwrap(), "typed-image");
        // The registry is process-wide, so leave it as this test found it:
        // with no live Requests a typed Instance drains at once, then retires.
        // Registered, not ready: no activation Step has fenced yet.
        assert_eq!(get(id).unwrap().state(), InstanceState::Activating);
        assert_eq!(super::super::manage(id, super::super::Management::FlushPrefix).err(), Some(Error::State));
        // A management refusal did not activate or otherwise change this owner.
        assert_eq!(get(id).unwrap().state(), InstanceState::Activating);
        get(id).unwrap().quiesce().unwrap();
        get(id).unwrap().retire().unwrap();
        destroy(id).expect("a retired typed Instance is destroyable");
    }
}

#[test]
fn the_control_port_attaches_a_loaded_object_to_the_instance_it_names() {
    let header = header(19);
    unsafe {
        let _serial = provision();
        let id = crate::engine::owner::create_from_image(&header, b"typed-with-policy", 1 << 18, Policy::Lru, false).unwrap();
        let instance = get(id).unwrap();
        assert_eq!(instance.image().bounds().max_batch, 2);
        assert_eq!((instance.policy, instance.state()), (Policy::Lru, InstanceState::Activating));
        let sample = crate::engine::policy::loaded::tests::sample();
        let attached = crate::engine::attach_policy(id, sample).unwrap();
        assert_eq!(attached.1, crate::engine::policy::abi::VERSION);
        assert!(attached.0 >= sample.len() as u64);
        assert_eq!((attached.2.lru, attached.2.pcie_num, attached.3), (1, 3, true));
        assert_eq!(get(id).unwrap().policy_table(), attached.2);
        assert_eq!(crate::engine::attach_policy(id + 100, sample).err(), Some(Error::Invalid));
        assert_eq!(crate::engine::attach_policy(id, b"not an object").err(), Some(Error::Invalid));
        // Corrupt the sample's registered name without changing the rest of the ELF.
        let mut invalid = sample.to_vec();
        let name = b"eviction\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
        let at = invalid.windows(name.len()).position(|w| w == name).unwrap();
        invalid[at] = b'"';
        assert_eq!(crate::engine::attach_policy(id, &invalid).err(), Some(Error::Invalid));
        assert_eq!(get(id).unwrap().policy_table(), attached.2);
        retire_fixture(id);
        assert!(entries().next().is_none(), "the typed Instance left nothing behind");
    }
}

fn check_tuning_schema(globals: &serde_json::Value, params: &serde_json::Value) {
    use serde_json::json;
    let global = globals.as_object().unwrap();
    assert_eq!(global.len(), 20);
    assert_eq!(global["owner.aging_steps"]["value"], 1);
    assert_eq!(global["owner.pacing_divisor"]["value"], 8);
    for (name, field) in global { assert_eq!(params[name], *field, "{name}"); }
    assert_eq!(params.as_object().unwrap().len(), global.len() + 16 + 22);
    for (key, first, second) in [
        ("net.congestion", "reno", "cubic"), ("kv.placement", "counters", "disabled"), ("gpu.copy", "independent", "compute"),
        ("admission.policy", "deadline", "slot"), ("wake.policy", "defer", "eager"),
        ("reclaim.policy", "prefixes_first", "pool_first"), ("budget.vram", "measured", "equal"),
        ("budget.ram", "measured", "equal"), ("schedule.priority", "enabled", "low"),
    ] {
        assert_eq!(params[key]["choices"], json!({"1":first,"2":second}), "{key}");
        assert!(global.contains_key(key), "{key}");
        assert_eq!((&params[key]["min"], &params[key]["max"]), (&json!(1), &json!(2)), "{key}");
    }
    // No catch-all. Classify each new control as a setting, action or observation.
    use crate::server::http::{route, Route::*, Verb::*};
    use crate::engine::{Policy as P, policy::schedule::Class as C};
    let alias = |r| match r {
        Policy { instance: _, policy } => Some(("policy", match policy { P::RoundRobin => 1, P::Deadline => 2, P::Lru => 3 })),
        Class { instance: _, class: Some(c) } | Copy { source: _, class: Some(c), vram_share: _ } =>
            Some(("class", match c { C::Latency => 1, C::Batch => 2 })),
        VramShare { instance: _, bytes: Some(n) } => Some(("vram_share", n)),
        // Request, construction, lifecycle, code upload and cache commands are one-shot actions.
        Generate(_) | OpenAi(_) | Copy { source: _, class: None, vram_share: _ } | GpuHandoff(_)
        | Lifecycle(Park | Activate | PrefixFlush | PrefixSpill | Load | Unload, _) | FlushCache
        | Train(_) | CancelTraining(_) | PolicyObject { instance: _, expected: _ } | OwnerObject(_) | OwnerRollback(_) | OwnerCancel(_)
        | PolicyRollback { instance: _, expected: _ } | PolicyCancel { instance: _, next: _ } => None,
        Tuning { instance: _, write: _ } => None, // Catalogued directly below.
        // Read-only routes and protocol replies carry no persistent setting.
        Models | Model | Preflight | Health | Ready | Metrics | NativeImages | ControlStats | LoadOperation(_)
        | Stats | Training(_) | PolicyStatus(_) | OwnerObjectStatus | ServerInfo | Unknown | MethodNotAllowed(_)
        | Class { instance: _, class: None } | VramShare { instance: _, bytes: None } | Lifecycle(State, _) => None,
    };
    for key in ["class", "policy"] {
        let choices = params[key]["choices"].as_object().unwrap();
        assert_eq!(choices.len(), params[key]["max"].as_u64().unwrap() as usize);
        for (id, label) in choices {
            let line = std::format!("POST /modelos/control/{key}/7/{} HTTP/1.1", label.as_str().unwrap());
            assert_eq!(alias(route(line.as_bytes())), Some((key, id.parse().unwrap())));
        }
    }
    assert_eq!(alias(route(b"POST /modelos/control/vram-share/7/99 HTTP/1.1")), Some(("vram_share", 99)));
    assert_eq!(params["policy"]["choices"], json!({"1":"round-robin","2":"deadline","3":"lru"}));
    for (name, default, min, max) in [
        ("draft_cost_pct", 10, 1, 100), ("draft_token_pct", 5, 1, 100), ("draft_decay_pct", 97, 0, 100),
        ("draft_margin_pct", 3, 0, 100), ("draft_confidence_pct", 85, 0, 100), ("draft_probes", 3, 0, 65535),
        ("draft_stale", 300, 1, 65535), ("draft_prior", 4, 1, 65535), ("draft_width", 8, 1, 8),
        ("pcie_first_windows", 48, 1, 65535), ("pcie_next_windows", 96, 1, 65535), ("pcie_min_jobs", 300, 1, 65535),
        ("pcie_idle_windows", 2000, 1, 65535), ("pcie_updates", 3, 1, 65535),
    ] {
        let f = &params[std::format!("policy.{name}")];
        assert_eq!((&f["value"], &f["min"], &f["max"]), (&json!(default), &json!(min), &json!(max)), "{name}");
    }
    for (key, min, max) in [
        ("net.nagle", 0, 1), ("net.ack_delay_ms", 0, 500),
        ("disk.read_lanes", 1, 4), ("net.ingress", 1, 32), ("net.egress", 1, 32),
        ("prefill_tokens", 1, 16), ("prefill_batch", 1, 257), ("decode_batch", 1, 257),
        ("policy", 1, 3), ("class", 1, 2), ("vram_share", 0, u64::MAX),
        ("ram_share", 0, u64::MAX), ("ram_auto", 0, 1),
        ("budget.pool_reserve_bytes", 0, u64::MAX),
        ("reclaim.record_reserve", 0, crate::platform::objects::OBJECTS as u64),
        ("gpu.fault_batch", 1, 64), ("kv.half_life_ms", 1, u64::MAX / 1_000_000),
        ("policy.adapt_every", 1, 65535), ("policy.adapt_decay_pct", 0, 100),
        ("policy.adapt_candidate", 1, 65535), ("policy.adapt_gain_pct", 1, 65535),
        ("policy.swap_budget", 1, 96), ("policy.swap_expiry", 1, 65535),
        ("policy.pool_factor_pct", 1, 65535), ("policy.draft_min_match", 3, 64),
        ("owner.pacing_divisor", 1, 64), ("owner.aging_steps", 1, 64),
        ("vram_auto", 0, 1), ("prefix_bytes", 0, u64::MAX),
        ("deadline_ms", 1, u64::MAX / 1_000_000), ("interval_ms", 1, u64::MAX / 1_000_000),
        ("ram_keep", 0, 256), ("pcie_num", -1, 256), ("prefill", 0, 1), ("tail_skip", 0, 8),
    ] {
        assert_eq!((&params[key]["min"], &params[key]["max"]), (&json!(min), &json!(max)), "{key}");
        assert!(params[key]["applies"].is_string(), "{key}");
    }
}

fn check_tuning_target(meta: &Metadata, instance: &Instance<'_>, current: &serde_json::Value) {
    // Every new serving limit, share or placement input must be classified here.
    let Metadata { class, vram_share, vram_share_set, ram_share, ram_share_set } = *meta;
    assert_eq!((class, vram_share, vram_share_set, ram_share, ram_share_set), (crate::policy::schedule::Class::Batch, 99, true, 123, true));
    let crate::tuning::Limits { step, deadline_ms, interval_ms, prefix_bytes } = instance.limits;
    let crate::StepBudget { prefill_tokens, prefill_batch, decode_batch } = step;
    let crate::policy::abi::Placement { lru, pcie_num, pcie_auto, prefill, tail_skip, ram_keep } = instance.configured_placement;
    for (name, value) in [("prefill_tokens", prefill_tokens as u64), ("prefill_batch", prefill_batch as u64),
        ("decode_batch", decode_batch as u64), ("deadline_ms", deadline_ms), ("interval_ms", interval_ms),
        ("prefix_bytes", prefix_bytes), ("prefill", prefill as u64), ("tail_skip", tail_skip as u64),
        ("ram_keep", ram_keep as u64)] { assert_eq!(current[name]["value"], value, "{name}"); }
    assert_eq!(current["pcie_num"]["value"], pcie_num);
    assert_eq!((lru, pcie_auto), (0, -1)); // Derived policy mode and learned share.
}

#[test]
fn workload_class_belongs_to_the_logical_instance_and_survives_owner_passes() {
    use crate::engine::policy::schedule::Class;
    use crate::server::{serve, stage::{Connection, Phase}};
    use serde_json::{json, Value};
    use self::std::format;
    unsafe {
        let _serial = provision();
        let id = registered();
        assert_eq!(workload_class(id), Ok(Class::Latency));
        set_workload_class(id, Class::Batch).unwrap();
        assert_eq!(workload_class(id), Ok(Class::Batch));
        assert_eq!(get(id).unwrap().engine.channel(), -1, "class cannot bind a channel");
        let mut live = crate::engine::Live::new(None);
        crate::engine::pass_once(&mut live, 10).unwrap();
        assert_eq!(workload_class(id), Ok(Class::Batch), "live metadata overwrote intent");

        let mut p = crate::net::stack::tests::Peer::new(4);
        let (client, index) = p.connect();
        let mut c = [Connection { used: true, ..Connection::EMPTY }];
        let mut out = std::vec![0; crate::server::stage::OUTPUT_BYTES];
        let mut request = |verb, path: &str, body: &str, blocked: Option<&dyn Fn()>| -> Value {
            let wire = format!("{verb} /modelos/control/{path} HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}", body.len());
            p.send(client, wire.as_bytes());
            for _ in 0..4 {
                serve::read(&mut c, p.now).unwrap();
                if serve::body_range(&c[0]).is_some() { break; }
            }
            assert!(serve::body_range(&c[0]).is_some(), "{path}");
            if let Some(update) = blocked {
                // Freeze the reply, change the intent and only then let the write finish.
                let filler = p.fill(index, 0);
                assert_eq!(serve::reply_with_engine(&mut c, &mut out, &mut live), Ok(0));
                assert_eq!(p.received(client).len(), filler);
                serve::drain(p.now, &mut c, &[], &mut out, |_, _| Ok(()),
                    |_, _, _, _, _| Ok(None), |_| {}).unwrap();
                assert!(p.received(client).is_empty(), "the stream stage took the control reply");
                update();
            }
            for _ in 0..200 {
                serve::reply_with_engine(&mut c, &mut out, &mut live).unwrap();
                if c[0].phase == Phase::Head { break; }
                p.pump();
            }
            let response = std::string::String::from_utf8(p.received(client)).unwrap();
            serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap()
        };
        set_vram_share(id, 9 << 30).unwrap();
        let reply = request("POST", &format!("class/{id}/batch"), "", Some(&|| {
            set_vram_share(id, 8 << 30).unwrap();
            set_workload_class(id, Class::Latency).unwrap();
        }));
        assert_eq!(reply["class"], "batch");
        assert_eq!(reply["channel"], -1);
        assert_eq!(reply["applies"], "new-channel");
        assert_eq!(reply["vram_share"], 9u64 << 30);
        assert_eq!(vram_share(id), Ok(8 << 30));
        assert_eq!(workload_class(id), Ok(Class::Latency), "blocked reply reapplied old intent");
        let reply = request("GET", &format!("class/{id}"), "", None);
        assert_eq!(reply["class"], "latency");
        assert_eq!(workload_class(id), Ok(Class::Latency));
        assert_eq!(reply["vram_share"], 8u64 << 30);
        let share = format!("vram-share/{id}");
        let reply = request("POST", &format!("{share}/2147483648"), "", Some(&|| {
            assert_eq!(vram_share(id), Ok(2 << 30));
            set_vram_share(id, 1 << 30).unwrap();
        }));
        assert_eq!(reply["vram_share"], 2u64 << 30);
        assert_eq!(reply["class"], "latency");
        assert_eq!(reply["applies"], "placement");
        assert_eq!(vram_share(id), Ok(1 << 30));
        for (verb, suffix, expected) in [("GET", "", 1 << 30), ("POST", "/0", 0)] {
            let reply = request(verb, &format!("{share}{suffix}"), "", None);
            assert_eq!(reply["vram_share"], expected);
            assert_eq!(vram_share(id), Ok(expected));
            assert_eq!(workload_class(id), Ok(Class::Latency));
        }

        let globals = request("GET", "tuning", "", None);
        let global = globals["parameters"].as_object().unwrap();
        let mut tune = |verb, body: &str| request(verb, &format!("tuning/{id}"), body, None);
        let initial = tune("GET", "");
        let params = &initial["parameters"];
        check_tuning_schema(&globals["parameters"], params);
        let restore = global.iter().map(|(k, v)| format!("{k}={}", v["value"]))
            .collect::<std::vec::Vec<_>>().join("&");
        assert_eq!(tune("POST", "policy=1&pcie_num=256")["accepted"], true);
        assert_eq!(get(id).unwrap().policy_table().pcie_num, 256);
        assert_eq!(get(id).unwrap().policy, Policy::RoundRobin);
        let patch = concat!("disk.read_lanes=2&net.ingress=8&policy=2&class=2&vram_share=99&pcie_num=-1&prefill_tokens=8",
            "&admission.policy=2&wake.policy=2&reclaim.policy=2&budget.vram=2&budget.ram=2&ram_share=123",
            "&schedule.priority=2&owner.pacing_divisor=4&owner.aging_steps=2&policy.swap_budget=1",
            "&kv.half_life_ms=100&gpu.fault_batch=8&budget.pool_reserve_bytes=4096&reclaim.record_reserve=3",
            "&kv.placement=2&gpu.copy=2&net.nagle=1&net.ack_delay_ms=50&net.congestion=2",
            "&policy.draft_probes=0&policy.draft_width=1&policy.pcie_updates=4");
        let copy = crate::gpu::copy::Pool::serving();
        let fixed = crate::gpu::copy::Pool::new(crate::gpu::copy::Table { independent: true });
        let applied = tune("POST", patch);
        assert!(!copy.independent() && fixed.independent());
        assert_eq!(get(id).unwrap().policy_table().pcie_num, -1);
        let readback = tune("GET", "");
        assert_eq!(applied["accepted"], true);
        assert_eq!(applied["parameters"], readback["parameters"]);
        for (key, value) in patch.split('&').map(|s| s.split_once('=').unwrap()) {
            assert_eq!(readback["parameters"][key]["value"], value.parse::<i64>().unwrap(), "{key}");
        }
        let (meta, instance) = crate::tuning::target(id).unwrap();
        check_tuning_target(meta, instance, &readback["parameters"]);
        use crate::engine::policy::{admission::{table, Row, Pending, Decision},
            budget::{reclaim_order, Reclaim, Claim, divide_tier}};
        let row = |key, deadline, parked| Row { pending: Pending {
            key, instance: key as u64, deadline: Some(deadline), parked, wake_ns: 0 }, decision: Decision::Admit, late: false };
        let mut rows = [row(3, 200, true), row(2, 100, false), row(1, 300, false)];
        table(50, &mut rows);
        assert_eq!(rows.map(|r| r.pending.key), [1, 2, 3]);
        assert_eq!(rows[2].decision, Decision::Wake);
        assert_eq!(reclaim_order(crate::memory::Tier::Ram), &[Reclaim::PoolSurplus, Reclaim::SavedPrefixes, Reclaim::IdleNeighbour]);
        assert_eq!(crate::memory::access::decay(8, 200_000_000), 2);
        let divide = |tier| {
            let claim = |value| Claim { floor: 1, fixed: None, value: Some(value) };
            let mut shares = [0; 3];
            divide_tier(tier, 14, &[claim(1), claim(3), Claim { fixed: Some(4), ..claim(1) }], &mut shares);
            shares
        };
        for tier in [crate::memory::Tier::Ram, crate::memory::Tier::Vram] { assert_eq!(divide(tier), [5, 5, 4]); }
        assert_eq!(get(id).unwrap().policy, Policy::Deadline);
        assert_eq!(workload_class(id), Ok(Class::Batch));
        assert_eq!(explicit_vram_share(id), Ok(Some(99)));
        for bad in ["prefill_tokens=17", "policy=x", "class=1&class=2", "net.ingress=33", "unknown=1", "disk.read_lanes=0",
            "vram_auto=1", "ram_auto=1", "owner.aging_steps=65", "owner.pacing_divisor=0", "admission.policy=0",
            "policy.draft_decay_pct=101", "policy.draft_width=9", "policy.pcie_updates=0", "net.nagle=2", "net.ack_delay_ms=501", "net.congestion=0", "kv.placement=3", "gpu.copy=3",
            "gpu.fault_batch=65", "policy.swap_budget=97", "budget.vram=3", "ram_share=0", "schedule.priority=3"] {
            let invalid = format!("net.ingress=1&owner.aging_steps=1&policy.swap_expiry=9&vram_share=5&ram_share=7&{bad}");
            assert_eq!(tune("POST", &invalid)["accepted"], false, "{bad}");
            assert_eq!(tune("GET", "")["parameters"], readback["parameters"], "{bad}");
        }
        assert_eq!(tune("POST", "owner.aging_steps=65")["accepted"], false);
        assert_eq!(tune("POST", "budget.ram=1")["accepted"], true);
        assert_eq!(divide(crate::memory::Tier::Ram), [3, 7, 4]);
        assert_eq!(divide(crate::memory::Tier::Vram), [5, 5, 4]);
        assert_eq!(tune("POST", &format!("{restore}&ram_auto=1&vram_auto=1&policy=3"))["placement"]["lru"], 1);
        assert_eq!(tune("GET", "")["parameters"]["ram_auto"]["value"], 1);
        for tier in [crate::memory::Tier::Ram, crate::memory::Tier::Vram] { assert_eq!(divide(tier), [3, 7, 4]); }
        assert_eq!(crate::memory::access::decay(8, 200_000_000), 8);
        assert_eq!(copy.independent(), !cfg!(feature = "no-copy-engines"));
        table(50, &mut rows);
        assert_eq!(rows.map(|r| r.pending.key), [2, 3, 1]);
        assert_eq!(rows[1].decision, Decision::Defer);
        assert_eq!(explicit_vram_share(id), Ok(None));

        // Omit only the registration export. The same executable hooks must still load.
        let private = |elf: &[u8], symbol: &[u8]| {
            let mut bytes = elf.to_vec();
            while let Some(at) = bytes.windows(symbol.len()).position(|w| w == symbol) { bytes[at] = b'_'; }
            bytes
        };
        use crate::engine::policy::loaded::{self, OwnerPolicy};
        crate::engine::attach_policy(id, &private(loaded::tests::sample(), b"mos_policy_tuning_v1")).unwrap();
        assert!(!tune("GET", "")["parameters"].as_object().unwrap().keys().any(|k| k.starts_with("policy.")));
        assert!(params.get("policy.pcie").is_none());
        assert_eq!(tune("POST", "policy.pcie=8")["accepted"], false);
        crate::engine::attach_policy(id, crate::engine::policy::loaded::tests::sample()).unwrap();
        let settings = tune("GET", "");
        let knobs = &settings["parameters"];
        assert!(knobs.get("policy.swap_budget").is_none());
        assert_eq!(knobs["policy.eviction"]["choices"], json!({"1":"lru","2":"random"}));
        assert_eq!(knobs["policy.pcie"], json!({"value":3,"min":0,"max":256,"scope":"policy","applies":"next-hook"}));
        for bad in ["policy.eviction=0", "policy.pcie=1", "policy.pcieX=1", "class=3"] {
            let patch = format!("net.ingress=5&class=1&policy.pcie=99&{bad}");
            assert_eq!(tune("POST", &patch)["accepted"], false);
            assert_eq!(tune("GET", "")["parameters"], *knobs);
        }
        assert_eq!(tune("POST", "policy.pcie=257")["accepted"], false);
        assert_eq!(tune("POST", "policy.pcie=64&class=1")["parameters"]["class"]["value"], 1);
        let updated = tune("POST", "policy.eviction=2");
        assert_eq!(updated["parameters"]["policy.pcie"]["value"], 64);
        for restart in [false, true] {
            let instance = get(id).unwrap();
            if restart { instance.restart_placement(); }
            instance.policy_round();
            let table = instance.policy_table();
            assert_eq!((table.pcie_num, table.lru), (64, 0));
            assert_eq!(tune("GET", "")["parameters"], updated["parameters"]);
        }
        let patch = "owner.aging_steps=2&owner.pacing_divisor=4&schedule.priority=2&net.nagle=1&net.ack_delay_ms=50&net.congestion=2";
        assert_eq!(tune("POST", patch)["accepted"], true);
        let (_, next) = p.connect();
        use smoltcp::socket::tcp::CongestionControl::{Reno, Cubic};
        assert_eq!(p.tcp_options(index), (false, None, Reno), "the control connection keeps its original settings");
        assert_eq!(p.tcp_options(next), (true, Some(50), Cubic), "the next SYN uses the published settings");
        let crate::policy::schedule::Table { priority, preemption } = live.schedule_table;
        assert!(!priority);
        assert_eq!(preemption, crate::policy::schedule::Table::configured().preemption); // GSP boot mode.
        let mut row = crate::policy::abi::Contender { id, class: 1, ready: 1, compute: 1, step_ns: 100, observed: 1,
            due_first: 1, ..Default::default() };
        assert_eq!(live.owner.schedule(core::iter::once(row), 200).unwrap().1, None);
        assert_eq!(live.owner.schedule(core::iter::once(row), 201).unwrap().1, Some(0));
        row.step_ns = 500;
        row.observed = 2;
        assert_eq!(live.owner.schedule(core::iter::once(row), 202).unwrap().0[0].kept[0], 200);
        live.owner.stage(0, OwnerPolicy::new(&private(loaded::DEFAULT, b"mos_schedule_tuning_v1")).unwrap());
        assert!(live.owner.schedule(core::iter::once(row), 203).is_some());
        let mut json = crate::server::http::Buffer { bytes: &mut out, used: 0 };
        crate::tuning::control(&mut json, None, Some(b"net.nagle=0&net.ack_delay_ms=0&net.congestion=1"), Some(&mut live)).unwrap();
        let after: Value = serde_json::from_slice(&json.bytes[..json.used]).unwrap();
        assert!(!after["parameters"].as_object().unwrap().keys().any(|k| k.starts_with("owner.")));
        let (_, restored) = p.connect();
        assert_eq!(p.tcp_options(restored), (false, None, Reno));
        retire_fixture(id);
        assert_eq!(workload_class(id), Err(Error::Invalid));
        assert_eq!(set_workload_class(id, Class::Latency), Err(Error::Invalid));
    }
}

#[test]
fn vram_share_belongs_to_the_logical_instance() {
    unsafe {
        let _serial = provision();
        let id = registered();
        assert_eq!(vram_share(id), Ok(0), "no share until a policy writes one");
        crate::engine::owner::registry::set_vram_share(id, 3 << 30).unwrap();
        assert_eq!(crate::engine::owner::registry::vram_share(id), Ok(3 << 30));
        let mut live = crate::engine::Live::new(None);
        crate::engine::pass_once(&mut live, 10).unwrap();
        assert_eq!(vram_share(id), Ok(3 << 30), "an owner pass keeps the table");
        retire_fixture(id);
        assert_eq!(vram_share(id), Err(Error::Invalid));
        assert_eq!(set_vram_share(id, 1), Err(Error::Invalid));
    }
}

#[test]
fn the_policy_writes_a_share_only_where_the_operator_set_none() {
    unsafe {
        let _serial = provision();
        let id = registered();
        assert_eq!(explicit_vram_share(id), Ok(None));
        let write = |bytes| entries().find(|(info, _, _)| info.id == id).unwrap().1.write_policy_vram_share(bytes);
        assert!(write(5 << 30));
        assert_eq!(vram_share(id), Ok(5 << 30));
        assert!(write(6 << 30));
        assert_eq!(vram_share(id), Ok(6 << 30));
        assert_eq!(explicit_vram_share(id), Ok(None), "a policy share is not the operator's");
        // The control route's share is the operator's: the policy leaves it.
        crate::engine::owner::registry::set_vram_share(id, 3 << 30).unwrap();
        assert_eq!(explicit_vram_share(id), Ok(Some(3 << 30)));
        assert!(!write(7 << 30));
        assert_eq!(vram_share(id), Ok(3 << 30));
        // An explicit 0, no cap, is his too.
        set_vram_share(id, 0).unwrap();
        assert!(!write(7 << 30));
        assert_eq!(vram_share(id), Ok(0));
        retire_fixture(id);
        assert_eq!(explicit_vram_share(id), Err(Error::Invalid));
    }
}

/// Host fixtures may leave an unexecuted placement ticket; it is not a GPU
/// binding or accepted work. Retire their real Entry/workspace before releasing
/// SERIAL, so a later test sees its original registry, including on unwind.
pub(crate) unsafe fn discard_unbound_fixture(id: u64) -> Result<()> {
    let p = find(id)?;
    if (*p).ready {
        let instance = (*p).instance.assume_init_ref();
        if instance.engine.native.is_some()
            || instance.step_in_flight()
            || instance.accounting().live != 0
        {
            return Err(Error::State);
        }
        core::ptr::drop_in_place((*p).instance.as_mut_ptr());
        (*p).ready = false;
    }
    destroy(id)
}

#[test]
fn management_reports_the_current_state_and_refuses_what_the_state_does_not_allow() {
    use super::super::{manage, Management};
    unsafe {
        let _serial = provision();
        let id = registered();
        // Activating: the state is reported, and neither park nor activate applies.
        let info = manage(id, Management::State).unwrap();
        assert_eq!((info.id, info.image, info.live, info.copy), (id, 1, 0, false));
        assert_eq!(info.state, InstanceState::Activating as u64);
        assert_eq!(manage(id, Management::Park).err(), Some(Error::State));
        assert_eq!(manage(id, Management::Activate).err(), Some(Error::State));
        // Ready: activating an already-ready Instance changes nothing.
        get(id).unwrap().complete_activation();
        let info = manage(id, Management::Activate).unwrap();
        assert_eq!(info.state, InstanceState::Ready as u64);
        assert_eq!(get(id).unwrap().state(), InstanceState::Ready);
        // An id that was never registered is refused.
        assert!(manage(id + 1_000_000, Management::State).is_err());
        crate::engine::stop_for(id).unwrap();
        destroy(id).unwrap();
    }
}

#[test]
fn associated_sources_are_kept_in_order_without_an_eight_source_limit() {
    use super::super::{loading::{Queue, QUEUE}, sources, Source};
    unsafe {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let queue = &mut *core::ptr::addr_of_mut!(QUEUE);
        let previous = core::mem::replace(queue, Queue::new());
        for slot in 0..12 {
            queue.publish(slot + 1, slot + 100, b"image").unwrap();
        }
        assert_eq!(sources().count(), 0);
        for (slot, image) in queue.images.iter_mut().enumerate() {
            image.geometry = Some(Source { slot: slot as u64, device: slot as u64, bytes: 100 * slot as u64 });
        }
        assert_eq!(sources().count(), 12);
        for (at, row) in sources().enumerate() {
            assert_eq!((row.slot, row.device, row.bytes), (at as u64, at as u64, 100 * at as u64));
        }
        *queue = previous;
    }
}

#[test]
fn create_from_image_refuses_a_bad_declaration_or_name_and_registers_nothing() {
    let header = header(21);
    let create = |header: &crate::image::Envelope, name: &[u8]| unsafe {
        crate::engine::owner::create_from_image(header, name, 1 << 18, Policy::Deadline, false)
    };
    unsafe {
        let _serial = provision();
        let keyless = crate::image::Envelope { key: 0, ..header };
        assert_eq!(create(&keyless, b"keyless").err(), Some(Error::Invalid));
        let empty = crate::image::Envelope { bytes: 0, ..header };
        assert_eq!(create(&empty, b"empty").err(), Some(Error::Invalid));
        assert_eq!(create(&header, b"").err(), Some(Error::Invalid));
        assert_eq!(create(&header, &[b'n'; 256]).err(), Some(Error::Invalid));
        assert!(entries().next().is_none(), "a refused creation registers nothing");
    }
}

#[test]
fn flushing_every_prefix_skips_instances_that_are_not_ready() {
    use crate::engine::flush_all_prefixes;
    unsafe {
        let _serial = provision();
        // An empty registry has nothing to flush and nothing to refuse.
        assert_eq!(flush_all_prefixes(), Ok(()));
        let id = registered();
        // Activating is skipped, not an error; Ready is flushed.
        assert_eq!(flush_all_prefixes(), Ok(()));
        get(id).unwrap().complete_activation();
        assert_eq!(flush_all_prefixes(), Ok(()));
        assert_eq!(get(id).unwrap().state(), InstanceState::Ready);
        crate::engine::stop_for(id).unwrap();
        destroy(id).unwrap();
    }
}

#[test]
fn a_failed_serving_pass_returns_allocations_to_the_system_owner() {
    unsafe {
        let _serial = provision();
        let mut held = crate::engine::objects::tests::instance(Policy::Deadline, 1);
        let knobs = held.knobs;
        knobs.fail_prepare.set(Some(Error::Engine));
        let engine = core::mem::replace(&mut held.engine, Gpu::new());
        let img = image();
        let id = prepare(img, Policy::Deadline, false).unwrap();
        let instance = get(id).unwrap();
        let mut engine = engine;
        engine.bind_batch_storage(instance.engine.batch, instance.engine.capacity);
        instance.engine = engine;
        get(id).unwrap().complete_activation();
        get(id).unwrap().admit(crate::engine::objects::Admission {
            session: 1, sharing_scope: 1, request: 1, output: 2,
            first_deadline: 10, token_interval: 5, sampling: Default::default(),
        }, &[3, 4]).unwrap();
        let mut live = crate::engine::Live::new(None);
        let failed = registered();
        let p = find(failed).unwrap();
        core::ptr::drop_in_place((*p).instance.as_mut_ptr());
        (*p).ready = false;
        assert!(matches!(crate::engine::pass_once(&mut live, 100), Err((Error::Engine, _))));
        let previous = unsafe { crate::platform::objects::with_memory(|memory| memory.act_for(0)) };
        // Clean up the same Instance before checking the observed attribution.
        knobs.fail_prepare.set(None);
        crate::engine::pass_once(&mut live, 101).unwrap();
        assert_eq!(info(p).state, 4);
        destroy(failed).unwrap();
        get(id).unwrap().retire().unwrap();
        destroy(id).unwrap();
        assert_eq!(previous, 0, "the next system allocation must not belong to the failed Instance");
    }
}
