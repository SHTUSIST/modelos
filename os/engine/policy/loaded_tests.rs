//! The loader against an object built from `os/policy-sample`.
//!
//! The test builds that crate (`cargo build --offline --release` with
//! `RUSTFLAGS=-C link-arg=-nostartfiles`) and loads its `cdylib`, so the
//! object under test is this tree's source and not a checked-in binary.
//! Nothing in the image links it.
extern crate std;
use super::*;

/// Build the sample once into `OUT_DIR`, with the same prebuilt core
/// and local memory builtins as the default policy; no `.so` is checked in.
/// The loaded object is `no_std`, `panic = "abort"` and linked `-nostartfiles`.
pub(crate) fn sample() -> &'static [u8] {
    static BYTES: std::sync::OnceLock<std::vec::Vec<u8>> = std::sync::OnceLock::new();
    BYTES.get_or_init(|| {
        let manifest = concat!(env!("CARGO_MANIFEST_DIR"), "/policy-sample/Cargo.toml");
        let target = concat!(env!("OUT_DIR"), "/policy-sample");
        let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".into());
        let output = std::process::Command::new(cargo)
            .args(["build", "--offline", "--release", "--target=x86_64-unknown-linux-gnu", "--manifest-path"])
            .arg(manifest)
            .args(["--target-dir"])
            .arg(target)
            // The link flag is the build shape; a `RUSTFLAGS` inherited from
            // a kernel build (a different code model, no redzone) would make
            // this object a different one, so it is set here and not passed.
            .env_remove("CARGO_ENCODED_RUSTFLAGS")
            .env("RUSTC_BOOTSTRAP", "1")
            .env("RUSTFLAGS", concat!("-C link-arg=-nostartfiles -C link-arg=-Wl,--exclude-libs=ALL -C link-arg=-T", env!("CARGO_MANIFEST_DIR"), "/policy.ld"))
            .output()
            .expect("cargo builds the sample policy");
        assert!(
            output.status.success(),
            "the sample policy builds: {}",
            std::string::String::from_utf8_lossy(&output.stderr)
        );
        let bytes = std::fs::read(concat!(
            env!("OUT_DIR"),
            "/policy-sample/x86_64-unknown-linux-gnu/release/libmodelos_policy_sample.so"
        ))
        .expect("the sample's shared object is where cargo put it");
        assert!(!bytes.is_empty());
        bytes
    })
}

/// The table the sample writes with no input: LRU walk, share 3, no auto
/// share, no KV observation and no state row.
fn sample_table() -> crate::engine::policy::abi::Placement {
    abi::Placement { lru: 1, pcie_num: 3, ..abi::Placement::NONE }
}

#[test]
fn a_policy_built_in_the_test_loads_relocates_and_writes_its_table() {
    let mut policy = Policy::new(sample()).expect("a built object loads");
    assert_eq!(policy.version(), abi::VERSION);
    assert!(policy.bytes() >= sample().len(), "its segments cover it");
    let before = crate::engine::policy::abi::Placement::NONE;
    let next = policy
        .place(before, Default::default(), 0, None, &mut Inputs::default())
        .expect("the sample writes a different table");
    assert_eq!(next, sample_table());
    // A round that is handed its own output changes nothing, so a
    // mechanism is not rewritten every pass.
    assert_eq!(
        policy.place(next, Default::default(), 0, None, &mut Inputs::default()),
        None
    );
}

#[test]
fn the_swap_and_draft_scratch_preserve_the_borrowed_inputs() {
    let mut policy = Policy::new(sample()).expect("a built object loads");
    // Ignoring a hook preserves its borrowed inputs and pending entries.
    let mut swaps = swaps();
    let mut pending = [abi::Swap::default(); abi::SWAPS];
    let next = run_swaps(&mut policy, &mut swaps, &mut pending, Default::default(), 1024);
    assert_eq!(next, sample_table());
    assert_eq!(swaps.updates.len(), abi::SWAPS);
    assert_eq!(unsafe { *swaps.usage.add(1) }, 0.25, "the borrowed counts stay unchanged");
    let mut drafts = drafts();
    let before = drafts.outcome;
    run_drafts(&mut policy, &mut drafts, &Inputs::default());
    assert_eq!(drafts.outcome, before, "the outcome crosses the ABI unchanged");

}

#[test]
fn the_models_counter_inputs_cross_the_abi_boundary() {
    let mut policy = Policy::new(sample()).expect("a built object loads");
    let mut inputs = Inputs::default();
    inputs.kv = Some(abi::KvRow { object_namespace: 2, object_slot: 7, version: 9,
        counts: abi::Counts { notifications: 3, accesses: 40, subregions: 2 } });
    inputs.states = (0..12).map(|at| abi::StateRow { object_namespace: 2,
        object_slot: 11 + at, version: 1, offset: 4096 * u64::from(at), bytes: 65536,
        bank: at, role: 1, layer: at, counts: Default::default() }).collect();
    let context = inputs.context(abi::HOOK_DRAFT);
    assert_eq!((context.states, context.state_len), (inputs.states.as_ptr(), 12));
    assert_eq!((context.kv, context.kv_present), (inputs.kv.unwrap(), 1));
    let next = policy
        .place(
            crate::engine::policy::abi::Placement::NONE,
            Default::default(),
            0,
            None,
            &mut inputs,
        )
        .expect("the sample writes a table");
    assert!(next.prefill != 0, "the KV observation reached the object");
    assert_eq!(next.tail_skip, 12, "all twelve state rows reached it");
    // The draft hook carries the same inputs.
    let mut drafts = drafts();
    run_drafts(&mut policy, &mut drafts, &inputs);
    assert_eq!(drafts.history_len, 15);

    let retained = inputs.states.as_ptr();
    inputs.refresh(None, None);
    assert_eq!(inputs.states.as_ptr(), retained);
    assert_eq!(policy.place(crate::engine::policy::abi::Placement::NONE,
        Default::default(), 0, None, &mut inputs), Some(sample_table()),
        "unbinding clears the previous model's counter inputs");
}

#[test]
fn loaded_placement_controls_block_targets_and_refusals_publish_no_moves() {
    let mut inputs = Inputs { block_room: 8192, ..Default::default() };
    let rows = [0, 1, 2, 3].map(|index| abi::Block { index, object_namespace: 42, object_slot: 10 + index, version: 3, bytes: 4096,
        heat: if index % 3 == 0 { 0 } else { 100 }, tier: u32::from(index % 2 == 0), target: u32::from(index % 2 == 0) });
    let mut policy = Policy::new(DEFAULT).unwrap();
    inputs.blocks = rows.into();
    policy.place(abi::Placement::NONE, Default::default(), 0, None, &mut inputs);
    assert_eq!(inputs.blocks.iter().map(|r| (r.index, r.target)).collect::<std::vec::Vec<_>>(), [(2, 1), (1, 1), (0, 0), (3, 0)]);
    assert!(inputs.blocks.iter().all(|r| r.object_namespace == 42 && r.object_slot == 10 + r.index && r.version == 3));
    for room in [0, 4096, u64::MAX, 4096, u64::MAX] {
        inputs.block_room = room;
        inputs.blocks = rows.into();
        policy.place(abi::Placement::NONE, Default::default(), 0, None, &mut inputs);
        assert!(inputs.blocks.iter().all(|r| r.target == u32::from(room != 0 &&
            (r.index == 2 || room == u64::MAX && r.index != 3))),
            "a larger budget keeps cold VRAM but never promotes unobserved RAM");
    }
    policy = Policy::new(sample()).unwrap();
    inputs.blocks = rows.into();
    policy.place(abi::Placement::NONE, Default::default(), 0, None, &mut inputs);
    assert!(inputs.blocks.iter().all(|r| r.target == 0), "the attached object replaces the default ranking");
    let mut instance = crate::engine::objects::tests::instance(crate::Policy::Deadline, 1);
    instance.policy_inputs.blocks = rows.into();
    instance.policy_inputs.block_room = 4096;
    instance.observe(&Default::default());
    assert_eq!(instance.policy_inputs.blocks.iter().find(|r| r.target == 1).unwrap().index, 2);
    instance.attach_policy(Box::new(Policy::new(sample()).unwrap())).unwrap();
    assert!(instance.policy_inputs.blocks.iter().all(|r| r.target == 0));
    instance.restart_placement();
    assert!(instance.policy_inputs.blocks.is_empty());
    extern "C" fn refused(c: *mut abi::Context) -> i32 { unsafe { (*(*c).blocks).target = 0; } abi::INVALID }
    extern "C" fn bad_target(c: *mut abi::Context) -> i32 { unsafe { (*(*c).blocks).target = 2; } abi::OK }
    extern "C" fn bad_index(c: *mut abi::Context) -> i32 { unsafe { (*(*c).blocks).index = 4; } abi::OK }
    for entry in [refused as abi::Entry, bad_target, bad_index] {
        policy.object.entry = entry;
        inputs.blocks = rows.into();
        assert_eq!(policy.place(abi::Placement::NONE, Default::default(), 0, None, &mut inputs), None);
        assert!(inputs.blocks.is_empty());
    }
    instance.policy_inputs.blocks = rows.into();
    let mut bad = Policy::new(sample()).unwrap();
    bad.object.entry = bad_target;
    let before = instance.policy_table();
    assert_eq!(instance.attach_policy(Box::new(bad)), Err(crate::Error::Invalid));
    assert_eq!((instance.updates.active, instance.updates.failed), (2, 3));
    assert_eq!(instance.policy_table(), before);
    assert_eq!(instance.policy_inputs.blocks[0].target, rows[0].target);
    policy.object.hooks = 0;
    inputs.blocks = rows.into();
    assert_eq!(policy.place(abi::Placement::NONE, Default::default(), 0, None, &mut inputs), None);
    assert!(inputs.blocks.is_empty());
}

fn sizing(policy: &Policy, queue: &abi::Queue, request: &abi::Request, budget: u64) -> abi::Plan {
    let mut context = abi::Context { queue: *queue, request: *request, budget, ..Default::default() };
    if policy.plan(&mut context) { context.plan } else { Default::default() }
}

#[test]
fn admission_uses_only_plan_tokens_to_cap_request_output() {
    extern "C" fn plan(context: *mut abi::Context) -> i32 {
        let c = unsafe { &mut *context };
        c.plan = abi::Plan { tokens: c.request.request as u32 - 1 }; abi::OK
    }
    for (tokens, output) in [(0, 4), (2, 2), (40, 4)] {
        let mut c = crate::engine::objects::tests::instance(crate::Policy::Deadline, 1);
        let (queue, entry) = (c.queue(), c.loaded.object.entry);
        c.loaded.object.entry = plan;
        crate::engine::owner_loop::admit(&mut c, 1, tokens + 1, &[3, 4], 4, &queue, 0, None, None).unwrap();
        c.loaded.object.entry = entry;
        for sequence in 1..=output {
            let mut events = [None; 1];
            crate::engine::owner_loop::post(&mut c, 0).unwrap();
            assert_eq!(crate::engine::owner_loop::poll(&mut c, &mut events, 1).unwrap(), 1);
            assert_eq!((events[0].unwrap().sequence, events[0].unwrap().terminal), (sequence, sequence == output));
        }
    }
}

#[test]
fn the_plan_hook_leaves_default_and_sample_admission_uncapped() {
    let sample = Policy::new(sample()).expect("a built object loads");
    let default = Policy::new(DEFAULT).expect("the default object loads");
    let request = abi::Request { work: 4, ..Default::default() };
    for policy in [&default, &sample] {
        assert!(policy.object.serves(abi::HOOK_PLAN));
        for queue in [abi::Queue::default(), abi::Queue { waiting: 3, rows: 12, capacity: 8 }] {
            assert_eq!(sizing(policy, &queue, &request, 16).tokens, 0);
        }
    }
}

#[test]
fn an_absent_refused_or_empty_plan_has_no_builtin_replacement() {
    extern "C" fn refused(context: *mut abi::Context) -> i32 {
        unsafe { (*context).plan.tokens = 7; }
        abi::INVALID
    }
    extern "C" fn empty(_: *mut abi::Context) -> i32 { abi::OK }
    let mut policy = Policy::new(sample()).unwrap();
    let queue = abi::Queue { waiting: 3, rows: 12, capacity: 8 };
    let request = abi::Request { work: 4, ..Default::default() };
    let mut ready = [0, 1].map(|slot| abi::ReadyRequest { work: crate::Work { handle: abi::Handle { slot }, count: 1, ..Default::default() }, ready_tokens: 1, ..Default::default() });
    let order = abi::RowPolicy { cursor: 0, policy: 0, last_phase: 2, mixed: true, max_batch: 2,
        budget: abi::StepBudget { prefill_tokens: 2, prefill_batch: 2, decode_batch: 2 } };
    let mut work = ready.map(|r| r.work);
    assert_eq!(policy.order(&mut ready, &mut work, order).unwrap().unwrap().first, 1);
    assert_eq!(ready.map(|r| r.work.handle.slot), [1, 0]);
    extern "C" fn publish(context: *mut abi::Context) -> i32 {
        unsafe { (*(*context).batch).len = 2; (*(*context).batch).first = 0; } abi::OK
    }
    policy.object.entry = publish;
    for row in [abi::ReadyRequest { work: crate::Work { handle: abi::Handle { slot: 9 }, ..ready[0].work }, ..ready[0] },
        abi::ReadyRequest { work: crate::Work { token: 9, ..ready[0].work }, ..ready[0] },
        abi::ReadyRequest { ready_tokens: 0, ..ready[0] }, abi::ReadyRequest { ready_tokens: 2, ..ready[0] }, ready[1]] {
        let mut source = [ready[1].work, ready[0].work];
        assert_eq!(policy.order(&mut [row, ready[1]], &mut source, order).err(), Some(crate::Error::Invalid));
    }
    policy.object.hooks &= !abi::HOOK_PLAN;
    assert_eq!(sizing(&policy, &queue, &request, 16), abi::Plan::default());
    assert!(policy.order(&mut ready, &mut work, order).unwrap().is_none());
    policy.object.hooks |= abi::HOOK_PLAN;
    policy.object.entry = refused;
    assert_eq!(sizing(&policy, &queue, &request, 16), abi::Plan::default());
    assert!(policy.order(&mut ready, &mut work, order).unwrap().is_none());
    policy.object.entry = empty;
    assert_eq!(sizing(&policy, &queue, &request, 16), abi::Plan::default());
    assert!(policy.order(&mut ready, &mut work, order).unwrap().is_none());
}

#[test]
fn the_route_hook_reads_the_costs_and_writes_the_variant() {
    // The sample picks the cheapest measured tier, and leaves the choice
    // alone when nothing is measured. The compiled-in rule it replaces
    // answers the same, so an attached object changes no scene.
    let policy = Policy::new(sample()).expect("a built object loads");
    let mut costs = abi::Tier::default();
    assert_eq!(policy.route(&costs), None, "nothing measured, no choice");
    costs.latency_ns[crate::engine::policy::SELECT_GPU] = 900;
    costs.latency_ns[crate::engine::policy::SELECT_CPU] = 1200;
    assert_eq!(
        policy.route(&costs),
        Policy::new(DEFAULT).unwrap().route(&costs),
        "the object's choice is the default object's"
    );
    assert_eq!(
        policy.route(&costs),
        Some(crate::engine::policy::SELECT_GPU)
    );
    costs.latency_ns[crate::engine::policy::SELECT_CPU] = 300;
    assert_eq!(
        policy.route(&costs),
        Some(crate::engine::policy::SELECT_CPU)
    );
}

pub(crate) fn forged_owner() -> OwnerPolicy {
    extern "C" fn forged(context: *mut abi::Context) -> i32 {
        let schedule = unsafe { &mut *(*context).schedule };
        let row = unsafe { &mut *schedule.contenders };
        row.kept = [1, 1];
        row.compute = 1;
        schedule.high = 0;
        abi::OK
    }
    let mut bad = OwnerPolicy::default();
    bad.object.entry = forged;
    bad
}

#[test]
fn owner_schedule_rejects_forged_inputs_and_preserves_the_last_good_state() {
    let mut owner = OwnerPolicy::default();
    let row = abi::Contender { id: 7, step_ns: 800, observed: 1, ..Default::default() };
    let incumbent = owner.object.entry;
    assert_eq!(owner.schedule([row].into_iter(), 1).unwrap().0[0].kept, [800, 1]);
    owner.object.entry = forged_owner().object.entry;
    assert!(owner.schedule([row].into_iter(), 2).is_none());
    owner.object.entry = incumbent;
    assert_eq!(owner.schedule([row].into_iter(), 3).unwrap().0[0].kept, [800, 1]);
    assert_eq!(owner.refusals, 1);
    let second = abi::Contender { id: 8, step_ns: 200, ..row };
    let slower = abi::Contender { step_ns: 1600, observed: 2, ..row };
    owner.schedule([row, second].into_iter(), 4).unwrap();
    owner.stage(0, forged_owner());
    let (rows, high) = owner.schedule([second, slower].into_iter(), 5).unwrap();
    assert_eq!((high, rows[0].kept, rows[1].kept), (None, [200, 1], [900, 2]));
    assert_eq!(owner.refusals, 2);
    owner.stage(0, OwnerPolicy::default());
    assert_eq!(owner.schedule([slower].into_iter(), 6).unwrap().0[0].kept, [900, 2]);
    let mut incompatible = OwnerPolicy::default();
    incompatible.schema = 0;
    let mapping = owner.object.entry as usize;
    owner.stage(0, incompatible);
    assert_eq!(owner.schedule([slower].into_iter(), 7).unwrap().0[0].kept, [1600, 2]);
    assert!(owner.restore().is_some() && owner.restore().is_none());
    assert_eq!((owner.object.entry as usize, owner.last[0].kept), (mapping, [900, 2]));
}

#[test]
fn a_body_that_is_not_a_policy_is_refused() {
    for bytes in [&b""[..], &b"not an elf at all"[..], &sample()[..sample().len() / 3]] {
        assert_eq!(Loaded::new(bytes).err(), Some(crate::Error::Invalid), "{} bytes", bytes.len());
    }
}

fn tune(policy: &mut Policy, fields: &[(&str, &str)]) {
    let mut patch = Default::default();
    for &(key, value) in fields { policy.knobs.stage(&mut patch, key, value).unwrap(); }
    policy.knobs.publish(&patch);
}

#[test]
fn the_default_object_learns_drafts_and_writes_the_next_windows_lookup() {
    let mut policy = Policy::new(DEFAULT).expect("the default object loads");
    let mut t = drafts();
    run_drafts(&mut policy, &mut t, &Inputs::default());
    assert!(t.lookup_len > 0, "the repeat's continuation is drafted");
    assert_eq!(t.lookup[0], 4, "what followed the earlier 1, 2, 3");
    assert!(t.matched >= 3);
    t.mtp[0] = 9;
    t.lookup_len = 0;
    run_drafts(&mut policy, &mut t, &Inputs::default());
    assert_eq!(t.lookup_len, 0, "the MTP disagrees");
    t.mtp_len = 0;
    run_drafts(&mut policy, &mut t, &Inputs::default());
    assert!(t.lookup_len > 0, "no MTP draft needs agreement");
    tune(&mut policy, &[("draft_width", "1")]);
    let mut one = drafts();
    run_drafts(&mut policy, &mut one, &Inputs::default());
    assert_eq!((one.lookup_len, one.mtp_len), (0, 0), "the target row fills a width of one");
}

#[test]
fn measured_mtp_cost_can_disable_proposals_without_a_lookup_history() {
    let mut policy = Policy::new(DEFAULT).unwrap();
    for _ in 0..20 {
        for (rows, ms) in [(1, 1.0), (2, 20.0), (3, 40.0)] {
            let mut drafts = abi::Drafts {
                outcome: abi::DraftOutcome { rows, accepted: 0, ms, ..Default::default() },
                mtp: [101; abi::DRAFTS], mtp_len: 2, widest: 2,
                ..abi::Drafts::EMPTY
            };
            run_drafts(&mut policy, &mut drafts, &Inputs::default());
        }
    }
    let mut drafts = abi::Drafts { mtp_len: 2, widest: 2, ..abi::Drafts::EMPTY };
    run_drafts(&mut policy, &mut drafts, &Inputs::default());
    assert_eq!(drafts.mtp_len, 0);
    assert_eq!(drafts.lookup_len, 0);
    let mut fresh = Policy::new(DEFAULT).unwrap();
    drafts.mtp_len = 2;
    run_drafts(&mut fresh, &mut drafts, &Inputs::default());
    assert_eq!(drafts.mtp_len, 2, "the original prior keeps its available proposals");
    assert_eq!(fresh.migrate_from(&policy), Ok(true));
    run_drafts(&mut fresh, &mut drafts, &Inputs::default());
    assert_eq!(drafts.mtp_len, 0, "the replacement kept measured costs");
}

#[test]
fn the_default_object_refines_the_one_request_share_and_a_fixed_share_holds() {
    // Strata's measured case (`pcie.rs`): a 13 GB/s link, 1.5 MB blobs,
    // 35 us a missed Expert, 0.55 refined to 0.15 after 48 windows.
    let run = |table: crate::engine::policy::abi::Placement, windows| {
        let mut policy = Policy::new(DEFAULT).expect("the default object loads");
        if windows == 1 { tune(&mut policy, &[("pcie_first_windows", "1"), ("pcie_min_jobs", "1")]); }
        let mut seen = crate::engine::policy::Counters {
            alone_windows: 1, blob_bytes: 1_500_000, pcie_image: 141, ..Default::default()
        };
        let link = 13_000_000_000;
        assert_eq!(policy.place(table, seen, link, None, &mut Inputs::default()), None, "the first window starts it");
        let mut changed = None;
        for _ in 0..windows {
            seen.alone_windows += 1;
            seen.pool_ns += 35_000 * 10;
            seen.pool_jobs += 10;
            let next = policy.place(table, seen, link, None, &mut Inputs::default());
            changed = next.or(changed);
        }
        changed
    };
    let open = crate::engine::policy::abi::Placement::NONE;
    assert_eq!(run(open, 48).and_then(|t| t.automatic()), Some(38), "3/20 of 256");
    let fixed = crate::engine::policy::abi::Placement { pcie_num: 0, ..open };
    assert_eq!(run(fixed, 48), None, "a share the table fixes is never refined");
    assert_eq!(run(open, 1).and_then(|t| t.automatic()), Some(38), "the first observed window now suffices");
}

#[test]
fn the_default_object_writes_its_swaps_every_four_decode_windows() {
    let mut policy = Policy::new(DEFAULT).expect("the default object loads");
    let mut swaps = swaps();
    let mut pending = [abi::Swap::default(); abi::SWAPS];
    let usage = [3.0, 0.5, 5.0, 1.0];
    swaps.usage = usage.as_ptr();
    let mut seen = crate::engine::policy::Counters::default();
    for _ in 0..3 {
        seen.decode_windows += 1;
        run_swaps(&mut policy, &mut swaps, &mut pending, seen, 0);
    }
    assert_eq!(unsafe { swaps.current(0) }.round, 0, "no round before the fourth window");
    seen.decode_windows += 1;
    run_swaps(&mut policy, &mut swaps, &mut pending, seen, 0);
    let swap = swaps.updates[0];
    assert_eq!((swap.layer, swap.incoming, swap.outgoing, unsafe { swaps.current(0) }.round), (0, 2, 1, 1));
    assert_eq!((swaps.decay, unsafe { *swaps.usage.add(2) }), (0.7, 5.0));
    seen.decode_windows += 32;
    run_swaps(&mut policy, &mut swaps, &mut pending, seen, 0);
    assert_eq!(unsafe { swaps.current(0) }.round, 0);
    policy.restart().unwrap();
    seen.decode_windows = 4;
    run_swaps(&mut policy, &mut swaps, &mut pending, seen, 0);
    assert_eq!(unsafe { swaps.current(0) }.round, 1);
}

fn swaps() -> Box<abi::Swaps> {
    let mut swaps = unsafe { Box::<abi::Swaps>::new_zeroed().assume_init() };
    swaps.layers = 1;
    swaps.experts = 4;
    static USAGE: [f32; 4] = [0.0, 0.25, 0.5, 0.75];
    swaps.usage = USAGE.as_ptr();
    swaps.usage_len = 4;
    swaps
}
fn run_swaps(policy: &mut Policy, swaps: &mut abi::Swaps, pending: &mut [abi::Swap; abi::SWAPS], counters: crate::engine::policy::Counters, link: u64) -> abi::Placement {
    swaps.decay = 1.0;
    swaps.pending = pending.as_ptr();
    swaps.changed = [0; 2];
    let (mut resident, mut at_hand) = ([0; abi::JOIN_BITS], [0; abi::JOIN_BITS]);
    (resident[0], at_hand[0]) = (0b0011, 0b1111);
    let mut context = abi::Context {
        resident: &resident, at_hand: &at_hand,
        placement: abi::Placement::NONE,
        placement_out: abi::Placement::NONE,
        counters, link,
        hooks: abi::HOOK_PLACEMENT | abi::HOOK_TIER,
        swaps,
        ..abi::Context::default()
    };
    assert_eq!((policy.object.entry)(&mut context), abi::OK);
    for i in 0..abi::SWAPS { pending[i] = unsafe { swaps.current(i) }; }
    context.placement_out
}
fn drafts() -> abi::Drafts {
    static HISTORY: [u32; 15] = [1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6, 1, 2, 3];
    let mut drafts = abi::Drafts {
        outcome: crate::engine::policy::DraftOutcome {
            flags: crate::engine::policy::DraftOutcome::LOOKUP,
            rows: 3, accepted: 2, matched: 8, ms: 1.0,
        },
        history: HISTORY.as_ptr(), history_len: HISTORY.len() as u32,
        mtp_len: 1, widest: 7,
        ..abi::Drafts::EMPTY
    };
    drafts.mtp[0] = 4;
    drafts
}
fn run_drafts(policy: &mut Policy, drafts: &mut abi::Drafts, inputs: &Inputs) {
    let mut context = abi::Context {
        drafts, ..inputs.context(abi::HOOK_DRAFT)
    };
    assert_eq!((policy.object.entry)(&mut context), abi::OK);
}
