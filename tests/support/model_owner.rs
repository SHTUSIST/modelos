// SPDX-License-Identifier: MIT
//! Actual retained Engine/Step/Channel path; device fences/results are emulated.
use modelos_core::{
    engine::{owner_loop::Candidate, policy::loaded::{OwnerPolicy, DEFAULT}, CpuQueue, Gpu},
    model::Runtime,
    step::{Device, Node, Op, Producer, Release, Rows, Step},
    Error, Image, InstanceState, Work,
};
fn candidate<'a, 'b>(instance: &'a mut modelos_core::Instance<'b>, state: InstanceState) -> Candidate<&'a mut modelos_core::Instance<'b>> {
    Candidate {
        id: 1,
        class: modelos_core::engine::policy::schedule::Class::Latency,
        state,
        channel: 37,
        in_flight: 0,
        dispatch: false,
        step_ns: 0,
        observed: 0,
        deadlines: (None, None),
        instance,
    }
}
fn owner() -> OwnerPolicy { OwnerPolicy::new(DEFAULT).unwrap() }
#[derive(Clone, Copy)]
pub struct Case<'a> {
    pub phase: modelos_core::Phase,
    pub work: &'a [Work],
    pub sampled: bool,
    pub commands: Option<[(*const u8, usize); 2]>,
    pub slots: Option<&'a modelos_core::model::program::BindingSlots<'a>>,
}
use std::cell::UnsafeCell;
pub(crate) fn ready_batch(
    work: &[Work],
    quantum: u32,
) -> Vec<modelos_core::engine::policy::batch::ReadyRequest> {
    work.iter()
        .map(|work| {
            let prefill = work.position < work.count;
            modelos_core::engine::policy::batch::ReadyRequest {
                work: *work,
                proposals: 0,
                ready_tokens: if prefill {
                    work.count.saturating_sub(work.position).min(quantum)
                } else {
                    1
                }, ..Default::default() }
        })
        .collect()
}
/// The fenced id of the emulated activation Step.
pub fn activation() -> u64 {
    9001
}
// Activation's code/weights/initial values and CPU alias-to-Mapping relation
// are emulated by the caller. A completed CPU fixture Step is NOT a device
// initialization receipt. These cases qualify the Rust call path only.
pub fn prompt_length(w: Work, hidden: bool) -> u32 {
    if w.count == 1 && w.position > 0 {
        w.position
    } else {
        w.position + w.count + u32::from(hidden)
    }
}
pub fn drive<'a>(
    binding: &'a mut dyn Runtime<'a>,
    image: Image,
    round: Case<'a>,
    signal: &[&UnsafeCell<u32>],
    tokens: &[&[UnsafeCell<i64>]],
) {
    drive_observe(binding, image, round, signal, tokens, false)
}
/// Exercise the same bound model/Step with state projection after Commit.
/// This changes no production mode or export and emulates device bytes only.
pub fn drive_checkpoint<'a>(
    binding: &'a mut dyn Runtime<'a>,
    image: Image,
    round: Case<'a>,
    signal: &[&UnsafeCell<u32>],
    tokens: &[&[UnsafeCell<i64>]],
) {
    drive_observe(binding, image, round, signal, tokens, true)
}
fn drive_observe<'a>(
    binding: &'a mut dyn Runtime<'a>,
    mut image: Image,
    round: Case<'a>,
    signal: &[&UnsafeCell<u32>],
    tokens: &[&[UnsafeCell<i64>]],
    project: bool,
) {
    let sampled = round.sampled;
    if sampled
        && round.phase == modelos_core::Phase::Prefill
        && round.work.iter().all(|w| w.position == 0)
    {
        drive_instance(binding, image, round, signal, tokens, false, 1, None);
        return;
    }
    let signal = signal[0];
    let tokens = tokens[0];
    let mut arena: Vec<Work> = vec![round.work[0]; image.bounds().max_batch];
    let key = image.key();
    let mut gpu = Gpu::new();
    assert!(!gpu.native.is_some());
    // The fixture retains the mapped preparation storage across every Flight.
    unsafe { Gpu::bind_batch_storage(&mut gpu, arena.as_mut_ptr(), arena.len()) };
    gpu.bind_model(binding).ok().unwrap();
    assert!(gpu.native.is_some());
    assert_eq!(gpu.channel(), 37);
    let hidden = !round.sampled;
    let mut scheduled = round.work.to_vec();
    let quantum = round.work.iter().map(|w| w.count).max().unwrap();
    for (w, scheduler) in round.work.iter().zip(scheduled.iter_mut()) {
        let len = prompt_length(*w, hidden);
        scheduler.count = len;
        let mut prompt: Vec<_> = (0..len).map(|i| (i + 7) % image.bounds().vocab).collect();
        let admission = Work {
            position: 0,
            count: len,
            ..*w
        };
        // The owner admits these inputs before the model receives them.
        assert_eq!(prompt.len(), admission.count as usize);
        assert!(prompt.iter().all(|&token| token < image.bounds().vocab));
        gpu.native.as_mut().unwrap().reserve(admission, &prompt, 1).unwrap();
        let owned = prompt.clone();
        prompt.fill(0);
        assert_eq!(gpu.native.as_deref().unwrap().prompt(*w).unwrap(), &owned);
        assert_ne!(gpu.native.as_deref().unwrap().prompt(*w).unwrap(), prompt.as_slice());
    }

    let unrelated = (image.bounds().max_batch > round.work.len()).then_some(Work {
        handle: modelos_core::Handle {
            slot: (image.bounds().max_batch - 1) as u32,
        },
        request: u32::MAX,
        position: 0,
        count: 1,
        token: 0,
    });
    if let Some(w) = unrelated {
        gpu.native.as_mut().unwrap().reserve(w, &[7], 1).unwrap();
    }
    let mut out = vec![u32::MAX; round.work.len()];
    let initial: Vec<_> = round
        .work
        .iter()
        .map(|w| gpu.native.as_deref().unwrap().version(*w).unwrap())
        .collect();
    let row_policy = modelos_core::engine::policy::batch::RowPolicy {
        cursor: scheduled[0].handle.slot as usize,
        policy: modelos_core::engine::objects::Policy::RoundRobin as u32, last_phase: 2,
        mixed: gpu.native.as_deref().unwrap().mixed(), max_batch: image.bounds().max_batch,
        budget: modelos_core::engine::objects::StepBudget {
            prefill_tokens: quantum, prefill_batch: image.bounds().max_batch, decode_batch: image.bounds().max_batch,
        },
    };
    // A malformed final result followed by a successful retry.
    // Every rejected attempt retains the same consumed prefix until drain.
    for pass in 1..if sampled { 3 } else { 2 } {
        for (w, &original) in scheduled.iter_mut().zip(round.work) { *w = Work { count: prompt_length(original, hidden), ..original }; }
        let mut ready = ready_batch(&scheduled, quantum);
        let mut policy = modelos_core::engine::policy::loaded::Policy::new(modelos_core::engine::policy::loaded::DEFAULT).unwrap();
        let inputs = modelos_core::engine::policy::loaded::Inputs::default();
        gpu.prepare_step(gpu.native.as_ref().unwrap().program_slots().reserve().unwrap(), row_policy, &mut scheduled, &mut ready, &mut policy, &inputs).unwrap();
        assert!(gpu.submit_batch(&mut scheduled, &mut policy, &inputs).unwrap().is_some());
        if pass == 1 {
            // A transport can retire an unrelated finished Request while the
            // next batch is running. The retained Step keeps its own Request pins borrowed.
            if let Some(w) = unrelated {
                gpu.native.as_mut().unwrap().release(w).unwrap();
            }
        }
        assert_eq!(gpu.poll_batch(&mut out), Ok(false));
        assert!(out.iter().all(|&t| t == u32::MAX));
        for (w, v) in round.work.iter().zip(&initial) {
            assert_eq!(gpu.native.as_deref().unwrap().version(*w).unwrap(), *v);
        }
        assert_eq!(Gpu::unload(&mut gpu), Err(Error::State));
        assert_ne!(unsafe { std::ptr::read_volatile(signal.get()) }, 1);
        for (i, cell) in tokens.iter().enumerate() {
            unsafe { std::ptr::write_volatile(cell.get(), (17 + i) as i64) }
        }
        if pass == 1 && sampled {
            unsafe {
                std::ptr::write_volatile(
                    tokens[round.work.len() - 1].get(),
                    i64::from(image.bounds().vocab),
                )
            };
        }
        unsafe { std::ptr::write_volatile(signal.get(), 1) };
        if pass == 1 && sampled {
            assert_eq!(
                gpu.poll_batch(&mut out),
                Err(Error::Engine)
            );
            // Failed readback may fill scratch with a valid prefix, but no
            // invalid device token or consumed Version is published.
            assert!(out.iter().enumerate().all(|(i, &t)| t == u32::MAX || t == 17 + i as u32));
            assert_eq!(out[round.work.len() - 1], u32::MAX);
            for (w, v) in round.work.iter().zip(&initial) {
                assert_eq!(gpu.native.as_deref().unwrap().version(*w).unwrap(), *v);
            }
            out.fill(u32::MAX);
        } else {
            assert_eq!(gpu.poll_batch(&mut out), Ok(true));
            if hidden {
                assert!(out.iter().all(|&t| t == 0));
            } else {
                assert_eq!(
                    out,
                    (0..round.work.len())
                        .map(|i| 17 + i as u32)
                        .collect::<Vec<_>>()
                );
            }
            for (w, v) in round.work.iter().zip(&initial) {
                let committed = gpu.native.as_deref().unwrap().version(*w).unwrap();
                assert_eq!(committed.position, u64::from(w.position + w.count));
                assert_eq!(committed.valid, 1);
                let prompt = gpu.native.as_deref().unwrap().prompt(*w).unwrap();
                let n = (w.position + w.count) as usize;
                let expected = if w.position as usize >= prompt.len() {
                    [v.history[1], w.token as i32]
                } else {
                    [
                        if n < 2 { -1 } else { prompt[n - 2] as i32 },
                        prompt[n - 1] as i32,
                    ]
                };
                assert_eq!(committed.history, expected); // NOT sampled 17+i.
                if project {
                    use modelos_core::model::StateCopy;
                    let native = gpu.native.as_deref().unwrap();
                    let kv = native.committed_kv(*w).unwrap();
                    assert_eq!(kv.version(), committed);
                    assert_eq!(native.checkpoint_layout(*w, StateCopy::Save), Ok(None));
                    let cut = (committed.position - 1) as u32;
                    assert_eq!(native.preferred_prefix_tokens(w.position, cut), Ok(None));
                    let prefix = kv.prefix(cut, native.consumed(*w).unwrap());
                    assert_eq!(prefix.version.position, u64::from(cut));
                    assert_eq!(prefix.version.history,
                        [prompt[cut as usize - 2] as i32, prompt[cut as usize - 1] as i32]);
                    assert_eq!(kv.version(), committed);
                }
            }
        }
        println!("actual Native Memory begin/drain/abort-or-batchCommit pass{pass}: Image-key{} batch{}; simulated device fence/output",key,round.work.len());
    }
    for w in round.work {
        gpu.native.as_mut().unwrap().release(*w).unwrap();
        assert!(gpu.native.as_deref().unwrap().prompt(*w).unwrap().is_empty());
    }
    Gpu::unload(&mut gpu).unwrap();
    assert!(!gpu.native.is_some());
    drop(gpu);
}

/// The real Instance owns admission/generation, scheduler count semantics,
/// immutable posted Work, output events, two transport acknowledgements and
/// retirement. Device math/activation remain CPU-emulated, as above.
fn drive_instance<'a>(
    binding: &'a mut dyn Runtime<'a>,
    mut image: Image,
    round: Case<'a>,
    signal: &[&UnsafeCell<u32>],
    tokens: &[&[UnsafeCell<i64>]],
    automatic: bool,
    output_budget: u32,
    pressure: Option<bool>,
) {
    use modelos_core::{
        Admission, Instance, InstanceState, InstanceWorkspace, InstanceWorkspaceLayout, Policy,
    };
    let key = image.key();
    let layout = InstanceWorkspaceLayout::for_image(&image).unwrap();
    let mut backing = vec![0u64; layout.bytes.div_ceil(8)];
    let workspace =
        unsafe { InstanceWorkspace::bind(layout, backing.as_mut_ptr().cast()) };
    let mut gpu = Gpu::new();
    let loaded = Box::new(
        modelos_core::engine::policy::loaded::Policy::new(
            modelos_core::engine::policy::loaded::DEFAULT,
        )
        .unwrap(),
    );
    let mut cell = Box::<Instance<'a>>::new_uninit();
    unsafe {
        Instance::loaded_into(cell.as_mut_ptr(), 1, image, gpu, Policy::Deadline, loaded, workspace)
    };
    let mut instance = unsafe { cell.assume_init() };
    assert_eq!(instance.state(), InstanceState::Activating);
    // This fixture's completed CPU Step stands for EMULATED activation only.
    instance.bind_model_activation(binding).ok().unwrap();
    assert_eq!(instance.state(), InstanceState::Ready);
    if let Some(expected_wait) = pressure {
        drive_waiting_cohort(
            &mut instance,
            round.work,
            signal,
            tokens,
            output_budget,
            expected_wait,
        );
        return;
    }
    if automatic && round.work.len() > 1 {
        drive_late_cohort(&mut instance, round.work, signal, tokens, output_budget, round.slots);
        return;
    }
    let mut handles = Vec::new();
    let mut connection = modelos_core::server::stage::Connection::EMPTY;
    for w in round.work {
        assert_eq!(w.token, 0);
        let mut prompt: Vec<_> = (0..w.count)
            .map(|i| (i + 7) % instance.image().bounds().vocab)
            .collect();
        let handle = if automatic {
            use modelos_core::server::{body, serve, stage::Phase as WirePhase};
            let head = b"POST /generate HTTP/1.1\r\n\r\n";
            let mut input = head.to_vec();
            let mut words = vec![
                body::MAGIC,
                body::VERSION,
                (28 + prompt.len() * 4) as u32,
                1,
                w.request,
                w.count,
                2, 0, 0x3f80_0000, 0, 0,
            ];
            words.extend_from_slice(&prompt);
            for word in words {
                input.extend_from_slice(&word.to_le_bytes());
            }
            connection.used = true;
            connection.phase = WirePhase::Body;
            connection.session = 41;
            connection.length = head.len();
            connection.body = input.len() - head.len();
            connection.have = input.len();
            assert_eq!(
                connection.instance, 0,
                "start with unresolved/default route identity"
            );
            let mut aligned = vec![0u32; input.len().div_ceil(4)];
            connection.input = input;
            assert_eq!(
                serve::admit_body(
                    (9, &mut instance),
                    0,
                    &mut connection,
                    &mut aligned
                ),
                Ok((1, 0))
            );
            assert_eq!(
                connection.instance, 9,
                "registry owner differs from both Image key and default ordinal0"
            );
            w.handle
        } else {
            instance
                .admit(
                    Admission {
                        session: 41,
                        sharing_scope: 0,
                        request: w.request,
                        output: if automatic { 2 } else { 1 },
                        first_deadline: 100,
                        token_interval: 1, sampling: Default::default(),
                    },
                    &prompt,
                )
                .unwrap()
        };
        assert_eq!(handle, w.handle);
        prompt.fill(0); // reserve owns the earlier known input.
        handles.push(handle);
    }
    use modelos_core::engine::owner_loop;
    let mut owner_events = [None; owner_loop::EVENTS];
    let mut cursor = 0;
    let mut tick = |held: &mut Instance<'a>, now| {
        let pass = owner_loop::pass(
            &mut [candidate(held, InstanceState::Ready)],
            &mut owner_events,
            &modelos_core::gpu::runlist::Runlists::empty(),
            &modelos_core::engine::policy::schedule::Table::DEFAULT, &mut owner(),
            &mut cursor,
            now,
        )
        .unwrap();
        (pass, owner_events)
    };
    if automatic {
        let (first, _) = tick(&mut instance, 1);
        assert_eq!((first.posted, first.events), (1, 0));
        assert!(instance.step_in_flight());
    } else {
        assert_eq!(instance.submit_step(0), Ok(true));
    }
    if let Some(slots) = round.slots {
        assert_eq!(slots.reserve().is_none(), automatic, "only a nonterminal Step prepares a successor");
    }
    let prepared_commands = round.commands.map(|commands| commands.into_iter().enumerate().map(|(slot, (pointer, bytes))| {
        let bytes = unsafe { std::slice::from_raw_parts(pointer, bytes) }.to_vec();
        assert!(slot != 0 || bytes.iter().any(|b| *b != 0), "N retains its command source before its fence");
        bytes
    }).collect::<Vec<_>>());
    let mut events = vec![None; round.work.len()];
    if automatic {
        let (p, e) = tick(&mut instance, 2);
        assert_eq!((p.events, p.posted), (0, 0));
        events.copy_from_slice(&e[..round.work.len()]);
    } else {
        assert_eq!(instance.poll_step(&mut events, 0), Ok(None));
    }
    assert!(events.iter().all(Option::is_none));
    if let (Some(commands), Some(before)) = (round.commands, prepared_commands) {
        for ((pointer, bytes), before) in commands.into_iter().zip(before) {
            assert_eq!(unsafe { std::slice::from_raw_parts(pointer, bytes) }, before,
                "a pending owner pass preserves both command sources");
        }
        assert_ne!(unsafe { signal[0].get().read_volatile() }, 1, "N has not published its completion");
    }
    for (i, token) in tokens[0].iter().enumerate() {
        unsafe { std::ptr::write_volatile(token.get(), 17 + i as i64) }
    }
    unsafe { std::ptr::write_volatile(signal[0].get(), 1) };
    if automatic {
        let (p, e) = tick(&mut instance, 100);
        assert_eq!(
            (p.events, p.posted),
            (1, 1),
            "fenced prefill posts its decode through same owner"
        );
        events.copy_from_slice(&e[..round.work.len()]);
    } else {
        assert_eq!(instance.poll_step(&mut events, 0), Ok(Some(round.work.len())));
    }
    for (i, event) in events.iter().enumerate() {
        let event = event.unwrap();
        assert_eq!(event.handle, handles[i]);
        assert_eq!(event.token, 17 + i as u32);
        assert_eq!(event.terminal, !automatic);
        assert!(!event.cancelled);
        assert_eq!(event.sequence, 1);
    }
    if automatic {
        assert_eq!(round.work.len(), 1);
        // The pass acknowledged the canonical first publication and posted
        // decode through the same scheduler.
        assert!(instance.step_in_flight());
        let (p, _) = tick(&mut instance, 101);
        assert_eq!((p.events, p.posted), (0, 0));
        unsafe {
            // Writing only slot one proves the successor retained the other lease
            // while slot zero was pending; the old serial path cannot finish.
            std::ptr::write_volatile(tokens[1][0].get(), 18);
            std::ptr::write_volatile(signal[1].get(), 1);
        }
        let (p, e) = tick(&mut instance, 102);
        assert_eq!((p.events, p.posted), (1, 0));
        events.copy_from_slice(&e[..1]);
        let e = events[0].unwrap();
        assert_eq!(
            (e.token, e.sequence, e.terminal, e.cancelled),
            (18, 2, true, false)
        );
    }
    for i in 0..handles.len() {
        if !automatic {
            instance.acknowledge(41, handles[i], 101).unwrap();
        }
        assert_eq!(instance.accounting().live, (handles.len() - i) as u64);
        // The owner's final publication acknowledgement precedes the
        // transport release in both paths; it is never acknowledged twice.
        instance.acknowledge(41, handles[i], 103).unwrap();
    }
    assert_eq!(instance.accounting().live, 0);
    let readmitted = instance.admit(
        Admission { session: 41, sharing_scope: 0, request: 9001, output: 1, first_deadline: 200, token_interval: 1, sampling: Default::default() },
        &[7],
    ).unwrap();
    instance.cancel(41, readmitted).unwrap();
    tick(&mut instance, 104);
    assert!(instance.cancel(41, readmitted).is_err());
    assert_eq!(instance.accounting().live, 0);
    if automatic {
        // Actual model runtime, without an Image/MMU owner in this CPU fixture:
        // park posts placement but cannot publish a parked state.
        assert_eq!(instance.park(), Err(Error::State));
        instance.quiesce().unwrap();
        assert_eq!(instance.state(), InstanceState::Drained);
        instance.park().unwrap();
        let operation = instance.placement_request().unwrap();
        assert!(!operation.resident);
        assert_eq!(instance.placement_request(), Some(operation));
        assert_eq!(instance.state(), InstanceState::Parking);
        assert_eq!(instance.placement_request(), Some(operation));
    } else {
        instance.quiesce().unwrap();
        instance.retire().unwrap();
        assert_eq!(instance.state(), InstanceState::Retired);
    }
    println!(
        "actual Instance lifecycle: Image-key{} batch{} quantum{}; CPU-emulated device",
        key,
        round.work.len(),
        instance.image().bounds().prefill_quantum
    );
    drop(instance);
    drop(backing);
}

/// Same automatic owner, with the supplied functional completion budget.
pub fn drive_automatic<'a>(
    binding: &'a mut dyn Runtime<'a>,
    image: Image,
    round: Case<'a>,
    signal: &[&UnsafeCell<u32>],
    tokens: &[&[UnsafeCell<i64>]],
    output_budget: u32,
) {
    drive_instance(
        binding,
        image,
        round,
        signal,
        tokens,
        true,
        output_budget,
        None,
    );
}

/// The real automatic owner handles a new prompt admitted while older rows
/// are in flight. Math and the release word alone are emulated. No manual
/// round or guessed shape is queued after activation.
fn drive_late_cohort<'a>(
    instance: &mut modelos_core::Instance<'a>,
    work: &[Work],
    signal: &[&UnsafeCell<u32>],
    tokens: &[&[UnsafeCell<i64>]],
    output_budget: u32,
    slots: Option<&modelos_core::model::program::BindingSlots<'a>>,
) {
    use modelos_core::{
        engine::owner_loop,
        Admission,
    };
    let mut handles = Vec::new();
    let admit = |instance: &mut modelos_core::Instance<'a>, w: &Work| {
        let prompt: Vec<_> = (0..w.count)
            .map(|i| (i + 7) % instance.image().bounds().vocab)
            .collect();
        instance
            .admit(
                Admission { session: 41, sharing_scope: 0, request: w.request, output: output_budget, first_deadline: 100, token_interval: 1, sampling: Default::default() },
                &prompt,
            )
            .unwrap()
    };
    for w in &work[..work.len() - 1] {
        handles.push(admit(instance, w));
    }
    let mut events = vec![None; work.len()];
    let mut cursor = 0;
    let mut tick = |instance: &mut modelos_core::Instance<'a>, now, state| {
        owner_loop::pass(
            &mut [candidate(instance, state)],
            &mut events,
            &modelos_core::gpu::runlist::Runlists::empty(),
            &modelos_core::engine::policy::schedule::Table::DEFAULT, &mut owner(),
            &mut cursor,
            now,
        )
        .map(|pass| (pass, events.to_vec()))
    };
    let (first, _) = tick(instance, 1, InstanceState::Ready).unwrap();
    assert_eq!((first.posted, first.events), (1, 0));
    assert!(instance.step_in_flight());
    if let Some(slots) = slots { assert!(slots.reserve().is_none()); }
    handles.push(admit(instance, work.last().unwrap()));
    if let Some(slots) = slots {
        let _idle = slots.reserve().expect("admission releases only the successor");
        assert!(slots.reserve().is_none(), "the predecessor keeps its lease");
    }
    // Preparation also runs while dispatch is disabled for this candidate.
    let (pending, _) = tick(instance, 2, InstanceState::Retired).unwrap();
    assert_eq!((pending.posted, pending.events), (0, 0));
    if let Some(slots) = slots { assert!(slots.reserve().is_none()); }
    let mut sequences = vec![0u32; work.len()];
    let mut terminal = vec![false; work.len()];
    let mut mixed = false;
    let mut widest = 0;
    for now in 3..100 {
        for token in tokens.iter().flat_map(|rows| rows.iter()) {
            unsafe {
                std::ptr::write_volatile(token.get(), 17);
            }
        }
        unsafe {
            for flag in signal { std::ptr::write_volatile(flag.get(), 1); }
        }
        let (pass, events) =
            tick(instance, now, InstanceState::Ready).expect("automatic successor accepts late prefill alongside decode");
        widest = widest.max(pass.events);
        let mut this_terminals = Vec::new();
        for event in events[..pass.events].iter().flatten() {
            let i = handles.iter().position(|h| *h == event.handle).unwrap();
            assert!(!terminal[i]);
            assert!(!event.cancelled);
            assert_eq!(event.token, 17);
            sequences[i] += 1;
            assert_eq!(event.sequence, sequences[i]);
            if event.terminal {
                assert_eq!(event.sequence, output_budget);
                terminal[i] = true;
                this_terminals.push(event.handle);
            }
        }
        // A pass that finished older requests also produced the late prompt's
        // first token: both classes shared the same actual automatic Step.
        mixed |=
            sequences.last() == Some(&1) && sequences[..sequences.len() - 1].iter().any(|n| *n > 1);
        for h in this_terminals {
            instance.acknowledge(41, h, now).unwrap();
        }
        if terminal.iter().all(|done| *done) {
            break;
        }
    }
    assert!(
        terminal.iter().all(|done| *done),
        "every admitted request finishes"
    );
    assert!(mixed, "late prefill is not serialized behind older decodes");
    assert_eq!(
        widest,
        work.len(),
        "one automatic Step publishes the whole declared cohort"
    );
    assert_eq!(instance.accounting().live, 0);
    assert!(!instance.step_in_flight());
    instance.quiesce().unwrap();
    instance.retire().unwrap();
}

/// Use the same native factory/Instance, with the same HTTP admission below.
pub fn drive_automatic_pressure<'a>(
    binding: &'a mut dyn Runtime<'a>,
    image: Image,
    round: Case<'a>,
    signal: &[&UnsafeCell<u32>],
    tokens: &[&[UnsafeCell<i64>]],
    output_budget: u32,
    expected_wait: bool,
) {
    drive_instance(
        binding,
        image,
        round,
        signal,
        tokens,
        true,
        output_budget,
        Some(expected_wait),
    );
}

fn drive_waiting_cohort<'a>(
    instance: &mut modelos_core::Instance<'a>,
    work: &[Work],
    signal: &[&UnsafeCell<u32>],
    tokens: &[&[UnsafeCell<i64>]],
    budget: u32,
    expected_wait: bool,
) {
    use modelos_core::{
        engine::owner_loop,
        server::{
            body, serve,
            stage::{Connection, Phase},
        },
    };
    // The initial compiled shape only describes the first resident wave.
    // Submit the Image's full HTTP cohort through the owner, which chooses
    // every later shape from actual admitted backing, never this template.
    let work: Vec<_> = (0..instance.image().bounds().max_batch)
        .map(|i| Work {
            request: i as u32 + 1,
            ..work[i % work.len()]
        })
        .collect();
    let mut connections: Vec<_> = work.iter().map(|_| Connection::EMPTY).collect();
    for (index, w) in work.iter().enumerate() {
        let mut words = vec![
            body::MAGIC,
            body::VERSION,
            (7 + w.count) * 4,
            1,
            w.request,
            w.count,
            budget, 0, 0x3f80_0000, 0, 0,
        ];
        words.extend((0..w.count).map(|i| (i + 7) % instance.image().bounds().vocab));
        let mut input = vec![0u8; 1 + 4 * words.len()];
        input[0] = b'H';
        for (at, word) in words.iter().enumerate() {
            input[1 + at * 4..1 + at * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
        let c = &mut connections[index];
        c.used = true;
        c.phase = Phase::Body;
        c.length = 1;
        c.body = input.len() - 1;
        c.have = input.len();
        c.session = 1000 + index as u64;
        c.input = input;
    }
    let original: Vec<_> = connections.iter().map(|c| c.input.clone()).collect();
    let mut scratch = vec![0u32; work.iter().map(|w| w.count as usize + 11).max().unwrap()];
    let mut events = vec![None; work.len()];
    let mut cursor = 0;
    let mut sequences = vec![0u32; work.len()];
    let mut admitted = 0;
    let mut completed = 0;
    let mut waited = false;
    let mut widest = 0;
    let steps = work
        .iter()
        .map(|w| u64::from(w.count) + u64::from(budget))
        .sum::<u64>()
        + 2;
    for now in 1..steps {
        for index in 0..connections.len() {
            if !matches!(connections[index].phase, Phase::Body | Phase::Adopt) {
                continue;
            }
            scratch.fill(0xdeadbeef);
            let (n, refused) = serve::admit_body(
                (1, instance),
                now,
                &mut connections[index],
                &mut scratch,
            )
            .unwrap();
            admitted += n;
            waited |= refused != 0;
            if n == 0 {
                assert_eq!(connections[index].phase, Phase::Adopt);
            }
        }
        for token in tokens.iter().flat_map(|rows| rows.iter()) {
            unsafe {
                std::ptr::write_volatile(token.get(), 17);
            }
        }
        unsafe {
            for flag in signal { std::ptr::write_volatile(flag.get(), 1); }
        }
        let pass = owner_loop::pass(
            &mut [candidate(instance, InstanceState::Ready)],
            &mut events,
            &modelos_core::gpu::runlist::Runlists::empty(),
            &modelos_core::engine::policy::schedule::Table::DEFAULT, &mut owner(),
            &mut cursor,
            now,
        )
        .unwrap();
        widest = widest.max(pass.events);
        for event in events[..pass.events].iter().flatten() {
            let index = (event.session - 1000) as usize;
            assert_eq!(connections[index].phase, Phase::Stream);
            assert_eq!(event.request, work[index].request);
            sequences[index] += 1;
            assert_eq!(event.sequence, sequences[index]);
            assert!(!event.cancelled);
            assert_eq!(event.token, 17);
            if event.terminal {
                assert_eq!(event.sequence, budget);
                instance
                    .acknowledge(event.session, event.handle, now)
                    .unwrap();
                connections[index].phase = Phase::Response;
                connections[index].live = 0;
                completed += 1;
            }
        }
        if completed == work.len() {
            break;
        }
    }
    assert_eq!(
        waited, expected_wait,
        "reservation pressure follows selected physical capacity"
    );
    if !expected_wait {
        assert_eq!(
            widest,
            work.len(),
            "the actual owner publishes the full resident cohort"
        );
    }
    assert_eq!(admitted, work.len());
    assert_eq!(completed, work.len());
    assert_eq!(sequences, vec![budget; work.len()]);
    assert!(connections.iter().zip(original).all(|(c, bytes)| c.input == bytes));
    assert_eq!(instance.accounting().live, 0);
    assert!(!instance.step_in_flight());
    println!("actual Image HTTP pressure: admitted={admitted} completed={completed} outputs={} widest={widest}; math/MMU emulated",sequences.iter().sum::<u32>());
    instance.quiesce().unwrap();
    instance.retire().unwrap();
}

/// Repeated real automatic Native submissions over fresh logical Requests.
/// GPU execution/results alone are emulated; input ownership, metadata,
/// original commands, serials and Version commits use the production owner.
pub fn drive_prefill_replays<'a>(
    binding: &'a mut dyn Runtime<'a>,
    mut image: Image,
    round: Case<'a>,
    signal: &[&UnsafeCell<u32>],
    tokens: &[&[UnsafeCell<i64>]],
    rows: &[u32],
) {
    assert_eq!(round.work.len(), 1);
    let signal = signal[0];
    let tokens = tokens[0];
    let mut arena = vec![round.work[0]; image.bounds().max_batch];
    let mut gpu = Gpu::new();
    // The fixture retains the mapped preparation storage across every Flight.
    unsafe { Gpu::bind_batch_storage(&mut gpu, arena.as_mut_ptr(), arena.len()) };
    gpu.bind_model(binding).ok().unwrap();
    for (index, &count) in rows.iter().enumerate() {
        let work = Work {
            handle: modelos_core::Handle {
                slot: 0,
            },
            request: index as u32 + 1,
            position: 0,
            token: 0,
            count,
        };
        let prompt: Vec<u32> = (0..count)
            .map(|n| (n + index as u32 + 7) % image.bounds().vocab)
            .collect();
        gpu.native.as_mut().unwrap().reserve(work, &prompt, 1)
            .unwrap_or_else(|e| panic!("replay {index}, {count} prompt tokens: {e:?}"));
        assert_eq!(gpu.native.as_deref().unwrap().prompt(work).unwrap(), prompt.as_slice());
        let before = gpu.native.as_deref().unwrap().version(work).unwrap();
        let mut output = [u32::MAX];
        let mut ready = ready_batch(&[work], count);
        let mut policy = modelos_core::engine::policy::loaded::Policy::new(modelos_core::engine::policy::loaded::DEFAULT).unwrap();
        let inputs = modelos_core::engine::policy::loaded::Inputs::default();
        gpu.prepare_step(gpu.native.as_ref().unwrap().program_slots().reserve().unwrap(),
                modelos_core::engine::policy::batch::RowPolicy {
                    cursor: 0,
                    policy: modelos_core::engine::objects::Policy::RoundRobin as u32, last_phase: 2,
                    mixed: true, max_batch: image.bounds().max_batch,
                    budget: modelos_core::engine::objects::StepBudget {
                        prefill_tokens: count, prefill_batch: 1, decode_batch: 1,
                    },
                },
                &mut [work],
                &mut ready,
                &mut policy, &inputs).unwrap();
        assert_eq!(gpu.submit_batch(&mut [work], &mut policy, &inputs),
            Ok(Some((modelos_core::Phase::Prefill, 0))));
        assert_eq!(ready[0].ready_tokens, count);
        assert_eq!(gpu.poll_batch(&mut output), Ok(false));
        assert_eq!(output, [u32::MAX]);
        assert_eq!(gpu.native.as_deref().unwrap().version(work).unwrap(), before);
        assert_eq!(Gpu::unload(&mut gpu), Err(Error::State));
        unsafe {
            std::ptr::write_volatile(tokens[0].get(), 17 + index as i64);
            std::ptr::write_volatile(signal.get(), 1);
        }
        assert_eq!(gpu.poll_batch(&mut output), Ok(true));
        assert_eq!(output, [17 + index as u32]);
        let committed = gpu.native.as_deref().unwrap().version(work).unwrap();
        assert_eq!(committed.position, u64::from(count));
        assert_eq!(committed.valid, 1);
        assert_eq!(
            committed.history,
            [
                prompt[count as usize - 2] as i32,
                prompt[count as usize - 1] as i32
            ]
        );
        gpu.native.as_mut().unwrap().release(work).unwrap();
        assert!(gpu.native.as_deref().unwrap().prompt(work).unwrap().is_empty());
    }
    Gpu::unload(&mut gpu).unwrap();
}
