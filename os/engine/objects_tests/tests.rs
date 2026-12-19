//! The engine object table: admission, Steps, cancellation and the Join table,
//! on the production Gpu over a host model (`host.rs`).
use super::*;
extern crate std;
use self::std::boxed::Box;
#[path = "host_tests.rs"]
pub(crate) mod host;
#[path = "prefix_tests.rs"]
mod prefix;
use host::Knobs;
const TEST_ROWS: usize = 128;
pub(crate) struct TestInstance {
    instance: Box<Instance<'static>>,
    _workspace: Box<[u64]>,
    pub(crate) knobs: &'static Knobs,
}
impl core::ops::Deref for TestInstance {
    type Target = Instance<'static>;
    fn deref(&self) -> &Self::Target {
        &self.instance
    }
}
impl core::ops::DerefMut for TestInstance {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.instance
    }
}
/// The Image owner finishing a park: it detaches the model once the park's
/// placement is posted, then completes the placement with its final Step.
pub(crate) fn finish_park(c: &mut TestInstance) {
    drop(c.engine.detach_model().unwrap().unwrap());
    c.complete_model_park().unwrap();
}
/// A wake: the resident placement is posted, then a fresh host model built
/// under that placement's activation Step is bound.
pub(crate) fn wake(c: &mut TestInstance) {
    c.activate().unwrap();
    let ticket = c.placement_request().unwrap().ticket;
    let binding = host::binding(c.knobs, false, None);
    c.bind_model_reactivation(binding, ticket).ok().unwrap();
}
fn load_instance(
    image: Image,
    (binding, knobs): (&'static mut dyn crate::model::Runtime<'static>, &'static Knobs),
    policy: Policy,
) -> Result<TestInstance> {
    let layout = InstanceWorkspaceLayout::for_image(&image)?;
    let mut arena = self::std::vec![0u64;(layout.bytes+7)/8].into_boxed_slice();
    let mut storage = Box::<Instance<'static>>::new_uninit();
    unsafe {
        let workspace =
            InstanceWorkspace::bind(layout, arena.as_mut_ptr().cast());
        let engine = crate::engine::Gpu::new();
        let loaded = Box::new(crate::engine::policy::loaded::Policy::new(
            crate::engine::policy::loaded::DEFAULT,
        )?);
        Instance::loaded_into(storage.as_mut_ptr(), 1, image, engine, policy, loaded, workspace);
        let mut instance = storage.assume_init();
        // Registration is not readiness: every test that admits a Request
        // holds an activated Instance, as the owner does after its fence.
        instance.bind_model_activation(binding).map_err(|(error, _)| error)?;
        Ok(TestInstance {
            instance,
            _workspace: arena,
            knobs,
        })
    }
}

pub(super) fn drive_step(
    instance: &mut Instance<'_>,
    events: &mut [Option<Event>],
) -> Result<usize> {
    if events.len() < instance.event_capacity() {
        return Err(Error::Capacity);
    }
    if !instance.step_in_flight() {
        if let Some(emitted) = instance.poll_step(events, 0).map_err(|(error, _)| error)? {
            if emitted != 0 {
                return Ok(emitted);
            }
        }
        if crate::engine::owner_loop::post(instance, 0)? == 0 {
            return Ok(0);
        }
    }
    loop {
        if let Some(emitted) = instance.poll_step(events, 0).map_err(|(error, _)| error)? {
            return Ok(emitted);
        }
        core::hint::spin_loop();
    }
}
fn envelope(batch: usize) -> Envelope {
    Envelope {
        host: 20 + 10 * batch.max(8) as u64,
        device: 20 + 10 * batch.max(8) as u64,
        weights_host: 20,
        weights_device: 20,
        request_host: 10,
        request_device: 10,
        max_prompt: 16,
        max_output: 16,
        max_sequence: 32,
        vocab: 100,
        max_batch: batch,
        prefill_quantum: (4 * batch as u32).max(64),
    }
}
fn image(bounds: Envelope) -> Image {
    Image::candidate(
        1,
        bounds,
    )
}
pub(crate) fn instance(policy: Policy, batch: usize) -> TestInstance {
    load_instance(image(envelope(batch)), host::gpu(false, None), policy).unwrap()
}
/// An Instance whose model owns a Join bank: `layers` by `entries`, with
/// `resident` naming the keys already in VRAM.
fn join_instance(
    policy: Policy,
    layers: u32,
    entries: u32,
    resident: &[(u32, u32)],
) -> TestInstance {
    let bounds = Envelope {
        host: 64,
        device: 64,
        max_batch: 4,
        ..envelope(4)
    };
    load_instance(image(bounds), host::gpu(false, Some((layers, entries, resident))), policy)
        .unwrap()
}
fn admission(request: u32, deadline: u64) -> Admission {
    Admission {
        session: 1,
        sharing_scope: 1,
        request,
        output: 2,
        first_deadline: deadline,
        token_interval: 5, sampling: Default::default(),
    }
}

#[test]
fn admission_checks_token_ids_before_model_preparation() {
    let mut c = instance(Policy::Deadline, 2);
    for prompt in [&[][..], &[100][..], &[u32::MAX][..], &[1; 17][..]] { assert_eq!(c.admit(admission(1, 1), prompt), Err(Error::Invalid)); }
    let s = |temperature, top_p| crate::engine::Sampling { temperature, top_p, seed: 0 };
    for a in [Admission { output: 0, ..admission(1, 1) }, Admission { output: u32::MAX, ..admission(1, 1) },
        Admission { sampling: s(0.0, 0.0), ..admission(1, 1) }, Admission { sampling: s(0.7, 1.0), ..admission(1, 1) }] {
        assert_eq!(c.admit(a, &[1]), Err(Error::Invalid));
    }
    assert_eq!(c.accounting().admitted, 0);
    // A wide declared vocabulary still cannot pass a negative i32 ABI token.
    c.image.bounds.vocab = u32::MAX;
    assert_eq!(c.admit(admission(1, 1), &[i32::MAX as u32 + 1]), Err(Error::Invalid));
    c.admit(admission(1, 1), &[i32::MAX as u32]).unwrap();
    assert_eq!(c.accounting().admitted, 1);
}

#[test]
fn requests_complete_cancel_and_release_their_reservations() {
    let mut c = instance(Policy::Deadline, 1);
    let mut events = [None; TEST_ROWS];
    let h = c.admit(admission(1, 10), &[3, 4]).unwrap();
    assert_eq!(c.cancel(2, h), Err(Error::Invalid));
    assert_eq!(c.acknowledge(1, h, 0), Err(Error::State));
    for _ in 0..2 {
        assert_eq!(drive_step(&mut c, &mut events), Ok(1));
        c.acknowledge(1, h, 1).unwrap();
    }
    assert_eq!(c.request(1, h).map(|r| r.state), Ok(RequestState::Done));
    assert_eq!(c.accounting().released, 0);
    c.acknowledge(1, h, 2).unwrap();
    let new = c.admit(admission(1, 10), &[3, 4]).unwrap();
    assert_ne!(h, new);
    assert_eq!(c.cancel(1, h), Err(Error::Invalid));
    c.cancel(1, new).unwrap();
    drive_step(&mut c, &mut events).unwrap();
    assert!(events[0].unwrap().cancelled);
    c.acknowledge(1, new, 3).unwrap();
    assert_eq!(c.accounting().live, 0);
    assert_eq!(c.accounting().host, 20);
    c.quiesce().unwrap();
    c.retire().unwrap();
    assert_eq!(c.accounting().device, 0);
}
#[test]
fn committed_answers_keep_acknowledgement_without_opening_another_step() {
    let mut c = instance(Policy::Deadline, 1);
    let h = c.admit(Admission { output: 3, ..admission(1, 10) }, &[3, 4]).unwrap();
    let mut events = [None; TEST_ROWS];
    assert_eq!(drive_step(&mut c, &mut events), Ok(1));
    c.acknowledge(1, h, 1).unwrap();
    assert_eq!(c.submit_step(1), Ok(true));
    let posted = c.engine.posted_rows()[0];
    let next = Work { count: 1, position: posted.position + 1, token: (posted.token + posted.position + posted.count + 1) % 100, ..posted };
    c.knobs.committed.set(Some((next, next.token + 1)));
    c.engine.planned_slot = Some((Phase::Decode, h.slot as usize, host::slots().reserve().unwrap()));
    assert_eq!(c.poll_step(&mut events, 1), Ok(Some(1)));
    assert!(c.engine.planned_slot.is_none());
    c.acknowledge(1, h, 1).unwrap();
    let request = c.requests[h.slot as usize].unwrap();
    let work = Work {
        count: 1,
        ..request.work()
    };
    let steps = c.accounting().steps;
    let token = request.token + 1;
    // Emulated model-owned committed data. No GPU completion is asserted here.
    c.knobs.committed.set(Some((work, token)));
    assert_eq!(crate::engine::owner_loop::post(&mut c, 100), Ok(0));
    assert_eq!(c.poll_step(&mut events, 0), Ok(Some(1)));
    let answer = events[0].unwrap();
    assert_eq!(
        (answer.handle, answer.token, answer.sequence),
        (h, token, 3)
    );
    assert!(answer.terminal);
    assert!(!c.step_in_flight());
    assert_eq!(c.accounting().steps, steps);
    c.acknowledge(1, h, 2).unwrap();
    c.acknowledge(1, h, 3).unwrap();
}

#[test]
fn committed_prefill_advances_only_consumed_rows_without_an_execution_step() {
    for resumed in [0, 1] {
        let mut c = instance(Policy::Deadline, 1);
        let h = c.admit(admission(1, 10), &[3, 4]).unwrap();
        c.requests[h.slot as usize].as_mut().unwrap().position = resumed;
        let request = c.requests[h.slot as usize].unwrap();
        let work = Work { count: 1, ..request.work() };
        c.knobs.committed.set(Some((work, if resumed == 0 {4} else {17})));
        assert!(!c.prepare_step().unwrap());
        assert!(!c.submit_step(0).unwrap());
        assert!(c.needs_poll());
        let mut events = [None; TEST_ROWS];
        if resumed == 0 {
            assert_eq!(c.poll_step(&mut events, 0), Ok(Some(0)));
            assert!(events.iter().all(Option::is_none));
            assert_eq!(c.request(1, h).map(|r| (r.state, r.phase())), Ok((RequestState::Runnable, Phase::Prefill)));
            assert_eq!(c.requests[h.slot as usize].unwrap().sequence, 0);
            assert!(c.prepare_step().unwrap());
            let request = c.requests[h.slot as usize].unwrap();
            c.knobs.committed.set(Some((Work {count:1, ..request.work()}, 17)));
        }
        assert_eq!(c.poll_step(&mut events, 0), Ok(Some(1)));
        let answer = events[0].unwrap();
        assert_eq!((answer.handle, answer.token, answer.sequence), (h, 17, 1));
        assert!(!answer.terminal);
        assert_eq!(c.requests[h.slot as usize].unwrap().position, 2);
        assert_eq!(c.accounting().steps, 0);
        assert!(!c.step_in_flight());
        c.acknowledge(1, h, 1).unwrap();
        assert_eq!(c.request(1, h).map(|r| (r.state, r.phase())), Ok((RequestState::Runnable, Phase::Decode)));
    }
}



#[test]
fn prefill_chunks_yield_to_admitted_decode_deadlines() {
    let mut c = load_instance(image(Envelope { prefill_quantum: 4, ..envelope(1) }),
        host::gpu(false, None), Policy::Deadline).unwrap();
    let mut events = [None; TEST_ROWS];
    let short = c.admit(admission(1, 1), &[1; 4]).unwrap();
    let long = c.admit(admission(2, 1000), &[1; 16]).unwrap();
    assert_eq!(drive_step(&mut c, &mut events), Ok(1));
    c.acknowledge(1, short, 1).unwrap();
    assert_eq!(drive_step(&mut c, &mut events), Ok(1));
    assert_eq!(events[0].unwrap().handle, short);
    c.acknowledge(1, short, 2).unwrap();
    c.acknowledge(1, short, 2).unwrap();
    for _ in 0..3 {
        assert_eq!(drive_step(&mut c, &mut events), Ok(0));
    }
    assert_eq!(drive_step(&mut c, &mut events), Ok(1));
    assert_eq!(events[0].unwrap().handle, long);
    assert_eq!(c.accounting().steps, 6);
}

#[test]
fn continuous_batch_refills_while_an_older_request_decodes() {
    let mut c = instance(Policy::Deadline, 16);
    c.image.bounds.host = 180;
    c.image.bounds.device = 180;
    let mut first = admission(1, 100);
    first.output = 4;
    let h = c.admit(first, &[1; 4]).unwrap();
    let mut events = [None; TEST_ROWS];
    assert_eq!(drive_step(&mut c, &mut events), Ok(1));
    c.acknowledge(1, h, 1).unwrap();
    assert_eq!(drive_step(&mut c, &mut events), Ok(1));
    c.acknowledge(1, h, 2).unwrap();
    for id in 2..=16 {
        c.admit(admission(id, 1), &[2; 4]).unwrap();
    }
    assert_eq!(c.accounting().live, 16);
    let emitted = drive_step(&mut c, &mut events).unwrap();
    assert_eq!(emitted, 15); // admit into the running service
    for e in events[..emitted].iter().flatten() {
        c.acknowledge(e.session, e.handle, 2).unwrap();
    }
    let emitted = drive_step(&mut c, &mut events).unwrap();
    assert_eq!(emitted, 16); // newcomers join the older decoder
    assert!(events[..emitted]
        .iter()
        .flatten()
        .any(|e| e.handle == h && e.sequence == 3));
    for e in events[..emitted].iter().flatten() {
        c.acknowledge(e.session, e.handle, 3).unwrap();
        if e.terminal {
            c.acknowledge(e.session, e.handle, 3).unwrap();
        }
    }
    let newcomer = c.admit(admission(17, 1), &[3; 4]).unwrap();
    assert_ne!(newcomer, h);
    assert_eq!(c.accounting().released, 15);
    assert_eq!(drive_step(&mut c, &mut events), Ok(1));
    assert_eq!(events[0].unwrap().handle, newcomer);
}

fn delayed() -> TestInstance {
    let c = instance(Policy::Deadline, 2);
    c.knobs.polls.set(2);
    c
}
#[test]
fn rotated_candidates_keep_their_identity_and_capacity_across_a_cancelled_hole() {
    for mixed in [false, true] {
        let mut c = load_instance(image(envelope(4)), host::gpu(mixed, None), Policy::Deadline).unwrap();
        let mut handles = self::std::vec::Vec::new();
        for i in 0..6 {
            handles.push(c.admit(Admission { session: 10 + i as u64, sharing_scope: 0,
                ..admission(i + 1, 6 - i as u64) }, &[1; 8][..(i + 2) as usize]).unwrap());
        }
        c.cancel(11, handles[1]).unwrap();
        let mut events = [None; TEST_ROWS];
        assert_eq!(c.poll_step(&mut events, 0), Ok(Some(1)));
        c.acknowledge(11, handles[1], 0).unwrap();
        c.cursor = 4;
        assert_eq!(c.submit_step(0), Ok(true));
        let expected = [5, 4, 3, 2];
        let intent = c.engine.program_planner.as_ref().unwrap().intent();
        assert_eq!(intent.entries.iter().map(|e| (e.request, e.useful_tokens)).collect::<self::std::vec::Vec<_>>(),
            expected.map(|i| (handles[i], i as u32 + 2)));
        assert_eq!(c.poll_step(&mut events, 0), Ok(Some(4)));
        assert_eq!(events.iter().flatten().map(|e| (e.handle, e.session)).collect::<self::std::vec::Vec<_>>(),
            expected.map(|i| (handles[i], 10 + i as u64)));
    }
}
#[test]
fn a_posted_chunk_keeps_its_rows_while_the_owner_prepares_its_successor() {
    let mut c = load_instance(image(Envelope { prefill_quantum: 6, ..envelope(2) }),
        host::gpu(false, None), Policy::Deadline).unwrap();
    c.knobs.polls.set(2);
    c.knobs.cap.set(3);
    let mut events = [None; TEST_ROWS];
    let first = c.admit(admission(1, 10), &[1; 12]).unwrap();
    let second = c.admit(admission(2, 10), &[2; 12]).unwrap();
    assert_eq!(c.submit_step(0), Ok(true));
    assert!(c.engine.planned_slot.is_none(), "the host model has one binding slot");
    assert_eq!(c.prepare_step(), Ok(false));
    assert!(c.batch[..2].iter().all(|w| w.position == 0 && w.count == 3));
    for _ in 0..2 { assert_eq!(c.poll_step(&mut events, 0), Ok(None)); }
    assert_eq!(c.poll_step(&mut events, 0), Ok(Some(0)));
    assert_eq!(c.prepare_step(), Ok(true));
    assert!(c.engine.planned_slot.is_some());
    assert!(c.engine.posted_rows().iter().all(|w| w.position == 0 && w.count == 3));
    assert!(c.batch[..2].iter().all(|w| w.position == 3 && w.count == 3));
    c.knobs.committed_reads.set(0);
    assert_eq!(c.prepare_step(), Ok(true));
    assert_eq!(c.submit_step(0), Ok(true));
    assert_eq!(c.knobs.committed_reads.get(), 0);
    assert_eq!(c.poll_step(&mut events, 0), Ok(Some(0)));
    for h in [first, second] {
        assert_eq!(c.requests[h.slot as usize].unwrap().position, 6);
        assert_eq!(c.prepare_step(), Ok(true));
        assert!(c.engine.planned_slot.is_some());
        c.cancel(1, h).unwrap();
        assert!(c.engine.planned_slot.is_none());
        assert_eq!(c.poll_step(&mut events, 0), Ok(Some(1)));
        assert!(events[0].unwrap().cancelled);
        c.acknowledge(1, h, 1).unwrap();
    }
    assert_eq!(c.accounting().live, 0);
}
#[test]
fn a_failed_completion_keeps_its_error_after_model_retirement() {
    let mut c = delayed();
    c.admit(admission(1, 10), &[1, 2]).unwrap();
    c.submit_step(0).unwrap();
    c.knobs.polls.set(0);
    c.knobs.fail_completion.set(Some(Error::Capacity));
    assert_eq!(c.engine.poll_batch(&mut [u32::MAX]), Err(Error::Capacity));
    assert!(c.engine.task.is_none());
}
#[test]
fn async_cancel_waits_for_the_entire_step_fence() {
    let mut c = delayed();
    let mut events = [None; TEST_ROWS];
    let h = c.admit(admission(1, 10), &[1, 2]).unwrap();
    assert_eq!(c.submit_step(0), Ok(true));
    assert_eq!(c.submit_step(0), Err(Error::State));
    c.cancel(1, h).unwrap();
    assert_eq!(c.acknowledge(1, h, 0), Err(Error::State));
    // Reserve another CPU-side request without reusing the submitted slot.
    let next = c.admit(admission(2, 10), &[3, 4]).unwrap();
    assert_ne!(h.slot, next.slot);
    for _ in 0..2 {
        assert_eq!(c.poll_step(&mut events, 0), Ok(None));
        assert!(events.iter().all(Option::is_none));
        assert_eq!(c.accounting().released, 0);
    }
    assert_eq!(c.poll_step(&mut events, 0), Ok(Some(1)));
    assert!(events[0].unwrap().cancelled);
    assert!(!c.step_in_flight());
    c.acknowledge(1, h, 1).unwrap();
    assert_eq!(c.accounting().released, 1);
    assert_eq!(drive_step(&mut c, &mut events), Ok(1));
    assert_eq!(events[0].unwrap().handle, next);
}


#[test]
fn pressure_park_excludes_live_requests_and_posts_one_placement() {
    let mut c = instance(Policy::Deadline, 1);
    let h = c.admit(admission(1, 10), &[3, 4]).unwrap();
    assert_eq!(c.park_idle(), Ok(false));
    assert_eq!(c.state(), InstanceState::Ready);
    let mut events = [None; TEST_ROWS];
    while c.accounting().live != 0 {
        drive_step(&mut c, &mut events).unwrap();
        c.acknowledge(1, h, 1).unwrap();
    }
    let charged = c.accounting();
    assert_eq!(c.park_idle(), Ok(true));
    assert_eq!(c.state(), InstanceState::Parking);
    assert_eq!(c.admit(admission(2, 20), &[3]), Err(Error::State));
    assert_eq!(
        c.park_idle(),
        Ok(false),
        "pressure does not duplicate a placement"
    );
    assert!(c.placement_request().is_some());
    assert_eq!(
        (c.accounting().host, c.accounting().device),
        (charged.host, charged.device),
        "an accepted park has not released any backing"
    );
}

/// An Instance drained of its first Request, so pressure may park it.
pub(crate) fn served() -> TestInstance {
    let mut c = instance(Policy::Deadline, 1);
    let h = c.admit(admission(1, 10), &[3, 4]).unwrap();
    let mut events = [None; TEST_ROWS];
    while c.accounting().live != 0 {
        drive_step(&mut c, &mut events).unwrap();
        c.acknowledge(1, h, 1).unwrap();
    }
    c
}

#[test]
fn a_park_posts_one_placement_and_the_wake_waits_for_its_fence() {
    use crate::step::PlacementRequest;
    for moving in [true, false] {
        let mut c = served();
        c.kv_placement = moving;
        c.engine.planned_slot = Some((Phase::Decode, 0, host::slots().reserve().unwrap()));
        assert_eq!(c.park_idle(), Ok(true));
        let ticket = c.placement_request().unwrap().ticket;
        assert_eq!(c.placement_request(), Some(PlacementRequest { ticket, resident: false }));
        assert!(c.engine.planned_slot.is_none());
        assert_eq!(c.kv_placement, moving, "park acceptance does not complete a COPY");
        assert_eq!((c.park_idle(), c.activate()), (Ok(false), Err(Error::State)));
        assert_eq!(c.state(), InstanceState::Parking);
        // The retained owner drains the original move before detaching.
        c.kv_placement = false;
        assert!(!c.engine.detach_model().unwrap().unwrap().in_flight());
        assert_eq!(c.state(), InstanceState::Parking);
        c.complete_model_park().unwrap();
        assert_eq!((c.state(), c.placement_request()), (InstanceState::Retained, None));
        assert_eq!((c.accounting().host, c.accounting().device), (0, 0));
        assert_eq!(c.admit(admission(2, 20), &[3]), Err(Error::State));
        let placement = crate::policy::abi::Placement { pcie_num: 42, ..Policy::Deadline.placement() };
        crate::tuning::select(&mut c, Policy::Deadline, placement).unwrap();
        c.prefix_ram_grant = 0;
        let before = c.placement_order();
        c.activate().unwrap();
        assert!(c.placement_order() > before);
        let wake = c.placement_request().unwrap().ticket;
        assert!(wake > ticket);
        assert_eq!(c.placement_request(), Some(PlacementRequest { ticket: wake, resident: true }));
        assert_eq!(c.activate(), Err(Error::State));
        let binding = host::binding(c.knobs, false, None);
        c.bind_model_reactivation(binding, wake).ok().unwrap();
        assert_eq!(c.policy_table(), placement);
        assert_eq!(c.state(), InstanceState::Ready);
        assert_eq!((c.accounting().host, c.accounting().device), (20, 20));
        let h = c.admit(admission(3, 10), &[3, 4]).unwrap();
        let mut events = [None; TEST_ROWS];
        assert_eq!(drive_step(&mut c, &mut events), Ok(1));
        assert_eq!(events[0].unwrap().handle, h);
    }
}

#[test]
fn a_refused_wake_leaves_the_instance_retained_for_the_next_request() {
    let mut c = served();
    assert_eq!(c.park_idle(), Ok(true));
    finish_park(&mut c);
    c.activate().unwrap();
    assert!(c.placement_request().is_some());
    // The RAM budget refuses the wake before the activation pipeline takes it.
    c.refuse_wake();
    assert_eq!(c.state(), InstanceState::Retained);
    assert_eq!(c.placement_request(), None);
    wake(&mut c);
    assert_eq!(c.state(), InstanceState::Ready);
}

#[test]
fn a_device_failure_resets_the_instance_and_its_wake_serves_a_new_request() {
    for (post, completed) in [(false, false), (false, true), (true, false)] {
        let mut c = delayed();
        let mut events = [None; TEST_ROWS];
        let h = c.admit(admission(1, 10), &[1, 2]).unwrap();
        c.knobs.fail_post.set(post);
        assert_eq!(c.submit_step(0), if post { Err(Error::Engine) } else { Ok(true) });
        let ticket = c.engine.task.as_ref().unwrap().step.id();
        if !post {
            let candidate = crate::policy::loaded::Policy::new(crate::policy::loaded::tests::sample()).unwrap();
            assert_eq!(c.attach_policy(Box::new(candidate)), Ok(false));
            c.knobs.fail_poll.set(!completed);
            c.knobs.fail_completion.set(completed.then_some(Error::Capacity));
            c.knobs.polls.set(0);
            assert_eq!(c.poll_step(&mut events, 0), Err((Error::Engine, 0)));
        }
        if !post { assert_eq!((c.updates.queued, c.updates.failed), (0, 2)); }
        assert_eq!(c.state(), InstanceState::Quiescing);
        assert!(c.admit(admission(2, 10), &[3, 4]).is_err());
        if !completed {
            c.knobs.fail_poll.set(false);
            c.knobs.polls.set(2);
            for _ in 0..2 {
                assert!(c.step_in_flight() && c.needs_poll());
                assert_eq!(c.poll_step(&mut events, 0), Ok(None));
                assert_eq!(c.engine.task.as_ref().unwrap().step.id(), ticket);
                assert!(c.engine.native.as_ref().unwrap().program_slots().reserve().is_none());
                assert_eq!(c.acknowledge(1, h, 0), Err(Error::State));
                assert!(events.iter().all(Option::is_none));
            }
            assert_eq!(c.poll_step(&mut events, 0), Err((Error::Engine, 0)));
        }
        assert!(c.engine.native.as_ref().unwrap().program_slots().reserve().is_some());
        assert_eq!(c.poll_step(&mut events, 0), Ok(Some(1)));
        assert!(!c.step_in_flight());
        assert!(events[0].unwrap().cancelled);
        c.acknowledge(1, h, 1).unwrap();
        assert_eq!(c.state(), InstanceState::Drained);
        c.knobs.fail_post.set(false);
        c.knobs.fail_completion.set(None);
        assert_eq!(c.park_idle(), Ok(true));
        finish_park(&mut c);
        assert_eq!(c.state(), InstanceState::Retained);
        wake(&mut c);
        assert_eq!(c.state(), InstanceState::Ready);
        let next = c.admit(admission(2, 10), &[3, 4]).unwrap();
        assert_ne!(next, h);
        assert_eq!(c.cancel(1, h), Err(Error::Invalid));
        c.knobs.polls.set(0);
        for sequence in 1..=2 {
            assert_eq!(drive_step(&mut c, &mut events), Ok(1));
            assert_eq!(events[0].unwrap().sequence, sequence);
            c.acknowledge(1, next, 1).unwrap();
        }
        c.acknowledge(1, next, 2).unwrap();
        assert_eq!(c.accounting().live, 0);
    }
}

#[test]
fn an_unloaded_instance_keeps_its_image_and_loads_again_through_a_wake() {
    let mut c = served();
    c.quiesce().unwrap();
    c.retire().unwrap();
    assert_eq!(c.state(), InstanceState::Retired);
    assert_eq!((c.accounting().host, c.accounting().device), (0, 0));
    assert_eq!(c.admit(admission(2, 20), &[3]), Err(Error::State));
    // Load: the retained Image reloads and the resident placement rebuilds
    // the model, which becomes ready only at its own fence.
    c.activate().unwrap();
    assert_eq!(c.state(), InstanceState::Restoring);
    let ticket = c.placement_request().unwrap().ticket;
    let binding = host::binding(c.knobs, false, None);
    c.bind_model_reactivation(binding, ticket).ok().unwrap();
    assert_eq!(c.state(), InstanceState::Ready);
    assert_eq!((c.accounting().host, c.accounting().device), (20, 20));
    let h = c.admit(admission(2, 10), &[3, 4]).unwrap();
    let mut events = [None; TEST_ROWS];
    assert_eq!(drive_step(&mut c, &mut events), Ok(1));
    assert_eq!(events[0].unwrap().handle, h);
}

#[test]
fn mixed_engine_runs_a_new_prompt_with_the_decode_rows_in_one_step() {
    let bounds = Envelope {
        host: 100,
        device: 100,
        ..envelope(4)
    };
    let mut c = load_instance(image(bounds), host::gpu(true, None), Policy::RoundRobin).unwrap();
    let mut events = [None; TEST_ROWS];
    let first = c.admit(admission(1, 10), &[3, 4]).unwrap();
    assert_eq!(drive_step(&mut c, &mut events), Ok(1));
    c.acknowledge(1, first, 1).unwrap();
    let second = c.admit(admission(2, 10), &[5, 6, 7]).unwrap();
    // Request 1 decodes its second token while request 2's prompt prefills.
    c.knobs.committed_reads.set(0);
    assert!(c.submit_step(0).unwrap());
    assert_eq!(c.knobs.committed_reads.get(), 2, "one eligibility query per Request");
    assert_eq!(drive_step(&mut c, &mut events), Ok(2));
    let rows = c.knobs.steps.borrow()[1].1.clone();
    assert_eq!((c.knobs.steps.borrow()[1].0, rows), (Phase::Prefill, self::std::vec![(1, 2), (2, 0)]));
    let tokens: self::std::vec::Vec<_> = events.iter().flatten()
        .map(|e| (e.request, e.sequence, e.terminal)).collect();
    assert!(tokens.contains(&(1, 2, true)) && tokens.contains(&(2, 1, false)));
    c.acknowledge(1, first, 2).unwrap();
    c.acknowledge(1, second, 2).unwrap();
    // Only decode rows remain: an ordinary Decode Step.
    assert_eq!(drive_step(&mut c, &mut events), Ok(1));
    assert_eq!(c.knobs.steps.borrow()[2], (Phase::Decode, self::std::vec![(2, 3)]));
}


#[test]
fn image_capacity_above_128_keeps_every_request_and_event() {
    let rows = 257;
    let mut c = instance(Policy::RoundRobin, rows);
    assert_eq!(c.event_capacity(), rows);
    let mut handles = self::std::vec::Vec::new();
    for i in 0..rows {
        let h = c
            .admit(
                Admission {
                    output: 1,
                    ..admission(i as u32 + 1, 1)
                },
                &[1; 4],
            )
            .unwrap();
        assert_eq!(h.slot as usize, i);
        handles.push(h);
    }
    assert_eq!(c.admit(admission(999, 1), &[1]), Err(Error::Capacity));
    assert!(c.submit_step(0).unwrap());
    let mut short = self::std::vec![None;rows-1];
    assert_eq!(c.poll_step(&mut short, 0), Err((Error::Capacity, 0)));
    assert_eq!(c.accounting().steps, 0);
    let mut events = self::std::vec![None;rows];
    assert_eq!(c.poll_step(&mut events, 0), Ok(Some(rows)));
    for (i, h) in handles.iter().enumerate() {
        let event = events[i].unwrap();
        assert_eq!(event.handle, *h);
        assert!(event.terminal);
        c.acknowledge(1, *h, 1).unwrap();
        c.acknowledge(1, *h, 1).unwrap();
    }
    assert_eq!(c.accounting().live, 0);
    for (i, old) in handles.into_iter().enumerate() {
        let h = c.admit(admission(i as u32 + 1, 1), &[1; 4]).unwrap();
        assert_eq!(h.slot, old.slot);
    }
}


#[test]
fn a_round_publishes_the_join_table_the_object_wrote() {
    // The sample routes nonresident keys to CPU and scans each layer.
    let mut joined = join_instance(Policy::Deadline, 2, 4, &[(0, 1), (1, 3)]);
    assert!(joined.engine.native.as_deref().unwrap().join_policy().is_some(), "the engine owns a bank");
    let sample = || Box::new(crate::engine::policy::loaded::Policy::new(crate::engine::policy::loaded::tests::sample()).unwrap());
    let mut limited = instance(Policy::Deadline, 1);
    limited.attach_policy(sample()).unwrap();
    limited.limits.step.prefill_tokens = 1;
    limited.admit(admission(1, 1), &[1, 2]).unwrap();
    assert_eq!(drive_step(&mut limited, &mut [None; 1]), Ok(0), "the sample must respect the prefill limit");
    joined.attach_policy(sample()).unwrap();
    joined.admit(admission(1, 1), &[1]).unwrap();
    joined.admit(admission(2, 1), &[2]).unwrap();
    assert!(joined.submit_step(0).unwrap());
    assert_eq!(joined.engine.posted_rows().iter().map(|w| w.request).collect::<alloc::vec::Vec<_>>(), [2, 1]);
    // Completion without a prefix publication needs no further Step serial.
    joined.engine.serial = u64::MAX;
    assert_eq!(joined.poll_step(&mut [None; 4], 0), Ok(Some(2)));
    // Safety: the Step drained; preparation consumed the loaded policy's table.
    unsafe {
        let bank = joined.engine.native.as_deref().unwrap().join_policy().unwrap();
        for layer in 0..2 {
            let table = bank.layer(layer);
            assert_eq!(table.strategy, crate::model::join::Strategy::Scan, "the object's strategy for layer {layer}");
            for key in 0..4 {
                use crate::model::join::Target::{Resident, Cpu};
                let want = if matches!((layer, key), (0, 1) | (1, 3)) { Resident } else { Cpu };
                assert_eq!(table.target(key), want, "layer {layer} key {key}");
            }
            assert_eq!(table.entries(), 4);
        }
    }
    // A model with no Join bank hands the object no table. An object attached
    // during the last Step installs when poll_step retires it, with no later
    // submit, and drops the successor the previous object prepared.
    let mut plain = instance(Policy::Deadline, 4);
    plain.admit(Admission { output: 1, ..admission(1, 1) }, &[1]).unwrap();
    assert!(plain.submit_step(0).unwrap());
    let before = plain.policy_table();
    assert_eq!(crate::tuning::select(&mut plain, Policy::Lru, Policy::Lru.placement()), Err(Error::State));
    assert!(plain.attach_policy(sample()).is_ok_and(|now| !now), "a Step in flight queues the object");
    assert_eq!(plain.attach_policy(sample()), Ok(false));
    assert_eq!((plain.updates.superseded, plain.updates.queued), (2, 3));
    assert_eq!(plain.policy_table(), before, "the sealed Step keeps the table it was prepared with");
    plain.engine.planned_slot = Some((Phase::Decode, 0, host::slots().reserve().unwrap()));
    assert!(plain.poll_step(&mut [None; 4], 0).is_ok_and(|events| events == Some(1)) && !plain.step_in_flight() && plain.pending_policy.is_none() && plain.engine.planned_slot.is_none(), "the object installs when the last Step retires, with no later submit");
    assert_eq!((plain.updates.active, plain.updates.queued), (3, 0));
    assert!(plain.policy_table().pcie_num == 3 && plain.engine.native.as_deref().unwrap().join_policy().is_none());
    let default = crate::policy::loaded::Policy::new(crate::policy::loaded::DEFAULT).unwrap();
    assert_eq!(plain.attach_policy(Box::new(default)), Ok(true));
    assert_eq!(plain.policy_table(), before, "an unrelated object starts from operator settings");
    crate::tuning::select(&mut plain, Policy::Lru, Policy::Lru.placement()).unwrap();
    plain.rollback_policy(4).unwrap();
    assert_eq!(plain.policy_table(), Policy::Lru.placement());
}

#[test]
fn the_default_loaded_join_publishes_once_before_step_preparation() {
    let model = host::gpu(false, Some((2, 4, &[(0, 1), (1, 3)])));
    let knobs = model.1;
    let bounds = Envelope { host: 64, device: 64, max_batch: 4, ..envelope(4) };
    let mut joined = load_instance(image(bounds), model, Policy::Deadline).unwrap();
    let mut request = admission(1, 1);
    request.output = 2;
    let handle = joined.admit(request, &[1]).unwrap();
    assert_eq!(knobs.join_reads.get(), 0);
    assert!(joined.submit_step(0).unwrap());
    let expected = [2, 0, 2, 2, 2, 2, 2, 0];
    assert_eq!(*knobs.join_at_prepare.borrow(), expected);
    assert_eq!(knobs.join_reads.get(), 1);
    for _ in 0..3 {
        let bank = joined.engine.native.as_deref().unwrap().join_policy().unwrap();
        for layer in 0..2 {
            let table = unsafe { bank.layer(layer) };
            assert_eq!(table.strategy, crate::model::join::Strategy::Probe);
            for key in 0..4 {
                assert_eq!(table.target(key) as u32, expected[(layer * 4 + key) as usize]);
            }
        }
    }
    assert_eq!(knobs.join_reads.get(), 1, "layer reads never rebuild the dictionary");
    assert_eq!(joined.poll_step(&mut [None; 4], 0), Ok(Some(1)));
    assert_eq!(knobs.join_reads.get(), 1, "completion does not republish a second split");
    joined.acknowledge(1, handle, 1).unwrap();
    assert!(joined.submit_step(0).unwrap());
    assert_eq!(knobs.join_reads.get(), 2, "one publication for the next Step");
    assert_eq!(joined.poll_step(&mut [None; 4], 0), Ok(Some(1)));
}

/// The Step baseline: the first Step sets it, a shorter Step takes it at
/// once, a longer one moves it an eighth of the way.
#[test]
fn step_baseline_follows_short_steps_and_damps_long_ones() {
    assert_eq!(step_baseline(0, 800), 800, "the first Step sets it");
    assert_eq!(step_baseline(800, 800), 800);
    assert_eq!(step_baseline(800, 300), 300, "a shorter Step takes it at once");
    assert_eq!(step_baseline(800, 1600), 900, "a longer Step moves it an eighth");
    assert_eq!(step_baseline(100, 100_000), 100 + 99_900 / 8);
    let mut held = 1000;
    for _ in 0..4 {
        let next = step_baseline(held, 1_000_000);
        assert!(next > held && next < 1_000_000);
        held = next;
    }
}

#[test]
fn deadlines_come_from_the_requests_still_producing() {
    let mut c = instance(Policy::Deadline, 2);
    assert_eq!(c.deadlines(0), (None, None));
    let first = c.admit(admission(1, 10), &[3, 4]).unwrap();
    let second = c.admit(admission(2, 20), &[3, 4]).unwrap();
    assert_eq!(c.deadlines(0), (Some(10), Some(10)));
    assert_eq!(c.deadlines(10), (Some(10), Some(10)));
    assert_eq!(c.deadlines(15), (Some(10), Some(20)));
    assert_eq!(c.deadlines(21), (Some(10), None));
    c.cancel(1, first).unwrap();
    assert_eq!(c.deadlines(15), (Some(20), Some(20)));
    c.cancel(1, second).unwrap();
    assert_eq!(c.deadlines(0), (None, None));
}

#[test]
fn waiting_deadline_keeps_the_earliest_nonzero_one() {
    let mut c = instance(Policy::Deadline, 1);
    assert_eq!(c.waiting_deadline(), None);
    c.note_waiting_deadline(0);
    assert_eq!(c.waiting_deadline(), None);
    c.note_waiting_deadline(30);
    c.note_waiting_deadline(40);
    assert_eq!(c.waiting_deadline(), Some(30));
    c.note_waiting_deadline(20);
    c.note_waiting_deadline(0);
    assert_eq!(c.waiting_deadline(), Some(20));
}

#[test]
fn reserved_state_tokens_round_each_request_up_to_the_granule() {
    let mut c = instance(Policy::Deadline, 2);
    assert_eq!(c.reserved_state_tokens(8), Ok(0));
    c.admit(admission(1, 10), &[3, 4]).unwrap();
    c.admit(admission(2, 20), &[3, 4, 5]).unwrap();
    // Demands are 2 + 2 = 4 and 3 + 2 = 5 tokens.
    assert_eq!(c.reserved_state_tokens(1), Ok(9));
    assert_eq!(c.reserved_state_tokens(4), Ok(12));
    assert_eq!(c.reserved_state_tokens(8), Ok(16));
}

#[test]
fn the_state_ceiling_is_the_sequence_bound_until_the_model_lays_out_less() {
    let mut c = instance(Policy::Deadline, 1);
    assert_eq!(c.state_ceiling(), 32);
    c.note_state_ceiling(100);
    assert_eq!(c.state_ceiling(), 32);
    c.note_state_ceiling(10);
    assert_eq!(c.state_ceiling(), 10);
}

#[test]
fn a_state_refusal_is_taken_once_and_only_while_no_request_is_owned() {
    let mut c = instance(Policy::Deadline, 1);
    assert_eq!((c.state_refusal, c.take_state_refusal()), (0, None));
    assert!(c.refuse_state_demand(0));
    assert_eq!(c.state_refusal, 1);
    assert_eq!(c.take_state_refusal(), Some(1));
    assert_eq!(c.take_state_refusal(), None);
    assert_eq!(c.state_refusal, 0);
    let h = c.admit(admission(1, 10), &[3, 4]).unwrap();
    assert!(!c.refuse_state_demand(64));
    assert_eq!(c.state_refusal, 0);
    c.cancel(1, h).unwrap();
}

#[test]
fn block_placement_holds_admission_and_steps_until_the_owner_finishes() {
    let mut c = instance(Policy::Deadline, 1);
    let h = c.admit(admission(1, 10), &[3, 4]).unwrap();
    c.kv_placement = true;
    assert_eq!((c.needs_poll(), c.holds_requests(), c.submit_step(0).unwrap(), c.park_idle().unwrap(), c.deadlines(0)), (false, true, false, false, (None, None)));
    assert_eq!(c.admit(admission(2, 10), &[3, 4]), Err(Error::State));
    c.kv_placement = false;
    assert_eq!((c.needs_poll(), c.submit_step(0).unwrap(), c.deadlines(0)), (true, true, (Some(10), Some(10))));
    c.kv_placement = true;
    assert!(c.deadlines(0) == (Some(10), Some(10)) && c.cancel(1, h).is_ok() && c.holds_requests() && c.needs_poll());
}

#[test]
fn cancel_session_stops_only_that_sessions_unsettled_requests() {
    let mut c = instance(Policy::Deadline, 3);
    let other = Admission { session: 2, ..admission(3, 10) };
    c.admit(admission(1, 10), &[3, 4]).unwrap();
    c.admit(admission(2, 10), &[3, 4]).unwrap();
    let kept = c.admit(other, &[3, 4]).unwrap();
    assert_eq!(c.cancel_session(7), Ok(0));
    assert_eq!(c.cancel_session(1), Ok(2));
    assert_eq!(c.cancel_session(1), Ok(0), "cancelling asks once");
    c.cancel(2, kept).unwrap();
}

#[test]
fn a_measured_wake_opens_the_budget_window_over_later_admissions() {
    let mut c = instance(Policy::Deadline, 2);
    assert_eq!(c.engine.seen.heat.at(100), 0, "no resident KV, no heat");
    c.admit(admission(1, 10), &[3, 4]).unwrap();
    c.observe_wake(40, 1000);
    let at_wake = c.budget_measured(1500);
    assert_eq!((at_wake.requests, at_wake.resident_ns, at_wake.wake_ns), (0, 500, 40));
    c.admit(admission(2, 10), &[3, 4]).unwrap();
    assert_eq!(c.budget_measured(1500).requests, 1);
    assert_eq!(c.budget_measured(900).resident_ns, 0, "time before the wake saturates");
}
