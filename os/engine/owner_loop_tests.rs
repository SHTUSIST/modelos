// SPDX-License-Identifier: MIT
extern crate std;

use super::*;
use crate::engine::policy::Observation;
use crate::engine::objects::tests::{finish_park, instance, served, wake, TestInstance};
use crate::engine::objects::{Admission, InstanceState};
use crate::gpu::runlist::{Priority, Runlists};
use std::collections::BTreeMap;
use crate::Error;

/// An Instance holding one admitted Request that wants `output` tokens.
fn serving(output: u32) -> TestInstance {
    let mut serving = instance(crate::Policy::Deadline, 1);
    serving
        .admit(
            Admission { session: 1, sharing_scope: 1, request: 1, output, first_deadline: 10, token_interval: 5, sampling: Default::default() },
            &[3, 4],
        )
        .unwrap();
    serving
}

fn refs<'a>(candidates: &[Candidate], all: &'a mut BTreeMap<u64, TestInstance>, reverse: bool) -> Vec<Candidate<&'a mut Instance<'static>>> {
    let instances = all.values_mut().map(|held| &mut **held);
    let bind = |(candidate, instance): (&Candidate, _)| {
        let Candidate { id, class, state, channel, in_flight, dispatch, step_ns, observed, deadlines, .. } = *candidate;
        Candidate { id, class, state, channel, in_flight, dispatch, step_ns, observed, deadlines, instance }
    };
    if reverse { candidates.iter().zip(instances.rev()).map(bind).collect() }
    else { candidates.iter().zip(instances).map(bind).collect() }
}

fn candidate(id: u64, channel: i32, in_flight: u32) -> Candidate {
    Candidate {
        id,
        state: InstanceState::Ready,
        channel,
        in_flight,
        dispatch: true,
        ..Candidate::default()
    }
}

#[test]
fn the_first_ready_instance_posts_without_a_preexisting_step() {
    let mut held = BTreeMap::from([(7, serving(2))]);
    let candidates = [candidate(7, 0, 0)];
    let mut events = [None; EVENTS];
    let mut borrowed = refs(&candidates, &mut held, false);
    let first = pass(
        &mut borrowed,
        &mut events,
        &Runlists::empty(),
        &crate::engine::policy::schedule::Table::DEFAULT, &mut Default::default(),
        &mut 0,
        100,
    )
    .unwrap();
    assert_eq!((first.posted, first.events, first.completed, borrowed[0].in_flight), (1, 0, 0, 1));
    drop(borrowed);
    assert!(held[&7].step_in_flight());
    held.insert(9, serving(1));
    let candidates = [candidate(9, 1, 0), candidates[0]];
    let second = pass(
        &mut refs(&candidates, &mut held, true),
        &mut events,
        &Runlists::empty(),
        &crate::engine::policy::schedule::Table::DEFAULT, &mut Default::default(),
        &mut 0,
        130,
    )
    .unwrap();
    assert_eq!((second.events, second.completed), (1, 1));
    assert!(events[0].is_some());
    assert_eq!((held[&7].step_ns(), held[&9].step_ns()), (30, 0));
    let third = pass(
        &mut refs(&candidates, &mut held, true),
        &mut events,
        &Runlists::empty(),
        &crate::engine::policy::schedule::Table::DEFAULT, &mut Default::default(),
        &mut 0,
        160,
    ).unwrap();
    assert_eq!(third.events, 2);
    assert!(events[..2].iter().flatten().all(|event| event.terminal));
    assert_eq!((held[&7].step_ns(), held[&9].step_ns()), (30, 30));
    let fourth = pass(
        &mut refs(&candidates, &mut held, true),
        &mut events,
        &Runlists::empty(),
        &crate::engine::policy::schedule::Table::DEFAULT, &mut Default::default(),
        &mut 0,
        190,
    ).unwrap();
    assert_eq!(fourth.events, 0);
    assert!(events[..fourth.events].is_empty() && events[0].is_some());
}

#[test]
fn a_pass_consumes_pacing_and_publishes_the_hardware_schedule() {
    use crate::{engine::policy::schedule::Table, gpu::channel::Engine};
    let mut held = BTreeMap::from([(1, serving(2)), (2, serving(2))]);
    for (id, elapsed_ns) in [(1, 100), (2, 500)] {
        held.get_mut(&id).unwrap().observe(&Observation { tokens: 1, elapsed_ns, busy_ns: 0 });
    }
    let mut candidates = [candidate(2, 1, 0), candidate(1, 0, 0)];
    candidates[0].class = crate::engine::policy::schedule::Class::Batch;
    let runlists = Runlists::of([Engine::Compute; 2].into_iter());
    let pass = pass(&mut refs(&candidates, &mut held, true), &mut [None; EVENTS],
        &runlists, &Table::DEFAULT, &mut Default::default(), &mut 0, 5).unwrap();
    assert_eq!(pass.posted, 1);
    assert!(held[&1].step_in_flight() && !held[&2].step_in_flight());
    let planned = pass.schedule.unwrap();
    assert_eq!(planned.get(0).unwrap().priority, crate::gpu::runlist::Priority::High);
    assert_eq!(planned.get(1).unwrap().priority, crate::gpu::runlist::Priority::Low);
    let next = super::pass(&mut refs(&candidates, &mut held, true), &mut [None; EVENTS],
        &planned, &Table::DEFAULT, &mut Default::default(), &mut 0, 6).unwrap();
    assert!(next.posted > 0 && held[&2].step_in_flight());
}

#[test]
fn a_parked_instance_posts_nothing_and_its_wake_posts_its_first_request() {
    let mut parked = served();
    parked.park_idle().unwrap();
    finish_park(&mut parked);
    assert_eq!(parked.state(), InstanceState::Retained);
    let mut held = BTreeMap::from([(1, parked), (2, serving(2))]);
    let mut candidates = [candidate(1, 0, 0), candidate(2, 1, 0)];
    candidates[0].state = InstanceState::Retained;
    let mut events = [None; EVENTS];
    let mut cursor = 0;
    let first = pass(
        &mut refs(&candidates, &mut held, false),
        &mut events,
        &Runlists::empty(),
        &crate::engine::policy::schedule::Table::DEFAULT, &mut Default::default(),
        &mut cursor,
        100,
    )
    .unwrap();
    // Only the Ready Instance posts; the parked one holds no Step and does
    // not stand in the other's way.
    assert_eq!(first.posted, 1);
    assert!(held[&2].step_in_flight() && !held[&1].step_in_flight());
    assert_eq!(held[&1].state(), InstanceState::Retained);
    // The wake gives the parked Instance a model again; its first request
    // posts on the next pass beside the other's fence.
    wake(held.get_mut(&1).unwrap());
    held.get_mut(&1)
        .unwrap()
        .admit(
            Admission { session: 1, sharing_scope: 1, request: 5, output: 2, first_deadline: 10, token_interval: 5, sampling: Default::default() },
            &[3, 4],
        )
        .unwrap();
    candidates[0].state = InstanceState::Ready;
    let mut borrowed = refs(&candidates, &mut held, false);
    let second = pass(
        &mut borrowed,
        &mut events,
        &Runlists::empty(),
        &crate::engine::policy::schedule::Table::DEFAULT, &mut Default::default(),
        &mut cursor,
        130,
    )
    .unwrap();
    assert_eq!((second.events, borrowed[0].in_flight), (1, 1));
    drop(borrowed);
    assert!(held[&1].step_in_flight());
}

#[test]
fn a_later_post_error_preserves_only_this_pass_s_fenced_events() {
    let mut first = serving(2);
    assert_eq!(first.submit_step(0), Ok(true));
    first.knobs.fail_prepare.set(Some(Error::Engine));
    let mut held = BTreeMap::from([(1, first)]);
    let candidates = [candidate(1, 0, 1)];
    let mut events = [event(99, 9); EVENTS];
    let result = pass(
        &mut refs(&candidates, &mut held, false),
        &mut events,
        &Runlists::empty(),
        &crate::engine::policy::schedule::Table::DEFAULT, &mut Default::default(),
        &mut 0,
        1,
    );
    let (error, failed) = result.unwrap_err();
    assert_eq!((error, failed.events), (Error::Engine, 1));
    assert!(events[failed.events..].iter().all(|e| e.unwrap().request == 99));
    assert_eq!(events[0].unwrap().sequence, 1);
    assert!(!held[&1].step_in_flight());
    let next = pass(
        &mut refs(&candidates, &mut held, false),
        &mut events,
        &Runlists::empty(),
        &crate::engine::policy::schedule::Table::DEFAULT, &mut Default::default(),
        &mut 0,
        2,
    )
    .unwrap();
    assert!(events[..next.events].iter().flatten().all(|event| event.cancelled));
}

#[test]
fn an_instance_is_blocked_only_by_another_in_flight_step_on_its_channel() {
    let mine = candidate(1, 0, 1);
    let dispatch = |mine, other| {
        let mut all = [mine, other];
        crate::engine::policy::schedule::Table::DEFAULT.choose(&mut Default::default(), &mut all, &Runlists::empty(), 0);
        all[0].dispatch
    };
    for (other, allowed) in [(mine, true), (candidate(2, 0, 1), false),
        (candidate(2, 1, 1), true), (candidate(2, 0, 0), true), (candidate(2, -1, 1), false)] {
        assert_eq!(dispatch(mine, other), allowed);
    }
    assert!(!dispatch(candidate(3, -1, 0), candidate(2, 5, 1)));
}

fn event(request: u32, sequence: u32) -> Option<Event> {
    Some(Event {
        handle: Handle { slot: 0 },
        request,
        session: 1,
        token: 0,
        sequence,
        terminal: false,
        cancelled: false,
    })
}

#[test]
fn a_pass_keeps_collection_order_and_each_requests_sequence() {
    let mut held = BTreeMap::from([(1, instance(crate::Policy::Deadline, 1)), (2, instance(crate::Policy::Deadline, 1))]);
    for (id, held) in &mut held {
        held.admit(Admission { session: *id, sharing_scope: 1, request: (3 - id) as u32,
            output: 2, first_deadline: 10, token_interval: 5, sampling: Default::default() }, &[3, 4]).unwrap();
        assert_eq!(held.submit_step(0), Ok(true));
    }
    let candidates = [candidate(1, 0, 1), candidate(2, 1, 1)];
    let mut events = [None; EVENTS];
    for sequence in 1..=2 {
        let done = pass(&mut refs(&candidates, &mut held, false), &mut events,
            &Runlists::empty(), &crate::engine::policy::schedule::Table::DEFAULT, &mut Default::default(),
            &mut 0, sequence as u64).unwrap();
        let order: std::vec::Vec<_> = events[..done.events].iter().flatten()
            .map(|event| (event.session, event.request, event.sequence, event.terminal)).collect();
        assert_eq!(order, [(1, 2, sequence, sequence == 2), (2, 1, sequence, sequence == 2)]);
    }
}

#[test]
fn admit_takes_a_request_through_the_plan_and_rejects_what_the_instance_would() {
    let mut idle = instance(crate::Policy::Deadline, 1);
    let queue = idle.queue();
    let first = admit(&mut idle, 1, 1, &[3, 4], 2, &queue, 100, None, None);
    assert!(first.is_ok());
    assert_eq!(idle.request_counts().0, 1);
    let again = admit(&mut idle, 1, 1, &[3, 4], 2, &queue, 100, Some(500), None);
    assert_eq!(again.unwrap_err(), Error::Invalid);
    assert!(admit(&mut idle, 1, 2, &[3], 2, &queue, 100, Some(500), Some(7)).is_ok());
    for (request, prompt, budget) in [(3, &[][..], 2), (4, &[3][..], 0)] {
        assert_eq!(admit(&mut idle, 1, request, prompt, budget, &queue, 100, None, None), Err(Error::Invalid));
    }
    assert_eq!(idle.request_counts().0, 2);
}

/// Run `post_ranked` with channel-as-runlist ranks (-1 has none), High on
/// channel 0 and Low otherwise. Return the order and total, one Step per post.
fn ranked_order(all: &mut [Candidate], cursor: &mut u64) -> (std::vec::Vec<u64>, usize) {
    crate::engine::policy::schedule::Table::DEFAULT.choose(&mut Default::default(), all, &Runlists::empty(), 0);
    let mut order = std::vec::Vec::new();
    let posted = post_ranked(
        all,
        cursor,
        |candidate| usize::try_from(candidate.channel).ok(),
        |rank| if rank == 0 { Priority::High } else { Priority::Low },
        |_, candidate| {
            order.push(candidate.id);
            candidate.in_flight += 1;
            Ok(1)
        },
    )
    .unwrap();
    (order, posted)
}

#[test]
fn ranked_posting_rotates_from_the_last_poster_and_puts_the_higher_priority_first() {
    for (low, high, expected) in [(true, false, std::vec![1]), (true, true, std::vec![2, 1]), (false, false, std::vec![])] {
        let mut ready = [candidate(1, 1, 0), candidate(2, 0, 0)];
        ready[0].state = if low { InstanceState::Ready } else { InstanceState::Retained };
        ready[1].state = if high { InstanceState::Ready } else { InstanceState::Retained };
        let (order, posted) = ranked_order(&mut ready, &mut 0);
        assert_eq!(posted, expected.len());
        assert_eq!(order, expected);
    }
    let mut all = [candidate(1, 2, 0), candidate(2, 0, 0), candidate(3, 1, 0)];
    let mut cursor = 0;
    let (order, posted) = ranked_order(&mut all, &mut cursor);
    assert_eq!((order, posted), (std::vec![2, 1, 3], 3));
    assert_eq!(cursor, 3);

    let mut all = [candidate(1, 0, 0), candidate(2, 0, 0), candidate(3, 0, 0)];
    let mut cursor = 2;
    let (order, _) = ranked_order(&mut all, &mut cursor);
    assert_eq!(order, std::vec![3]);
    assert_eq!(cursor, 3);
}

#[test]
fn ranked_posting_rotates_three_tiers_without_ranking_unpostable_instances() {
    const COUNT: usize = 97;
    let mut all: [Candidate; COUNT] =
        core::array::from_fn(|i| candidate(i as u64 + 1, i as i32, 0));
    all[COUNT - 1].channel = -1;
    for (i, candidate) in all.iter_mut().enumerate() {
        candidate.state = if i % 11 == 0 { InstanceState::Drained } else { InstanceState::Ready };
        candidate.dispatch = i % 7 != 0;
    }
    let mut cursor = COUNT as u64 - 2;
    for high in [0, 1] {
        let start = cursor as usize % COUNT;
        let mut seen = std::vec::Vec::new();
        let posted = post_ranked(
            &mut all,
            &mut cursor,
            |candidate| {
                assert!(candidate.dispatch && matches!(candidate.state, InstanceState::Ready | InstanceState::Quiescing));
                usize::try_from(candidate.channel).ok()
            },
            |rank| if rank % 2 == high { Priority::High } else { Priority::Low },
            |index, _| { seen.push(index); Ok(1) },
        ).unwrap();
        let mut expected: std::vec::Vec<_> = (0..COUNT)
            .map(|i| (start + i) % COUNT).filter(|i| i % 11 != 0 && i % 7 != 0).collect();
        expected.sort_by_key(|&i| if i == COUNT - 1 { 2 } else { usize::from(i % 2 != high) });
        assert_eq!((seen.as_slice(), posted), (expected.as_slice(), expected.len()));
        assert_eq!(cursor, *seen.last().unwrap() as u64 + 1);
    }
}

#[test]
fn ranked_posting_skips_unpostable_states_and_blocked_channels() {
    let mut all = [candidate(1, 0, 1), candidate(2, 0, 0), candidate(3, 1, 0)];
    all[2].state = InstanceState::Drained;
    let mut cursor = 0;
    let (order, posted) = ranked_order(&mut all, &mut cursor);
    assert_eq!((order, posted), (std::vec![1], 1));
    assert!(ranked_order(&mut [], &mut 0) == (std::vec::Vec::new(), 0));
}

#[test]
fn ranked_posting_keeps_a_shared_fifo_exclusive_and_errors_propagate() {
    for channel in [-1, 0] {
        let mut all = [candidate(1, 0, 1), candidate(2, channel, 0)];
        let (order, posted) = ranked_order(&mut all, &mut 0);
        assert_eq!((order, posted), (std::vec![1], 1));
    }
    let mut all = [candidate(1, 0, 1), candidate(2, 1, 0)];
    assert_eq!(ranked_order(&mut all, &mut 0), (std::vec![1, 2], 2));
    let refused = post_ranked(
        &mut all, &mut 0,
        |candidate| usize::try_from(candidate.channel).ok(),
        |rank| if rank == 0 { Priority::High } else { Priority::Low },
        |_, _| Err(Error::Invalid),
    );
    assert!(refused.is_err());
    for (count, in_flight, expected) in [(0, 0, std::vec![1, 2]), (1, 0, std::vec![1, 2]), (1, 1, std::vec![1])] {
        let mut all = [candidate(1, -1, 0), candidate(2, 0, 0)];
        let mut seen = std::vec::Vec::new();
        post_ranked(&mut all, &mut 0, |_| None, |_| Priority::Low,
            |_, c| { seen.push(c.id); c.in_flight = in_flight; Ok(count) }).unwrap();
        assert_eq!(seen, expected, "only accepted, pending Steps hold the shared channel");
    }
}

#[test]
fn post_and_poll_move_one_instance_a_step_at_a_time() {
    let mut idle = served();
    assert_eq!(post(&mut idle, 100).unwrap(), 0);
    assert!(!idle.step_in_flight());
    let mut events = [event(99, 9); EVENTS];
    assert_eq!(poll(&mut idle, &mut events, 100).unwrap(), 0);
    assert!(events.iter().all(|e| e.unwrap().request == 99));

    let mut busy = serving(2);
    assert_eq!(post(&mut busy, 100).unwrap(), 1);
    assert!(busy.step_in_flight());
    // A Step in flight blocks the next post.
    assert_eq!(post(&mut busy, 110).unwrap(), 0);
    let count = poll(&mut busy, &mut events, 130).unwrap();
    assert_eq!(count, 1);
    assert_eq!(events[0].unwrap().request, 1);
    assert!(events[count..].iter().all(|e| e.unwrap().request == 99));
    assert!(!busy.step_in_flight());
}

#[test]
fn a_pass_reports_activity() {
    let quiet = Pass::default();
    assert!(!quiet.active());
    for moved in [
        Pass { activation: true, ..Pass::default() },
        Pass { completed: 1, ..Pass::default() },
        Pass { events: 1, ..Pass::default() },
        Pass { posted: 1, ..Pass::default() },
    ] {
        assert!(moved.active());
    }
}

#[test]
fn posting_reads_each_requests_committed_output_once_and_preserves_idle_activity() {
    let mut busy = instance(crate::Policy::Deadline, 2);
    for request in 1..=2 {
        busy.admit(Admission {
            session: 1, sharing_scope: 1, request, output: 1,
            first_deadline: 10, token_interval: 5, sampling: Default::default(),
        }, &[3, 4]).unwrap();
    }
    busy.knobs.committed_reads.set(0);
    assert_eq!(post(&mut busy, 100), Ok(1));
    assert_eq!(busy.knobs.committed_reads.get(), 2);
    assert_eq!(busy.last_active_ns(), 100);
    assert_eq!(post(&mut busy, 110), Ok(0));
    assert_eq!(busy.knobs.committed_reads.get(), 2);
    assert_eq!(busy.last_active_ns(), 100);
    let mut events = [None; EVENTS];
    assert_eq!(poll(&mut busy, &mut events, 130), Ok(2));
    for event in events.iter().flatten() {
        busy.acknowledge(event.session, event.handle, 140).unwrap();
    }
    busy.knobs.committed_reads.set(0);
    assert_eq!(post(&mut busy, 150), Ok(0));
    assert_eq!(busy.knobs.committed_reads.get(), 0);
    assert_eq!(busy.last_active_ns(), 100);
}
