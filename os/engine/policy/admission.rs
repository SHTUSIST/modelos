// SPDX-License-Identifier: MIT
//! SLO-aware admission across models (docs/osdi/experiments.md RQ1), the
//! table the owner's admission (`server::stage`) reads each
//! pass. Requests for several models compete for the GPU and the one VRAM
//! budget. The table orders every pending request across Instances by its
//! deadline (`X-Deadline-Ms`) and, for a request whose Instance is parked,
//! decides from that Instance's measured wake (`Instance::observe_wake`)
//! whether to wake it now, to defer the wake behind requests due earlier,
//! or to report it late. It drops and refuses nothing: every request is
//! still served, and the table only orders them.

/// One complete request body waiting for admission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pending {
    /// The caller's name for it (the connection slot). Ties go by it.
    pub key: usize,
    /// The Instance it is routed to.
    pub instance: u64,
    /// Its deadline on the owner clock (`X-Deadline-Ms`); None without one.
    pub deadline: Option<u64>,
    /// Its Instance is parked: a wake comes before its admission.
    pub parked: bool,
    /// That Instance's last measured wake, prepare through ready
    /// (`policy::budget::Measured::wake_ns`). 0 until it has woken once,
    /// which counts as no wake time, so its first wake measures it.
    pub wake_ns: u64,
}

/// What the owner does with one request this pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
    /// Its Instance is resident: admit it, in table order.
    Admit,
    /// Wake its parked Instance now.
    Wake,
    /// Keep its Instance parked this pass: a request ahead of it in the
    /// table that can still meet its deadline is yet to be served by this
    /// pass (a resident one, or another model's wake). It wakes on a later
    /// pass, once none is.
    Defer,
}

/// One row of the table: a request and the owner's decision for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Row {
    pub pending: Pending,
    pub decision: Decision,
    /// Its deadline can no longer be met: it has passed for a resident
    /// request, or the measured wake ends after it for a parked one. A late
    /// request is still served; aging moves it ahead of newer work.
    pub late: bool,
}

/// The wake a request waits for before its admission: its Instance's
/// measured wake when parked, none when resident.
fn wake(p: &Pending) -> u64 {
    if p.parked {
        p.wake_ns
    } else {
        0
    }
}

/// The latest moment the request's service can start and still meet its
/// deadline: the deadline, less the measured wake when its Instance is
/// parked. None without a deadline.
pub fn start_by(p: &Pending) -> Option<u64> {
    p.deadline.map(|deadline| deadline.saturating_sub(wake(p)))
}

/// Whether the request's deadline can no longer be met at `now`: a wake
/// started now (none for a resident request) ends after it.
pub fn late(now: u64, p: &Pending) -> bool {
    p.deadline
        .is_some_and(|deadline| now.saturating_add(wake(p)) > deadline)
}

/// Order aged work first, then feasible deadlines, projected misses and undated
/// work. A Request ages after one measured wake of lateness (immediately when
/// resident). One Instance's first row decides its shared wake; no row is dropped.
pub fn table(now: u64, rows: &mut [Row]) {
    for row in rows.iter_mut() {
        row.late = late(now, &row.pending);
    }
    let by_slot = crate::tuning::ADMISSION.get() == 2;
    let eager = crate::tuning::WAKE.get() == 2;
    rows.sort_unstable_by_key(|row| {
        let p = &row.pending;
        if by_slot { return (0, 0, p.key); }
        match p.deadline {
            Some(due) if due < now && now - due >= wake(p) => (0u8, due, p.key),
            Some(_) if !row.late => (1, start_by(p).unwrap_or(0), p.key),
            Some(due) => (2, due, p.key),
            None => (3, 0, p.key),
        }
    });
    // Whether an on-time request ahead is yet to be served by this pass.
    let mut ahead = false;
    for at in 0..rows.len() {
        let p = rows[at].pending;
        let decision = if !p.parked {
            Decision::Admit
        } else if let Some(first) = rows[..at]
            .iter()
            .find(|row| row.pending.parked && row.pending.instance == p.instance)
        {
            first.decision
        } else if ahead && !eager {
            Decision::Defer
        } else {
            Decision::Wake
        };
        rows[at].decision = decision;
        ahead |= p.deadline.is_some() && !rows[at].late && decision != Decision::Defer;
    }

}

#[cfg(test)]
mod tests {
    use super::Decision::{Admit, Defer, Wake};
    use super::*;
    fn row(key: usize, instance: u64, deadline: Option<u64>, parked: bool, wake_ns: u64) -> Row {
        Row {
            pending: Pending { key, instance, deadline, parked, wake_ns },
            decision: Admit,
            late: false,
        }
    }
    fn decided<const N: usize>(now: u64, mut rows: [Row; N]) -> [(usize, Decision, bool); N] {
        table(now, &mut rows);
        rows.map(|row| (row.pending.key, row.decision, row.late))
    }
    #[test]
    fn two_models_are_admitted_by_deadline_across_instances() {
        let rows = [
            row(0, 1, Some(900), false, 0),
            row(1, 2, Some(300), false, 0),
            row(2, 1, Some(600), false, 0),
        ];
        // Earliest deadline first, whichever model and slot it came in on.
        assert_eq!(
            decided(100, rows),
            [(1, Admit, false), (2, Admit, false), (0, Admit, false)]
        );
        // Missed resident deadlines age ahead of new on-time arrivals.
        assert_eq!(
            decided(700, rows),
            [(1, Admit, true), (2, Admit, true), (0, Admit, false)]
        );
    }
    #[test]
    fn a_parked_model_wakes_when_its_measured_wake_meets_the_deadline() {
        // At 1000: model 1's wake of 500 ends at 1500, before its deadline
        // 2000; model 2's wake of 500 ends after its deadline 1200.
        let meets = row(0, 1, Some(2_000), true, 500);
        let misses = row(1, 2, Some(1_200), true, 500);
        assert!(!late(1_000, &meets.pending) && late(1_000, &misses.pending));
        assert_eq!(start_by(&meets.pending), Some(1_500));
        // The one that can meet it wakes; the late one defers behind it.
        assert_eq!(
            decided(1_000, [misses, meets]),
            [(0, Wake, false), (1, Defer, true)]
        );
        // Once no on-time wake is ahead, the late one wakes: still served.
        assert_eq!(decided(1_000, [misses]), [(1, Wake, true)]);
        // Unmeasured, model 2's wake counts as none: its deadline 1200 is
        // before model 1's latest wake start 1500, so it goes first.
        let unmeasured = row(1, 2, Some(1_200), true, 0);
        assert_eq!(
            decided(1_000, [meets, unmeasured]),
            [(1, Wake, false), (0, Defer, false)]
        );
    }
    #[test]
    fn a_wake_defers_behind_resident_requests_due_before_it_must_start() {
        // Model 1 is parked, deadline 2000, wake 500: it must start by 1500.
        let parked = row(0, 1, Some(2_000), true, 500);
        // A resident request due at 1300 goes first and the wake waits.
        let earlier = row(1, 2, Some(1_300), false, 0);
        assert_eq!(
            decided(1_000, [parked, earlier]),
            [(1, Admit, false), (0, Defer, false)]
        );
        // Due at 1800, before the parked deadline but after its latest wake
        // start: the wake goes first.
        let later = row(2, 2, Some(1_800), false, 0);
        assert_eq!(
            decided(1_000, [later, parked]),
            [(0, Wake, false), (2, Admit, false)]
        );
        // Admitted on this pass, the earlier one no longer holds the wake.
        assert_eq!(decided(1_000, [parked]), [(0, Wake, false)]);
        // Nor does it once its own deadline has passed unserved.
        assert_eq!(
            decided(1_400, [parked, earlier]),
            [(1, Admit, true), (0, Wake, false)]
        );
    }
    #[test]
    fn requests_without_a_deadline_go_last() {
        let resident = row(0, 1, None, false, 0);
        let due = row(1, 2, Some(500), false, 0);
        let parked = row(2, 3, None, true, 50);
        let overdue = row(3, 4, Some(50), false, 0);
        assert_eq!(
            decided(100, [resident, due, parked, overdue]),
            [
                (3, Admit, true),
                (1, Admit, false),
                (0, Admit, false),
                (2, Defer, false)
            ]
        );
        // With nothing on time ahead of it, the parked one wakes, last.
        assert_eq!(
            decided(100, [parked, resident, overdue]),
            [(3, Admit, true), (0, Admit, false), (2, Wake, false)]
        );
        assert_eq!(decided(100, [parked, resident]), [(0, Admit, false), (2, Wake, false)]);
    }
    #[test]
    fn rows_of_one_parked_instance_share_its_wake() {
        // Model 1's second request ranks behind a resident one, but the
        // wake its first request starts serves both.
        let first = row(0, 1, Some(1_000), true, 100);
        let resident = row(1, 2, Some(950), false, 0);
        let second = row(2, 1, Some(2_000), true, 100);
        assert_eq!(
            decided(0, [second, resident, first]),
            [(0, Wake, false), (1, Admit, false), (2, Wake, false)]
        );
    }
    #[test]
    fn an_older_missed_deadline_gets_the_next_real_request_slot_before_a_new_arrival() {
        let mut instance = crate::engine::objects::tests::instance(crate::Policy::Deadline, 4);
        let prompt = [1u32];
        let queue = instance.queue();
        // The Instance has eight Request slots; leave one free.
        for id in 1..8 {
            crate::engine::admit(
                &mut instance, 1, id, &prompt, 1, &queue, 0, None, None,
            )
            .unwrap();
        }
        let mut pending = [
            row(10, 1, Some(10), false, 0),
            row(20, 1, Some(1000), false, 0),
        ];
        table(100, &mut pending);
        let mut accepted = alloc::vec::Vec::new();
        for row in pending {
            match crate::engine::admit(
                &mut instance, 2, row.pending.key as u32, &prompt, 1, &queue,
                100, row.pending.deadline, None,
            ) {
                Ok(_) => accepted.push(row.pending.key),
                Err(error) => assert_eq!(error, crate::Error::Capacity),
            }
        }
        assert_eq!(accepted, alloc::vec![10]);
        assert_eq!(instance.state(), crate::InstanceState::Ready);
    }
    #[test]
    fn aging_orders_the_original_wake_and_late_observations_without_a_repair_pass() {
        let mut pending = [
            row(0, 1, Some(10), true, 50),
            row(1, 1, Some(500), true, 50),
            row(2, 2, Some(200), false, 0),
            row(3, 3, None, true, 50),
        ];
        table(100, &mut pending);
        // The overdue wake precedes new on-time work; its later row shares
        // the same Wake decision, while each row keeps its own late fact.
        assert_eq!(
            pending.map(|r| (r.pending.key, r.decision, r.late)),
            [
                (0, Wake, true),
                (2, Admit, false),
                (1, Wake, false),
                (3, Defer, false)
            ]
        );
    }
}
