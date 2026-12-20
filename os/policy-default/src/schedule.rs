// SPDX-License-Identifier: MIT
//! The owner's cross-Instance Step schedule (`HOOK_SCHEDULE`): which
//! contenders post this pass and whose Compute runlist runs High. The owner
//! keeps each contender's `kept` words for this object between calls.

use modelos_policy_abi::{Schedule, tuning::{Parameter, Registration}};

static mut SETTINGS: Registration = Registration::new(&[
    Parameter::integer("pacing_divisor", 8, 1, 64),
    Parameter::integer("aging_steps", 1, 1, 64),
]);

/// Optional scheduler-only settings. Each mapped owner has its own copy.
#[no_mangle]
pub extern "C" fn mos_schedule_tuning_v1() -> *mut Registration {
    core::ptr::addr_of_mut!(SETTINGS)
}

/// The Step time the owner paces an Instance by: a shorter Step takes it at
/// once, a longer one moves it an eighth of the way. A long prefill Step then
/// does not hold the decode Steps after it back (RQ1 count-6 on e8609c447
/// paced by the last Step alone: 0.6B TPOT medians 8.9-19.5 ms, but first
/// tokens at medians of 1.7-2.5 s, 25 s for one, against 0.15 s in the fixed
/// twin), and contention that lengthens a few Steps moves it little.
fn baseline(held: u64, seen: u64) -> u64 {
    // Safety: settings are stable for this entire hook.
    let divisor = unsafe { SETTINGS.fields[0].value as u64 };
    if held == 0 || seen <= held { seen } else { held + (seen - held) / divisor }
}

/// Deadline aging gives the oldest overdue work a turn after one measured
/// Step of lateness, and its conflicting channels drain before new work
/// posts. Otherwise a longer Step waits while a shorter Instance has a token
/// due before it would end, unless its runlist would preempt the longer one.
pub fn choose(schedule: &mut Schedule) {
    // Safety: the owner hands `len` live contenders for the call's duration.
    let all = unsafe { core::slice::from_raw_parts_mut(schedule.contenders, schedule.len as usize) };
    let now = schedule.now;
    // Safety: the owner publishes settings only between calls.
    let aging_steps = unsafe { SETTINGS.fields[1].value as u64 };
    for c in all.iter_mut().filter(|c| c.observed != c.kept[1]) {
        c.kept = [baseline(c.kept[0], c.step_ns), c.observed];
    }
    let due = |at: u64| (at != 0).then_some(at);
    let aged = all.iter().filter(|c| {
        c.ready != 0 && due(c.due_first).is_some_and(|due| due < now && now - due >= c.kept[0].saturating_mul(aging_steps))
    }).min_by_key(|c| (c.due_first, c.id)).map(|c| (c.id, c.channel));
    for at in 0..all.len() {
        let mine = all[at];
        let held_back = aged.is_some_and(|(id, channel)| id != mine.id
                && (channel < 0 || mine.channel < 0 || channel == mine.channel))
            || (aged.is_none_or(|(id, _)| id != mine.id) && all.iter().any(|other| {
                other.kept[0] != 0 && other.kept[0] < mine.kept[0]
                    && !u32::try_from(mine.channel).ok().and_then(|at| other.preempts.checked_shr(at)).is_some_and(|bits| bits & 1 != 0)
                    && (due(other.due_next).is_some_and(|due| due < now.saturating_add(mine.kept[0]))
                        || (mine.due_next == 0 && other.due_next != 0))
            }));
        all[at].dispatch = u32::from(!held_back);
    }
    schedule.high = all.iter().enumerate()
        .filter(|(_, c)| {
            (c.class == 0 || aged.is_some_and(|(id, _)| id == c.id))
                && (c.due_first != 0 || c.in_flight != 0)
                && c.compute != 0
        })
        .min_by_key(|(_, c)| (aged.is_none_or(|(id, _)| id != c.id), c.due_next == 0, due(c.due_next).or(due(c.due_first)).unwrap_or(u64::MAX), c.id))
        .map_or(-1, |(at, _)| at as i32);
}

/// The Step baseline: the first Step sets it, a shorter Step takes it at
/// once, a longer one moves it an eighth of the way.
#[test]
fn step_baseline_follows_short_steps_and_damps_long_ones() {
    assert_eq!(baseline(0, 800), 800, "the first Step sets it");
    assert_eq!(baseline(800, 800), 800);
    assert_eq!(baseline(800, 300), 300, "a shorter Step takes it at once");
    assert_eq!(baseline(800, 1600), 900, "a longer Step moves it an eighth");
    assert_eq!(baseline(100, 100_000), 100 + 99_900 / 8);
    let mut held = 1000;
    for _ in 0..4 {
        let next = baseline(held, 1_000_000);
        assert!(next > held && next < 1_000_000);
        held = next;
    }
}
