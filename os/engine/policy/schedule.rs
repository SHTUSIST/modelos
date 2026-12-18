// SPDX-License-Identifier: MIT
//! Instance classes and the table consumed at binding and between Steps.
//! A table update never relabels or revokes an already bound/accepted channel.
use crate::engine::owner_loop::Candidate;
use crate::engine::policy::{abi, loaded::OwnerPolicy};
use crate::gpu::runlist::{Engine, Preemption, Priority, Runlists};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Class {
    /// Interactive serving is the default; model size is not a class signal.
    #[default]
    Latency,
    Batch,
}
impl Class {
    /// Registered management names; HTTP framing/ordinals use httparse/atoi.
    pub fn named(name: &str) -> Option<Self> {
        match name {
            "latency" => Some(Self::Latency),
            "batch" => Some(Self::Batch),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Latency => "latency",
            Self::Batch => "batch",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Table {
    /// New latency bindings use High; Batch uses Low. Disabled, both use Low.
    pub priority: bool,
    /// Initial GSP schedule requests CTA preemption, or WFI when disabled.
    /// Set before GPU bootstrap; actual modes come only from its live replies.
    pub preemption: bool,
}
impl Table {
    pub const DEFAULT: Self = Self {
        priority: true,
        preemption: true,
    };
    /// Initial build selection, consumed before the first GSP post/binding.
    /// DEFAULT remains the explicit enabled policy for callers and fixtures.
    pub const fn configured() -> Self {
        Self {
            priority: !cfg!(feature = "no-runlist-priority"),
            preemption: !cfg!(feature = "no-compute-preemption"),
        }
    }
    pub fn priority(self, class: Class) -> Priority {
        match (self.priority, class) {
            (true, Class::Latency) => Priority::High,
            _ => Priority::Low,
        }
    }
}

impl Table {
    /// The owner's object decides which contenders post now and whose Compute
    /// runlist runs High (`policy::loaded::OwnerPolicy`, `HOOK_SCHEDULE`).
    /// Another Step in flight on a shared channel holds a contender back
    /// whatever it decides; a refusal holds back no other one and moves no
    /// runlist.
    pub fn choose<I>(self, owner: &mut OwnerPolicy, candidates: &mut [Candidate<I>], held: &Runlists, now: u64) -> Option<Runlists> {
        let list = |channel: i32| held.get(channel as usize);
        let decided = owner.schedule(candidates.iter().map(|c| abi::Contender {
            id: c.id,
            class: u32::from(c.class == Class::Batch),
            ready: u32::from(matches!(c.state, crate::InstanceState::Ready | crate::InstanceState::Quiescing)),
            channel: c.channel,
            in_flight: c.in_flight,
            compute: u32::from(list(c.channel).is_some_and(|l| l.engine == Engine::Compute)),
            step_ns: c.step_ns,
            observed: c.observed,
            due_first: c.deadlines.0.unwrap_or(0),
            due_next: c.deadlines.1.unwrap_or(0),
            preempts: (0..Runlists::MAX).filter(|&at| self.priority && self.preemption
                && list(c.channel).zip(held.get(at)).is_some_and(|(mine, other)| mine.preempts(&other)))
                .fold(0, |bits, at| bits | 1 << at),
            ..Default::default()
        }), now);
        for at in 0..candidates.len() {
            let mine = &candidates[at];
            let busy = candidates.iter().any(|other| {
                other.id != mine.id && other.in_flight > 0
                    && (mine.channel < 0 || other.channel < 0 || mine.channel == other.channel)
            });
            candidates[at].dispatch = !busy && decided.is_none_or(|(view, _)| view[at].dispatch != 0);
        }
        decided.and_then(|(_, high)| high).filter(|_| self.priority).and_then(|high| {
            let at = candidates[high].channel as usize;
            let compute = |i| held.get(i).is_some_and(|l| l.engine == Engine::Compute);
            if !(0..Runlists::MAX).any(|i| i != at && compute(i)) {
                return None;
            }
            let plan = held
                .with_priority(|i| {
                    if i == at {
                        Priority::High
                    } else {
                        Priority::Low
                    }
                })
                .with_preemption(|at| held.get(at).map(|list| if self.preemption { list.preemption } else { Preemption::Fence }));
            (plan != *held).then_some(plan)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::channel::Engine as Channel;
    fn contender(id: u64, class: Class, channel: i32, deadline: Option<u64>) -> Candidate {
        Candidate { id, class, channel, deadlines: (deadline, deadline), in_flight: 1, observed: 1, ..Candidate::default() }
    }
    #[test]
    fn the_active_latency_instance_due_first_holds_the_high_runlist() {
        let held = Runlists::of([Channel::Compute; 4].into_iter());
        let batch = contender(1, Class::Batch, 0, Some(5));
        let chat = contender(2, Class::Latency, 1, None);
        let due = contender(3, Class::Latency, 2, Some(90));
        let later = contender(4, Class::Latency, 3, Some(120));
        let high = |all: &mut [Candidate]| {
            let lists = Table::DEFAULT.choose(&mut Default::default(), all, &held, 0).unwrap_or(held);
            (0..Runlists::MAX).find(|&at| lists.get(at).unwrap().priority == Priority::High)
        };
        assert_eq!(Table::DEFAULT.choose(&mut Default::default(), &mut [batch], &held, 0), None);
        assert_eq!(high(&mut [batch, chat]), Some(1));
        assert_eq!(high(&mut [batch, chat, later, due]), Some(2));
        assert_eq!(high(&mut [Candidate { deadlines: (Some(1), None), ..due }, later]), Some(3));
        let twin = Candidate { id: 9, channel: 3, ..due };
        assert_eq!(high(&mut [twin, due]), Some(2));
        assert_eq!(Table::DEFAULT.choose(&mut Default::default(), &mut [Candidate { in_flight: 0, ..chat }], &held, 0), None);
        let off = Table { priority: false, ..Table::DEFAULT };
        assert_eq!(off.choose(&mut Default::default(), &mut [chat, due], &held, 0), None);
        let wfi = Table { preemption: false, ..Table::DEFAULT };
        let fenced = wfi.choose(&mut Default::default(), &mut [batch, chat], &held, 0).unwrap();
        for at in 0..2 { assert_eq!(fenced.get(at).unwrap().preemption, Preemption::Fence); }
    }
    #[test]
    fn the_holders_compute_list_becomes_high_and_the_other_low() {
        let held = Runlists::of([Channel::Compute, Channel::Compute, Channel::Copy, Channel::Copy].into_iter());
        let contender = contender(7, Class::Latency, 0, None);
        let moved = Table::DEFAULT.choose(&mut Default::default(), &mut [contender], &held, 0).unwrap();
        assert_eq!(moved.get(0).unwrap().priority, Priority::High);
        assert_eq!(moved.get(1).unwrap().priority, Priority::Low);
        for at in 2..4 { assert_eq!(moved.get(at), held.get(at)); }
        assert_eq!(Table::DEFAULT.choose(&mut Default::default(), &mut [contender], &moved, 0), None);
        let fenced = moved.with_preemption(|_| Some(Preemption::Fence));
        assert_eq!(Table::DEFAULT.choose(&mut Default::default(), &mut [contender], &fenced, 0), None);
        let copy = Candidate { channel: 2, ..contender };
        assert_eq!(Table::DEFAULT.choose(&mut Default::default(), &mut [copy], &held, 0), None);
        let lone = Runlists::of([Channel::Compute, Channel::Copy].into_iter());
        assert_eq!(Table::DEFAULT.choose(&mut Default::default(), &mut [contender], &lone, 0), None);
    }
    #[test]
    fn explicit_classes_and_priority_ablation_produce_the_binding_table() {
        assert_eq!(Table::DEFAULT.priority(Class::Latency), Priority::High);
        assert_eq!(Table::DEFAULT.priority(Class::Batch), Priority::Low);
        let off = Table { priority: false, ..Table::DEFAULT };
        for class in [Class::Latency, Class::Batch] { assert_eq!(off.priority(class), Priority::Low); }
        let no_preemption = Table { preemption: false, ..Table::DEFAULT };
        assert_eq!(no_preemption.priority(Class::Latency), Priority::High);
    }
    #[test]
    fn pacing_and_runlist_selection_share_one_publication() {
        let now = 1_000;
        let held = Runlists::of([Channel::Compute; 2].into_iter());
        let short = Candidate { step_ns: 100, deadlines: (Some(now + 100), Some(now + 100)),
            ..contender(1, Class::Latency, 0, Some(1)) };
        let long = Candidate { step_ns: 500, deadlines: (None, Some(now)),
            ..contender(2, Class::Batch, 1, None) };
        let dispatch = |table: Table, pair: [Candidate; 2], held: &Runlists| {
            let mut rows: [Candidate; 98] = core::array::from_fn(|i| Candidate { id: i as u64 + 1, in_flight: 0, ..pair[i % 2] });
            table.choose(&mut Default::default(), &mut rows, held, now); [rows[96].dispatch, rows[97].dispatch]
        };
        let pick = |short, long| dispatch(Table::DEFAULT, [short, long], &held);
        assert_eq!(pick(short, long), [true, false]);
        let choice = Table::DEFAULT.choose(&mut Default::default(), &mut [short, long], &held, now);
        assert_eq!(choice.unwrap().get(0).unwrap().priority, Priority::High);
        let later = Candidate { deadlines: (Some(now + 600), Some(now + 600)), ..short };
        assert_eq!(pick(later, long), [true, true]);
        assert_eq!(pick(Candidate { step_ns: 0, ..short }, long), [true, true]);
        assert_eq!(pick(short, Candidate { step_ns: 0, ..long }), [true, true]);
        assert_eq!(pick(short, Candidate { step_ns: 100, ..long }), [true, true]);
        let on_time = Candidate { deadlines: (None, Some(now + 9_999)), ..short };
        let late = Candidate { deadlines: (None, None), ..long };
        assert_eq!(pick(on_time, late), [true, false]);
        assert_eq!(pick(on_time, long), [true, true]);
        assert_eq!(pick(Candidate { deadlines: (Some(now - 1), None), ..short }, long), [true, true]);
        for other in [late, long] { assert_eq!(pick(Candidate { deadlines: (None, None), ..short }, other), [true, true]); }
        let overdue = Candidate { state: crate::InstanceState::Ready, deadlines: (Some(now - 501), None), in_flight: 0, ..long };
        let mut rows = [short, overdue];
        assert_eq!(Table::DEFAULT.choose(&mut Default::default(), &mut rows, &held, now).unwrap_or(held).get(1).unwrap().priority, Priority::High);
        assert_eq!([rows[0].dispatch, rows[1].dispatch], [true, true], "aged work no longer yields to shorter work");
        for channel in [-1, short.channel] {
            let mut rows = [short, Candidate { channel, ..overdue }];
            Table::DEFAULT.choose(&mut Default::default(), &mut rows, &held, now);
            assert_eq!([rows[0].dispatch, rows[1].dispatch], [false, false]);
            rows[0].in_flight = 0;
            Table::DEFAULT.choose(&mut Default::default(), &mut rows, &held, now);
            assert_eq!([rows[0].dispatch, rows[1].dispatch], [false, true], "drain, then post the older Step");
        }
        let off = Table { priority: false, ..Table::DEFAULT };
        assert_eq!(dispatch(off, [short, long], &held), [true, false]);
        let live = held.with_priority(|at| if at == 0 { Priority::High } else { Priority::Low });
        assert_eq!(dispatch(Table::DEFAULT, [short, long], &live), [true, true]);
        assert_eq!(dispatch(off, [short, long], &live), [true, false]);
        let off = Table { preemption: false, ..Table::DEFAULT };
        assert_eq!(dispatch(off, [short, long], &live), [true, false]);
        let wfi = live.with_preemption(|_| Some(Preemption::Fence));
        assert_eq!(dispatch(Table::DEFAULT, [short, long], &wfi), [true, false]);
        let shared = Candidate { channel: short.channel, ..long };
        assert_eq!(dispatch(Table::DEFAULT, [short, shared], &live), [true, false]);
        let captured = Candidate { channel: -1, ..long };
        assert_eq!(dispatch(Table::DEFAULT, [short, captured], &live), [true, false]);
    }
}
