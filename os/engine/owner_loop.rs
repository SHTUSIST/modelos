// SPDX-License-Identifier: MIT
//! One engine pass over the original Instances. The server owns transport
//! and calls this between admission and output drainage.
//!
//! Poll all existing Steps before any post; canonical publications are
//! acknowledged once and retained in the caller's event buffer. Refresh
//! channel occupancy from the same Instances, then invoke real submissions
//! in runlist priority order, including an idle Instance's first Step.
//! Data and output budgets still come from each Image/Request; a refused submit is never retried with a
//! guessed shape. This module contains no transport, allocator or device loop.

/// The event a pass publishes; public because the serving stage frames it.
pub use crate::engine::objects::Event;
use crate::engine::objects::{Admission, Handle, Instance, InstanceState};
use crate::engine::policy::loaded::OwnerPolicy;
use crate::gpu::runlist::Priority;
use crate::Result;
use alloc::{boxed::Box, vec, vec::Vec};

/// The boot driver's initial publication storage. `pass` accepts caller-sized
/// slices; this initial profile is not an Image's dispatch capacity.
pub const EVENTS: usize = 32;

/// Poll, post in runlist order, then prepare successors over the same borrowed Instances.
pub fn pass(
    candidates: &mut [Candidate<&mut Instance<'_>>],
    events: &mut [Option<Event>],
    runlists: &crate::gpu::runlist::Runlists,
    schedule: &crate::engine::policy::schedule::Table,
    owner: &mut OwnerPolicy,
    cursor: &mut u64,
    now: u64,
) -> core::result::Result<Pass, (crate::Error, Pass)> {
    let mut pass = Pass::default();
    let result = (|| {
        // Service compute and admission/restore receipts before choosing the
        // next post. Compute-channel occupancy remains a separate observation.
        for Candidate { id, instance, in_flight, step_ns, observed, deadlines, .. } in candidates.iter_mut() {
            // What the Instance's own work allocates is its own (the ledger).
            unsafe { crate::platform::objects::with_memory(|memory| memory.act_for(*id)) };
            if instance.needs_poll() {
                let in_flight = instance.step_in_flight();
                let result = poll(instance, &mut events[pass.events..], now);
                pass.completed += usize::from(in_flight && !instance.step_in_flight());
                let emitted = match result { Ok(count) | Err((_, count)) => count };
                pass.events += emitted;
                result.map_err(|(error, _)| error)?;
            }
            instance.report_step_stall(*id, now);
            *in_flight = u32::from(instance.step_in_flight());
            (*step_ns, *observed) = (instance.step_ns(), instance.observed());
            *deadlines = instance.deadlines(now);
        }
        pass.schedule = schedule.choose(owner, candidates, runlists, now);
        pass.posted = post_ranked(
            candidates,
            cursor,
            |candidate| usize::try_from(candidate.channel).ok().filter(|&at| runlists.get(at).is_some()),
            |list| if schedule.priority { runlists.get(list).unwrap().priority } else { Priority::Low },
            |_, candidate| {
                unsafe { crate::platform::objects::with_memory(|memory| memory.act_for(candidate.id)) };
                let posted = post(candidate.instance, now)?;
                // A synchronous submit may already have retired its Step; a
                // post counter is not authoritative channel ownership.
                candidate.in_flight = u32::from(candidate.instance.step_in_flight());
                Ok(posted as u64)
            },
        )?;
        for Candidate { id, instance, .. } in candidates.iter_mut() {
            if !instance.step_in_flight() { continue; }
            unsafe { crate::platform::objects::with_memory(|memory| memory.act_for(*id)) };
            instance.prepare_step()?;
        }
        Ok(())
    })();
    result.map(|()| pass).map_err(|error| (error, pass))
}

/// What one pass did.
#[derive(Clone, Copy, Debug, Default)]
pub struct Pass {
    /// Activation advanced independently of model output publications.
    pub activation: bool,
    /// Fenced Steps, including completions that emit no token.
    pub completed: usize,
    pub posted: usize,
    pub events: usize,
    /// Policy output for the activation owner's next hardware turn.
    pub schedule: Option<crate::gpu::runlist::Runlists>,
}

impl Pass {
    /// Whether anything moved.
    pub fn active(&self) -> bool {
        self.activation || self.completed > 0 || self.events > 0 || self.posted > 0
    }
}

// ---- One Instance's turn -------------------------------------------------

// SPDX-License-Identifier: MIT
// One turn of the owner: gather a Step's work, bound it, submit it, poll it.
//
// This is the per-Instance body of the C owner's loop, without the loop's
// walking or its timers. `Candidate` above decides *which* Instance may post;
// this decides what one Instance's post and poll actually do.
//
// An in-flight Step retains its channel, and a refused submission is
// returned without a shape retry.

/// Seal and post after the predecessor's fence. The pass prepares successors
/// while Steps run; an in-flight Step returns 0 without preparing again.
pub fn post(instance: &mut Instance<'_>, now: u64) -> Result<usize> {
    if instance.step_in_flight() {
        return Ok(0);
    }
    instance.submit_step(now).map(usize::from)
}

/// Observe one Instance's Step and account every event it published.
///
/// `ack` runs for each event after its token is recorded, because the next
/// Step may not become eligible before this one is acknowledged. It returns
/// how many events were seen.
pub fn poll(
    instance: &mut Instance<'_>,
    events: &mut [Option<Event>],
    now: u64,
) -> core::result::Result<usize, (crate::Error, usize)> {
    let Some(count) = instance.poll_step(events, now)? else {
        return Ok(0);
    };
    for event in events[..count].iter().flatten() {
        instance.acknowledge(event.session, event.handle, now).map_err(|error| (error, count))?;
    }
    Ok(count)
}

// ---- Which Instance posts next --------------------------------------------

// SPDX-License-Identifier: MIT
// Which Instance the owner posts next, and why.
//
// The owner serves every Instance from one loop. Two rules decide a Step's
// turn, and both come from the device rather than from fairness:
//
// - **One Step per channel.** Flash and a native Instance on the producer's
//   two idle channels post independently, so the device time-slices one's
//   Step while the other's waits on its per-layer flag. Two Steps on one
//   channel would interleave their Ops in one FIFO and overwrite each
//   other's device state.
// - **A captured-path Step takes the shared channel.** A Step that may use
//   the captured path has channel -1, which every path reaches, so it waits
//   for all other Steps in flight and they wait for it.
//
// Instances rotate from the last one that posted, so one Instance's steady
// stream of Steps does not starve another's.

/// Pass facts, paired with the original Instance while executing a pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Candidate<I = ()> {
    pub instance: I,
    pub id: u64,
    pub class: crate::engine::policy::schedule::Class,
    /// Ready and Quiescing Instances may post.
    pub state: InstanceState,
    /// The device channel this Instance's Step runs on; -1 when its Step may
    /// take the captured path.
    pub channel: i32,
    /// Steps this Instance has posted that have not yet fenced.
    pub in_flight: u32,
    pub dispatch: bool,
    /// Its last emitting Step's measured time, and how many it measured.
    pub step_ns: u64,
    pub observed: u64,
    /// Earliest token deadline and earliest one still on time.
    pub deadlines: (Option<u64>, Option<u64>),
}

/// Post in priority order: every Instance whose channel is on a higher
/// runlist goes before one on a lower list, and within a runlist the rotation
/// still applies.
///
/// This is the owner's half of item 11. The device side - a runlist that
/// actually preempts a running Step - is `os/gpu/runlist.rs`; here the
/// owner only decides who asks first, which is all a stepped, single-threaded
/// owner can do about priority. `rank` answers the runlist index of a
/// candidate's channel, or `None` when it has no runlist (the captured path,
/// which reaches every channel and so waits for all of them).
///
/// Each priority follows the same rotation from the last successful poster.
pub fn post_ranked<I>(
    all: &mut [Candidate<I>],
    cursor: &mut u64,
    rank: impl Fn(&Candidate<I>) -> Option<usize>,
    rank_priority: impl Fn(usize) -> Priority,
    mut post_one: impl FnMut(usize, &mut Candidate<I>) -> Result<u64>,
) -> Result<usize> {
    if all.is_empty() {
        return Ok(0);
    }
    let start = all
        .iter()
        .position(|candidate| candidate.id == *cursor)
        .map(|index| (index + 1) % all.len())
        .unwrap_or(0);
    let mut posted = 0;
    for priority in [Some(Priority::High), Some(Priority::Low), None] {
        for at in 0..all.len() {
            let index = (start + at) % all.len();
            if !all[index].dispatch || !matches!(all[index].state, InstanceState::Ready | InstanceState::Quiescing)
                || rank(&all[index]).map(&rank_priority) != priority
            {
                continue;
            }
            let count = post_one(index, &mut all[index])?;
            if count > 0 {
                *cursor = all[index].id;
                posted += count as usize;
                if all[index].in_flight > 0 {
                    let channel = all[index].channel;
                    for other in all.iter_mut() {
                        if other.id != *cursor && (channel < 0 || other.channel < 0 || channel == other.channel) {
                            other.dispatch = false;
                        }
                    }
                }
            }
        }
    }
    Ok(posted)
}

#[cfg(test)]
#[path = "owner_loop_tests.rs"]
mod tests;
/// Admit one decoded request, sizing it through the policy hooks. A body is
/// `id, count, budget, prompt...` per request, repeated.
///
/// The output budget comes from the loaded policy's plan and the Instance's own envelope.
/// A request that carries its own deadline (`deadline`, from `X-Deadline-Ms`)
/// starts with it as its first deadline; one without starts with the engine's
/// default. The token interval (`X-Token-Interval-Ms`, in ns) is the time each
/// output token after the first is due after the one before (its TPOT target);
/// None keeps the engine's 50 ms default.
#[allow(clippy::too_many_arguments)]
pub fn admit(
    instance: &mut Instance<'_>,
    session: u64,
    request: u32,
    prompt: &[u32],
    budget: u32,
    queue: &crate::engine::policy::Queue,
    now: u64,
    deadline: Option<u64>,
    interval: Option<u64>,
) -> crate::Result<Handle> {
    admit_with_sampling(
        instance, session, request, prompt, budget, queue, now, deadline, interval,
        crate::engine::Sampling::GREEDY,
    )
}

/// `admit` with the request's sampling parameters. A runtime that cannot
/// sample refuses non-greedy requests with `Error::Invalid`.
#[allow(clippy::too_many_arguments)]
pub fn admit_with_sampling(
    instance: &mut Instance<'_>,
    session: u64,
    request: u32,
    prompt: &[u32],
    budget: u32,
    queue: &crate::engine::policy::Queue,
    now: u64,
    deadline: Option<u64>,
    interval: Option<u64>,
    sampling: crate::engine::Sampling,
) -> crate::Result<Handle> {
    let shaped = crate::engine::policy::Request {
        request: u64::from(request),
        instance: session,
        deadline: now,
        work: budget as u64,
    };
    let mut context = crate::engine::policy::abi::Context {
        queue: *queue, request: shaped, budget: u64::from(budget), ..Default::default()
    };
    let output = if instance.loaded.plan(&mut context) && context.plan.tokens != 0 {
        budget.min(context.plan.tokens)
    } else { budget };
    instance.admit(
        Admission {
            session,
            sharing_scope: 1,
            request,
            output,
            first_deadline: deadline.unwrap_or(now.saturating_add(instance.limits.deadline_ms * 1_000_000)),
            token_interval: interval.unwrap_or(instance.limits.interval_ms * 1_000_000), sampling,
        },
        prompt,
    )
}

/// The activation owner's per-pass turn: runlists and schedule table in,
/// whether it still has work out. The final flag requests budget
/// publication only, without polling activation or consuming schedule output.
pub type ActivationTurn = alloc::boxed::Box<
    dyn FnMut(
        u64,
        &mut crate::gpu::runlist::Runlists,
        &crate::engine::policy::schedule::Table,
        Option<crate::gpu::runlist::Runlists>,
        bool,
        &mut super::boot::Handoff,
    ) -> bool,
>;

/// The engine's share of one running loop's state, kept between passes.
///
/// Serving keeps its own buffers; these are the pass's. The events are
/// drained every pass; a pass that leaves them behind would hand the next
/// Step an old slot.
pub struct Live {
    pub events: Vec<Option<Event>>,
    pub runlists: crate::gpu::runlist::Runlists,
    /// Class binding and initial hardware-preemption policy, separate from live runlist facts.
    pub schedule_table: crate::engine::policy::schedule::Table,
    /// The owner's object for decisions that span Instances.
    pub(crate) owner: Box<OwnerPolicy>,
    candidates: Vec<Candidate<&'static mut Instance<'static>>>,
    post_cursor: u64,
    schedule: Option<crate::gpu::runlist::Runlists>,
    activation: Option<ActivationTurn>,
    pub(crate) handoff: super::boot::Handoff,
}

impl Live {
    /// Bootstrap storage; the serving owner grows it from Image demand.
    pub fn new(activation: Option<ActivationTurn>) -> Self {
        Self {
            events: vec![None; EVENTS],
            runlists: crate::gpu::runlist::Runlists::empty(),
            schedule_table: crate::engine::policy::schedule::Table::configured(),
            owner: Box::default(),
            activation,
            handoff: super::boot::Handoff::Idle,
            candidates: Vec::new(),
            post_cursor: 0,
            schedule: None,
        }
    }
    /// Cancel the previous pass's unpublished plan when priority changes.
    /// Disabling priority also demotes any previously elevated compute lists.
    pub(crate) fn set_priority(&mut self, enabled: bool) {
        if self.schedule_table.priority == enabled { return; }
        self.schedule_table.priority = enabled;
        self.schedule = (!enabled).then(|| self.runlists.with_priority(|_| Priority::Low))
            .filter(|plan| *plan != self.runlists);
    }
    /// Run activation, or publish budgets at an admission/Step boundary.
    pub(crate) fn activation_turn(&mut self, now: u64, budgets_only: bool) -> bool {
        match self.activation.as_mut() {
            Some(turn) => turn(
                now,
                &mut self.runlists,
                &self.schedule_table,
                if budgets_only || self.handoff.blocks() { None } else { self.schedule.take() },
                budgets_only,
                &mut self.handoff,
            ),
            None => {
                self.handoff = super::boot::Handoff::Unavailable;
                false
            }
        }
    }
    /// The events this pass published, in the order it published them.
    pub fn published(&self, pass: &Pass) -> &[Option<Event>] {
        &self.events[..pass.events]
    }
}

// One control owner stages updates and reads their receipts between passes.
// Ticket 0 is the boot object. A second POST supersedes any untried object.
use core::sync::atomic::{AtomicPtr, AtomicU64, Ordering};
static INSTALLED: AtomicPtr<(u64, OwnerPolicy)> = AtomicPtr::new(core::ptr::null_mut());
static REQUESTED: AtomicU64 = AtomicU64::new(0);
static ACTIVE: AtomicU64 = AtomicU64::new(0);
static REJECTED: AtomicU64 = AtomicU64::new(0);
static ROLLED_BACK: AtomicU64 = AtomicU64::new(0);

pub(crate) fn rolled_back() -> u64 {
    ROLLED_BACK.load(Ordering::Acquire)
}

/// Consume only the next unissued ticket so a delayed conditional POST
/// cannot arrive after recovery and publish an unjournalled replacement.
pub(crate) fn cancel_next(next: u64) -> bool {
    let (ticket, _, _, state) = install_status();
    if state == "staged" || ticket.checked_add(1) != Some(next) { return false; }
    REQUESTED.store(next, Ordering::Release);
    ROLLED_BACK.store(next, Ordering::Release);
    true
}

impl Live {
    /// Only the serving owner may call this between passes. Cancel either
    /// staging location, or restore the retained scheduler after activation.
    pub(crate) fn rollback_owner(&mut self, expected: u64) -> bool {
        let (ticket, _, _, state) = install_status();
        if ticket != expected || expected == 0 { return false; }
        match state {
            "staged" => {
                let next = INSTALLED.swap(core::ptr::null_mut(), Ordering::AcqRel);
                if !next.is_null() { drop(unsafe { Box::from_raw(next) }); }
                // A newer upload may have superseded another untried object.
                self.owner.cancel_trial();
            }
            "active" => {
                let Some(previous) = self.owner.restore() else { return false };
                self.schedule = None;
                ACTIVE.store(previous, Ordering::Release);
            }
            _ => return false,
        }
        ROLLED_BACK.store(expected, Ordering::Release);
        true
    }
}

/// A pending control-port object has not yet been handed to the scheduler.
pub(crate) fn install_waiting() -> bool {
    !INSTALLED.load(Ordering::Acquire).is_null()
}

/// Stage a trial for the next nonempty schedule. No Flight holds this table.
pub fn install(object: OwnerPolicy) -> u64 {
    let ticket = REQUESTED.fetch_add(1, Ordering::Relaxed) + 1;
    let previous = INSTALLED.swap(Box::into_raw(Box::new((ticket, object))), Ordering::AcqRel);
    if !previous.is_null() {
        drop(unsafe { Box::from_raw(previous) });
    }
    ticket
}

/// Record the result only once the hook has answered for actual contenders.
pub(crate) fn finish_install(ticket: u64, accepted: bool) {
    if ticket != 0 {
        let receipt = if accepted { &ACTIVE } else { &REJECTED };
        receipt.store(ticket, Ordering::Release);
    }
}

/// Latest owner-object request, active ticket, last failed trial and latest state.
pub(crate) fn install_status() -> (u64, u64, u64, &'static str) {
    let ticket = REQUESTED.load(Ordering::Acquire);
    let active = ACTIVE.load(Ordering::Acquire);
    let rejected = REJECTED.load(Ordering::Acquire);
    let state = if ticket == active { "active" } else if ticket == rejected { "rejected" }
        else if ticket == rolled_back() { "rolled_back" } else { "staged" };
    (ticket, active, rejected, state)
}

/// One pass over every registered Instance: post what can be posted, poll
/// what is in flight, and publish the events it advanced.
///
/// The server calls this between its own accept and its own drain; the engine
/// neither knows nor asks what drives it. Returns how much the pass advanced,
/// or the error that stopped it.
///
/// # Safety
/// Called from the booting core only, after the registry is populated. Every
/// Instance it visits is the same `'static` registry entry the C entry points
/// hand out, so no borrow outlives the pass.
pub unsafe fn pass_once(live: &mut Live, now: u64) -> core::result::Result<Pass, (crate::Error, Pass)> {
    // Startup and later Image activation share this turn with every Ready
    // Instance. Never interpret activation progress as a model event.
    if live.handoff.blocks() {
        if live.handoff != super::boot::Handoff::Failed { live.activation_turn(now, false); }
        return Ok(Pass::default());
    }
    let activation = live.activation_turn(now, false);
    let next = INSTALLED.swap(core::ptr::null_mut(), core::sync::atomic::Ordering::AcqRel);
    if !next.is_null() {
        let (ticket, object) = *unsafe { Box::from_raw(next) };
        live.owner.stage(ticket, object);
    }
    live.candidates.extend(crate::engine::owner::registry::entries().filter_map(|(info, metadata, instance)| {
        let instance = instance?;
        Some(Candidate {
            id: info.id,
            class: metadata.class,
            state: instance.state(),
            channel: crate::step::Gpu::channel(&instance.engine),
            in_flight: 0,
            dispatch: false,
            step_ns: 0,
            observed: 0,
            deadlines: (None, None),
            instance,
        })
    }));
    let result = pass(
        &mut live.candidates,
        &mut live.events,
        &live.runlists,
        &live.schedule_table,
        &mut live.owner,
        &mut live.post_cursor,
        now,
    );
    live.candidates.clear();
    unsafe { crate::platform::objects::with_memory(|memory| memory.act_for(0)) };
    let done = match &result { Ok(pass) | Err((_, pass)) => pass };
    if done.completed > 0 || done.events > 0 { live.activation_turn(now, true); }
    let mut result = result.map_err(|(error, mut pass)| {
        pass.activation = activation;
        (error, pass)
    })?;
    result.activation = activation;
    // A busy GPU may have refused a prior demotion. Retry from acknowledged
    // hardware facts until all compute lists actually report Low.
    live.schedule = result.schedule.or_else(|| {
        (!live.schedule_table.priority).then(|| live.runlists.with_priority(|_| Priority::Low))
            .filter(|plan| *plan != live.runlists)
    });
    Ok(result)
}
