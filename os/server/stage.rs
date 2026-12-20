// SPDX-License-Identifier: MIT
//! The owner loop's serving stage: accept, read, admit, then frame what a
//! pass produced. It lives with the server it drives, not with the engine,
//! so the engine owns the work and this owns the wire.
//!
//! The transport is the NIC in the kernel build; the lib tests
//! `server::serve` through their own. One serving pass, so a boot and a test
//! run the same code.
use crate::server::http::Route;
use alloc::{vec, vec::Vec};

/// Connection lifecycle position; each variant names the step in flight.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Phase {
    /// Reading request bytes; the head may not be complete yet.
    Head,
    /// The head is complete and the body is being read.
    Body,
    /// The encoded wire awaits an admission slot.
    Adopt = 4,
    /// Admitted; the Step streams events on this connection.
    Stream,
    /// A terminal event is written and the connection may serve again.
    Response,
    /// The peer is gone or was refused.
    Lost,
}

/// Owner-private connection state. Storage lives in the owner, not here.
pub struct Connection {
    pub used: bool,
    pub served: bool,
    pub phase: Phase,
    pub session: u64,
    /// Deadline from X-Deadline-Ms on the owner clock, or zero.
    pub request_deadline: u64,
    pub trace_id: u64,
    pub received_ns: u64,
    /// The request's own token interval in ns, from its
    /// `X-Token-Interval-Ms`. Zero means the request carries no interval.
    pub token_interval: u64,
    /// Instance the route named; 0 is the default Image.
    pub instance: u64,
    /// The SSE head for THIS request has been written.
    pub head_sent: bool,
    pub streaming: bool,
    pub head_only: bool,
    pub close: bool,
    /// Bytes of head buffered, and of body.
    pub have: usize,
    /// Retained next-request bytes that have not reached HTTP framing yet.
    pub buffered_head: bool,
    /// Header end while reading, then the first unadmitted wire byte.
    pub length: usize,
    /// The route of the head currently being served.
    pub route: Route,
    /// A lifecycle verb that named its Instance by model name rather than by number
    /// (`/modelos/control/park/<name>`), which the scene writes.
    pub named: usize,
    pub name: [u8; NAMED_BYTES],
    /// Body extent: received bytes, then only the unadmitted encoded suffix.
    pub body: usize,
    /// Prompt plus output reservation in this retained encoded body.
    pub state_tokens: u32,
    /// Requests in this body, and those still to finish.
    pub count: u32,
    pub live: u32,
    /// Prefix of this body already admitted; a refused suffix retains its wire.
    pub admitted_rows: u32,
    pub ended: u32,
    pub released: u32,
    /// No further input: peer EOF, a framing refusal, or a completed close response.
    pub read_eof: bool,
    /// The peer finished or reset this connection while it streamed: nothing more is written to
    /// it, and `cancelled` once its Requests were asked to stop (`serve::cancel_gone`).
    pub gone: bool,
    pub cancelled: bool,
    /// Nonzero while this JSON body owns text decoders. Each Event.request
    /// names its own row decoder; this first ID is only the adoption marker.
    pub text_id: u32,
    /// Terminal events stay here through transport flush and Request release.
    pub terminal_rows: [Option<crate::Event>; crate::server::body::MAX_REQUESTS],
    /// A socket owns its original buffered request bytes, including any following request.
    pub input: Vec<u8>,
    /// Framed output retained until the transport accepts the whole queue.
    pub unsent: Vec<u8>,
    /// Prefix already accepted by the transport; retained until the queue drains.
    pub send_at: usize,
    /// Why its Instance refused this request for good: it is answered with
    /// an explicit error (`serve::reply`) and never admitted.
    pub refusal: Option<Refusal>,
}

/// Why a waiting `/generate` is answered with an explicit error instead of
/// waiting (`serve::reply`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// No reclaimable memory could back the KV growth it waits for
    /// (`end_refused`): 507 Insufficient Storage.
    KvState { tokens: u32 },
    /// Its own prompt and output take more tokens than the most its
    /// Instance can hold (`Instance::state_ceiling`): 400, context exceeded.
    Context {
        tokens: u64,
        ceiling: u64,
    },
    /// Its Instance refused it for good for another reason
    /// (`Error::Invalid`): 400.
    Invalid,
    TooLarge,
    Busy,
    Unavailable,
    Model,
}

impl Connection {
    #[cfg(any(test, feature = "kernel"))]
    pub(crate) fn drained(&self) -> bool {
        !self.used || (self.unsent.is_empty() && self.live == 0 && self.text_id == 0
            && (self.phase == Phase::Lost || (self.phase == Phase::Head && self.have == 0)))
    }

    /// Reservation still waiting for admission on this retained wire.
    pub fn pending_state_tokens(&self) -> Option<u64> {
        (self.used && ((self.phase == Phase::Adopt && self.live == 0)
            || (self.phase == Phase::Stream && self.admitted_rows < self.count)))
            .then_some(u64::from(self.state_tokens))
    }
    /// An unused connection, in the head phase with nothing buffered.
    pub const EMPTY: Self = Self {
        used: false,
        served: false,
        phase: Phase::Head,
        session: 0,
        request_deadline: 0,
        trace_id: 0, received_ns: 0,
        token_interval: 0,
        instance: 0,
        head_sent: false,
        streaming: true,
        head_only: false,
        close: false,
        have: 0,
        buffered_head: false,
        length: 0,
        route: Route::Unknown,
        named: 0,
        name: [0; NAMED_BYTES],
        body: 0,
        state_tokens: 0,
        count: 0,
        live: 0,
        admitted_rows: 0,
        ended: 0,
        released: 0,
        read_eof: false,
        gone: false,
        cancelled: false,
        text_id: 0,
        terminal_rows: [None; crate::server::body::MAX_REQUESTS],
        input: Vec::new(),
        unsent: Vec::new(),
        send_at: 0,
        refusal: None,
    };
    /// Retire the request, retaining both buffers and the next request's bytes.
    pub fn restart(&mut self) {
        let end = self.length + self.body;
        if self.close { self.have = end; self.read_eof = true; }
        self.input.copy_within(end..self.have, 0);
        *self = Self {
            session: self.session,
            read_eof: self.read_eof,
            used: true,
            served: self.served,
            have: self.have.saturating_sub(end),
            buffered_head: self.have > end,
            input: core::mem::take(&mut self.input),
            unsent: core::mem::take(&mut self.unsent),
            ..Self::EMPTY
        };
    }
}

/// The longest model name a control path may carry. The catalogue's longest is
/// 27 bytes; the registry's field is 256.
pub const NAMED_BYTES: usize = 64;
/// Connections the owner keeps open; sized from the Image's batch at start.
pub const MIN_CONNECTIONS: usize = 32;
/// The most connections the owner grows to under open-loop pressure.
/// Empty slots reserve table entries only, without input payload storage.
pub const MAX_CONNECTIONS: usize = 1024;

/// The buffers the serving stage keeps between passes.
pub struct Live {
    pub engine: crate::engine::Live,
    /// The connections this stage serves, and the buffers one read admits
    /// from. Growth retains existing sessions and partial input.
    connections: Vec<Connection>,
    /// The body's words, aligned: a body follows a variable-length head, so
    /// it cannot be read as words in place.
    words: Vec<u32>,
    output: Vec<u8>,
    /// Reused admission table for complete bodies and retained waiters.
    rows: Vec<crate::engine::policy::admission::Row>,
    /// The next session number, so two connections never share one.
    session: u64,
}

impl Live {
    /// Bootstrap the sole serving tables. In the role, all allocations use
    /// the existing allocator backed by original ObjectMemory/pinned regions.
    pub fn new(activation: Option<crate::engine::owner_loop::ActivationTurn>) -> Self {
        Self {
            engine: crate::engine::Live::new(activation),
            connections: (0..MIN_CONNECTIONS).map(|_| Connection::EMPTY).collect(),
            words: vec![0; crate::server::http::BODY_BYTES / 4],
            output: vec![0; OUTPUT_BYTES],
            rows: Vec::new(),
            session: 1,
        }
    }
    /// Reserve the connection tables before changing logical sizes.
    pub fn grow(
        &mut self,
        images: impl IntoIterator<Item = (usize, usize)>,
        deferred: u64,
        grow_text: impl FnOnce(usize) -> crate::Result<()>,
        grow_net: impl FnOnce(usize) -> crate::Result<()>,
    ) -> crate::Result<bool> {
        let current = self.connections.len();
        let grown = usize::try_from(deferred).ok().filter(|n| *n != 0)
            .and_then(|n| current.checked_add(n))
            .map_or(current, |n| n.next_power_of_two().min(MAX_CONNECTIONS));
        let (requests, events) = images.into_iter().fold((0, 0), |(r, e), (batch, publications)| {
            (r + batch, e + publications)
        });
        let connections = (requests * 2 + 1).max(MIN_CONNECTIONS).max(current).max(grown);
        let events = events.max(crate::engine::EVENTS).max(self.engine.events.len());
        if connections == self.connections.len() && events == self.engine.events.len() {
            return Ok(false);
        }
        self.connections
            .try_reserve_exact(connections - self.connections.len())?;
        self.engine
            .events
            .try_reserve_exact(events - self.engine.events.len())?;
        grow_text(connections)?;
        grow_net(connections)?;
        self.connections.resize_with(connections, || Connection::EMPTY);
        self.engine.events.resize(events, None);
        Ok(true)
    }
}

/// One turn of the running loop: accept and admit, let the engine post and
/// poll, then write what the pass published.
///
/// Serving comes before the pass, because a Request admitted here may post in
/// it - the C cycle admitted before posting for the same reason. Draining
/// comes last, so a token this pass's fence published leaves in this pass.
/// Returns whether anything moved, so a caller with nothing to do can yield.
///
/// # Safety
/// Called from the booting core only, after the registry is populated.
pub unsafe fn pass_once(live: &mut Live, now: u64) -> bool {
    #[cfg(all(feature = "kernel", not(test)))]
    let served = serve(live, now);
    #[cfg(not(all(feature = "kernel", not(test))))]
    let served = false;
    let pass = crate::engine::pass_once(&mut live.engine, now);
    let done = match &pass { Ok(pass) | Err((_, pass)) => pass };
    #[cfg(all(feature = "kernel", not(test)))]
    {
        let deferred = crate::net::take_deferred_syns();
        if done.activation || deferred != 0 {
            let images = crate::engine::owner::registry::entries()
                .filter_map(|(_, _, instance)| instance)
                .map(|instance| (instance.image().bounds().max_batch, instance.event_capacity()));
            let _ = live.grow(images, deferred, crate::server::text_binding::reserve, |slots| crate::net::grow(slots));
        }
    }
    let events = live.engine.published(done);
    #[cfg(all(feature = "kernel", not(test)))]
    let drained = crate::server::serve::drain(
        now, &mut live.connections, events, &mut live.output,
        |instance, event| {
            if event.cancelled { Ok(()) }
            else { unsafe { crate::engine::owner::registry::get(instance)?.acknowledge(event.session, event.handle, now) } }
        },
        crate::server::text_binding::event, |id| crate::server::text_binding::drop(id),
    ).is_ok_and(|written| written > 0);
    #[cfg(not(all(feature = "kernel", not(test))))]
    let drained = false;
    // Advance diagnostics even between requests, without waiting for UART credit.
    #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
    crate::log::ring::poll_serial();
    matches!(pass, Ok(done) if done.active()) || served || drained
}

/// Each connection retains the original parser's full head/body capacity.
pub const INPUT_BYTES: usize = crate::server::http::HEAD_BYTES + crate::server::http::BODY_BYTES;
/// What the stage buffers for one connection's frames.
pub const OUTPUT_BYTES: usize = 8 << 10;

/// The serving stage: accept, read, admit.
#[cfg(all(feature = "kernel", not(test)))]
fn serve(live: &mut Live, now: u64) -> bool {
    let Live { connections, words, output, session, rows, .. } = live;
    // The device and the stack come up on the first pass, because only then
    // is the object pool ready and the clock known.
    static mut UP: Option<bool> = None;
    static mut READY: bool = false;
    unsafe {
        let up = &mut *core::ptr::addr_of_mut!(UP);
        if up.is_none() {
            let status = crate::net::bring_up(connections.len() as u32, now);
            if status != 0 {
                crate::log::note(b"ROLE_NET_INIT_ERROR", &[(b" code=", (-status) as u64)]);
            }
            *up = Some(status == 0);
        }
        if *up == Some(true) && !*core::ptr::addr_of!(READY) && crate::engine::first_instance().is_some() {
            crate::platform::envelope::write_str(
                c"SERVE_READY port=8000 owner_http=1 polled_tcp=1 core_lock=0 loopback=0 cpl=0 mm=none text_helper=1\n".as_ptr().cast());
            *core::ptr::addr_of_mut!(READY) = true;
        }
    }
    // Poll is a status-only operation. A successful zero must reach accept
    // even when no connection has ever been admitted.
    use crate::engine::boot::Handoff;
    let draining = matches!(live.engine.handoff, Handoff::Draining | Handoff::Drained);
    if draining { live.engine.handoff = Handoff::Draining; }
    if unsafe { crate::net::stack::poll(now) }.is_err() {
        return false;
    }
    let mut moved = 0;
    // Never lose a batch suffix between two live rows. Complete work
    // already held on the wire, including partial control replies.
    let accepted = if draining { 0 } else { crate::server::serve::accept(connections, *session) };
    *session = session.wrapping_add(accepted as u64);
    moved += accepted;
    if let Ok(read) = crate::server::serve::read_buffered(connections, now, draining) {
        moved += read;
    }
    // A client that went away stops its Requests, as vLLM and SGLang abort
    // on a disconnect, so a turn nobody reads frees its slot.
    moved += crate::server::serve::cancel_gone(connections, |instance, session| unsafe {
        crate::engine::owner::registry::get(instance)?.cancel_session(session)
    });
    moved += crate::server::serve::reply_with_handoff(connections, output, Some(&mut live.engine.handoff)).unwrap_or(0);
    if live.engine.handoff.blocks() { return moved != 0; }
    // A growth nothing could make room for ends its largest waiting request.
    moved += end_refused(connections);
    // The SLO table's rows: every complete body whose Instance is resident or parked.
    rows.clear();
    for index in 0..connections.len() {
        if crate::server::serve::body_range(&connections[index]).is_none()
            || connections[index].refusal.is_some()
        {
            continue;
        }
        // The header and the complete declared body are buffered. Pipelined
        // bytes, if any, are outside the exact slice the decoder consumes.
        let id = match connections[index].route {
            // `/generate` with no ordinal serves the first registered
            // Instance, which is the Image the boot built.
            crate::server::http::Route::Generate(ordinal) => {
                if ordinal == 0 {
                    match unsafe { crate::engine::first_instance() } {
                        Some(id) => id,
                        None => continue,
                    }
                } else {
                    ordinal
                }
            }
            crate::server::http::Route::OpenAi(_) => {
                match crate::server::serve::openai_target(&mut connections[index]) {
                    Ok(id) => id,
                    Err(refusal) => {
                        connections[index].refusal = Some(refusal);
                        connections[index].phase = Phase::Adopt;
                        continue;
                    }
                }
            }
            // Not a serving route: no body to admit.
            _ => continue,
        };
        // Safety: the registry is the same `'static` set `pass` borrows, and
        // this borrow ends before `pass` runs.
        let Ok(instance) = (unsafe { crate::engine::owner::registry::get(id) }) else {
            if matches!(connections[index].route, crate::server::http::Route::OpenAi(_)) {
                connections[index].refusal = Some(Refusal::Unavailable);
                connections[index].phase = Phase::Adopt;
            }
            continue;
        };
        let parked = match instance.state() {
            // A transient KV block move closes admission for a few milliseconds.
            crate::InstanceState::Ready if instance.kv_placement => {
                instance.note_waiting_deadline(connections[index].request_deadline);
                continue;
            }
            crate::InstanceState::Ready => false,
            crate::InstanceState::Retained => true,
            crate::InstanceState::Retired
                if matches!(connections[index].route, crate::server::http::Route::OpenAi(_)) =>
            {
                connections[index].refusal = Some(Refusal::Unavailable);
                connections[index].phase = Phase::Adopt;
                continue;
            }
            _ => {
                instance.note_waiting_deadline(connections[index].request_deadline);
                continue;
            }
        };
        let deadline = connections[index].request_deadline;
        rows.push(crate::engine::policy::admission::Row {
            pending: crate::engine::policy::admission::Pending {
                key: index,
                instance: id,
                deadline: (deadline != 0).then_some(deadline),
                parked,
                wake_ns: instance.budget_measured(now).wake_ns,
            },
            decision: crate::engine::policy::admission::Decision::Admit,
            late: false,
        });
    }
    crate::engine::policy::admission::table(now, rows);
    let mut admitted_any = false;
    for row in rows.drain(..) {
        let (index, id) = (row.pending.key, row.pending.instance);
        // Safety: as above; this borrow too ends before `pass` runs.
        let Ok(instance) = (unsafe { crate::engine::owner::registry::get(id) }) else {
            if matches!(connections[index].route, crate::server::http::Route::OpenAi(_)) {
                connections[index].refusal = Some(Refusal::Unavailable);
                connections[index].phase = Phase::Adopt;
            }
            continue;
        };
        // A parked model is activated by this existing request's demand when the table says
        // wake.
        if row.pending.parked
            && row.decision == crate::engine::policy::admission::Decision::Wake
            && instance.state() == crate::InstanceState::Retained
            && instance.activate().is_ok()
        {
            moved += 1;
        }
        if instance.state() != crate::InstanceState::Ready {
            instance.note_waiting_deadline(connections[index].request_deadline);
            continue;
        }
        let before = connections[index].admitted_rows;
        let outcome = crate::server::serve::admit_body(
            (id, instance),
            now,
            &mut connections[index],
            words,
        );
        admitted_any |= connections[index].admitted_rows != before;
        if matches!(connections[index].route, crate::server::http::Route::OpenAi(_))
            && connections[index].admitted_rows == 0 && connections[index].refusal.is_none()
        {
            connections[index].refusal = match outcome {
                Err(crate::Error::Invalid) => Some(Refusal::Invalid),
                Err(crate::Error::Capacity) if instance.accounting().live != 0 => None,
                Err(crate::Error::Capacity) => Some(Refusal::Busy),
                Err(_) => Some(Refusal::Unavailable),
                Ok((0, _)) if instance.accounting().live != 0 => None,
                Ok((0, _)) => Some(Refusal::Busy),
                _ => None,
            };
            if connections[index].refusal.is_some() { connections[index].phase = Phase::Adopt; }
        }
        // Legacy batches retain a refused suffix for a later owner pass.
        if let Ok((admitted, _)) = outcome {
            moved += admitted;
        }
    }
    // All connections have had their admission turn. Publish one current
    // observation, rather than adding the same failed attempt every pass.
    unsafe {
        for instance in crate::engine::owner::registry::entries().filter_map(|(_, _, instance)| instance) {
            instance.pending_state_tokens = 0;
            instance.largest_pending_state_tokens = 0;
        }
        for (connection, tokens) in connections.iter().filter_map(|c| c.pending_state_tokens().map(|tokens| (c, tokens))) {
            if let Ok(instance) = crate::engine::owner::registry::get(connection.instance) {
                instance.pending_state_tokens += tokens;
                instance.largest_pending_state_tokens = instance.largest_pending_state_tokens.max(tokens);
            }
        }
    }
    moved += crate::server::serve::retire_connections(
        connections,
        |index, reset| {
            if reset {
                crate::net::abort(index)
            } else {
                crate::net::close(index)
            }
        },
        crate::net::reclaim_idle,
    );
    if admitted_any { live.engine.activation_turn(now, true); }
    if draining && connections.iter().all(Connection::drained)
        && unsafe { crate::net::stack::replies_drained() }
    {
        live.engine.handoff = Handoff::Drained;
    }
    moved != 0
}

/// End the largest waiting `/generate` of each Instance whose KV growth nothing reclaimable
/// could back (`Instance::take_state_refusal`, from `Retained::grow_room`): it leaves the
/// Instance's pending demand, so the growth retries for the rest, and `serve::reply` answers it
/// with an explicit error instead of leaving it to wait forever.
pub fn end_refused(connections: &mut [Connection]) -> usize {
    let waiting = |c: &Connection| {
        c.phase == Phase::Adopt && c.pending_state_tokens().is_some()
            && c.state_tokens != 0
            && c.refusal.is_none()
    };
    let mut ended = 0;
    for index in 0..connections.len() {
        if !waiting(&connections[index]) {
            continue;
        }
        let id = connections[index].instance;
        // Safety: the registry is the same `'static` set `pass` borrows, and
        // this borrow ends before `pass` runs.
        let Ok(instance) = (unsafe { crate::engine::owner::registry::get(id) }) else {
            continue;
        };
        if instance.take_state_refusal().is_none() {
            continue;
        }
        let largest = (0..connections.len())
            .filter(|&at| waiting(&connections[at]) && connections[at].instance == id)
            .max_by_key(|&at| (connections[at].state_tokens, core::cmp::Reverse(at)));
        let at = largest.unwrap();
        let c = &mut connections[at];
        c.refusal = Some(Refusal::KvState { tokens: c.state_tokens });
        c.state_tokens = 0;
        ended += 1;
    }
    ended
}

#[cfg(test)]
#[path = "stage_tests.rs"]
mod tests;
