// SPDX-License-Identifier: MIT
//! The serving stage around the owner loop: accept, read, admit, stream.
//!
//! Advances the owner's `stage::Connection` storage through HTTP framing,
//! body admission and output over the NIC's sockets.

use crate::engine::{EngineEvent as Event, PortInstance as Instance};
use crate::net::stack;
use crate::server::body::{self, Request};
use crate::server::http::{self, Buffer, Progress};
use crate::server::stage::{Connection, Phase, Refusal};
use crate::{Error, Result};
use alloc::vec::Vec;
use core::fmt::{self, Write};
use core::sync::atomic::{AtomicU64, Ordering};
static ADMITTED: AtomicU64 = AtomicU64::new(0);
static REJECTED: AtomicU64 = AtomicU64::new(0);
static PROMPT_TOKENS: AtomicU64 = AtomicU64::new(0);
static COMPLETION_TOKENS: AtomicU64 = AtomicU64::new(0);
static TTFT_NS: AtomicU64 = AtomicU64::new(0);
static TTFT_COUNT: AtomicU64 = AtomicU64::new(0);

/// Resolve the externally supplied model once, before tokenization or admission.
pub fn openai_target(c: &mut Connection) -> core::result::Result<u64, Refusal> {
    if c.instance != 0 { return Ok(c.instance); }
    let range = body_range(c).ok_or(Refusal::Invalid)?;
    let body: serde_json::Value = serde_json::from_slice(&c.input[range]).map_err(|_| Refusal::Invalid)?;
    let model = body["model"].as_str().filter(|s| !s.trim().is_empty()).ok_or(Refusal::Invalid)?;
    c.streaming = match body.get("stream") {
        None | Some(serde_json::Value::Null) => false,
        Some(value) => value.as_bool().ok_or(Refusal::Invalid)?,
    };
    let chat = matches!(c.route, http::Route::OpenAi(true));
    let prompt = &body["prompt"];
    let prompt = prompt.as_array().filter(|v| v.len() == 1).map_or(prompt, |v| &v[0]);
    if chat != body.get("messages").is_some()
        || (chat && body["messages"].as_array().is_none_or(|v| v.is_empty()))
        || (!chat && prompt.as_str().is_none_or(|s| s.is_empty()))
        || body.get("max_completion_tokens").filter(|v| !v.is_null())
            .or_else(|| body.get("max_tokens").filter(|v| !v.is_null()))
            .is_some_and(|v| v.as_u64().is_none_or(|n| n == 0 || n > u32::MAX as u64))
    {
        return Err(Refusal::Invalid);
    }
    if unsafe { crate::engine::first_instance() }.is_none() { return Err(Refusal::Unavailable); }
    let id = unsafe { crate::engine::owner::registry::id_by_name(model.as_bytes()) }.map_err(|_| Refusal::Model)?;
    let instance = unsafe { crate::engine::owner::registry::get(id) }.map_err(|_| Refusal::Unavailable)?;
    if !matches!(instance.state(), crate::InstanceState::Ready | crate::InstanceState::Retained) {
        return Err(Refusal::Unavailable);
    }
    c.instance = id;
    Ok(id)
}

/// Grow only this request's storage. A refused allocation is retryable;
/// callers have not consumed the socket bytes that need this extra room.
fn input_resize(input: &mut Vec<u8>, bytes: usize) -> bool {
    if bytes > crate::server::stage::INPUT_BYTES
        || bytes > input.len() && input.try_reserve_exact(bytes - input.len()).is_err() {
        return false;
    }
    input.resize(bytes, 0);
    true
}

/// Read into each connection's own buffer and parse a complete head.
/// Returns the number of connections that changed phase.
pub fn read(connections: &mut [Connection], now: u64) -> Result<usize> {
    use crate::server::stage::INPUT_BYTES;
    let mut moved = 0;
    for (index, connection) in connections.iter_mut().enumerate() {
        if !connection.used || !matches!(connection.phase, Phase::Head | Phase::Body) {
            continue;
        }
        let own = &mut connection.input;
        let want = if connection.phase == Phase::Body {
            (connection.length + connection.body).max(connection.have)
        } else if connection.have == own.len() {
            own.len().saturating_mul(2).max(1024).min(INPUT_BYTES)
        } else {
            own.len()
        };
        if !input_resize(own, want) {
            continue;
        }
        // A complete body needs no further read (an empty slice is not EOF).
        if !connection.read_eof && !connection.buffered_head && connection.have < own.len() {
            match unsafe { stack::read(index as u32, &mut own[connection.have..]) } {
                Ok(0) => {
                    connection.read_eof = true;
                    if connection.have == 0 {
                        continue;
                    }
                }
                Ok(n) => {
                    connection.have += n;
                }
                Err(Error::State) => continue,
                Err(_) => {
                    connection.phase = Phase::Lost;
                    moved += 1;
                    continue;
                }
            }
        }
        if connection.phase == Phase::Head {
            connection.buffered_head = false;
            match http::head(&own[..connection.have], connection.have, http::HEAD_BYTES) {
                Progress::Complete {
                    route,
                    body,
                    used,
                    name,
                    deadline_ms,
                    token_interval_ms,
                    trace_id,
                    head_only, close, expect,
                } => {
                    connection.head_only = head_only;
                    connection.close = close;
                    connection.trace_id = trace_id.unwrap_or(0);
                    connection.received_ns = now;
                    connection.length = used;
                    connection.route = route;
                    connection.body = body;
                    connection.request_deadline = deadline_ms.map_or(0, |ms| {
                        now.saturating_add(ms.saturating_mul(1_000_000)).max(1)
                    });
                    connection.token_interval =
                        token_interval_ms.unwrap_or(0).saturating_mul(1_000_000);
                    let named = (|| {
                        let mut bytes = name.iter().copied();
                        let mut written = 0;
                        while let Some(mut byte) = bytes.next() {
                            if route == http::Route::Model && byte == b'%' {
                                let mut decoded = [0];
                                hex::decode_to_slice([bytes.next()?, bytes.next()?], &mut decoded).ok()?;
                                byte = decoded[0];
                            }
                            *connection.name.get_mut(written)? = byte;
                            written += 1;
                        }
                        Some(written)
                    })();
                    connection.named = named.unwrap_or(0);
                    connection.phase = if named.is_none() || body > http::BODY_BYTES {
                        connection.refusal = Some(if named.is_none() { Refusal::Invalid } else { Refusal::TooLarge });
                        connection.read_eof = true;
                        Phase::Adopt
                    } else {
                        let _ = input_resize(own, (used + body).max(connection.have));
                        if expect && connection.have < used + body {
                            send(index, connection, http::CONTINUE);
                        }
                        Phase::Body
                    };
                    moved += 1;
                }
                Progress::Pending if !connection.read_eof => {}
                _ => {
                    connection.read_eof = true;
                    connection.length = connection.have;
                    connection.body = 0;
                    connection.refusal = Some(Refusal::Invalid);
                    connection.phase = Phase::Adopt;
                    moved += 1;
                }
            }
        }
        if connection.read_eof && connection.phase == Phase::Body && connection.have < connection.length + connection.body {
            connection.refusal = Some(Refusal::Invalid);
            connection.phase = Phase::Adopt;
            moved += 1;
        }
    }
    Ok(moved)
}

/// Cancel the Requests of every streaming connection whose peer is gone: it finished or reset
/// the connection (`stack::eof`), or a write to it failed.
pub fn cancel_gone(
    connections: &mut [Connection],
    mut cancel: impl FnMut(u64, u64) -> Result<usize>,
) -> usize {
    let mut cancelled = 0;
    for (index, c) in connections.iter_mut().enumerate() {
        if !c.used || c.cancelled || (c.refusal.is_some() && c.live == 0 && c.text_id == 0) || (c.live == 0 && c.phase != Phase::Head
            && !matches!(c.route, http::Route::Generate(_) | http::Route::OpenAi(_))) { continue; }
        let lost = c.gone || unsafe { stack::eof(index as u32) };
        let stopped = matches!(c.route, http::Route::OpenAi(_)) && c.text_id != 0
            && crate::server::text_binding::event(c.text_id, 20, 0, 0, &mut []).ok().flatten() == Some(1);
        if !lost && !stopped { continue; }
        c.gone |= lost;
        // A prepared suffix owns decoder credits but no engine Requests.
        drop_pending_decoders(c);
        c.length += c.body;
        c.body = 0;
        c.state_tokens = 0;
        c.count = c.admitted_rows;
        if c.live == 0 {
            c.text_id = 0;
            c.phase = Phase::Lost;
            c.cancelled = true;
        } else if cancel(c.instance, c.session).is_ok() {
            c.cancelled = true;
            cancelled += 1;
        }
    }
    cancelled
}

/// Return only unowned connection slots to the original transport.
pub fn retire_connections(
    connections: &mut [Connection],
    mut close: impl FnMut(u32, bool) -> Result<()>,
    mut reclaim: impl FnMut(u32) -> Result<bool>,
) -> usize {
    let mut retired = 0;
    for (index, c) in connections.iter_mut().enumerate() {
        if !c.used || c.live != 0 || c.text_id != 0 {
            continue;
        }
        let lost = c.phase == Phase::Lost;
        if !lost && !c.unsent.is_empty() {
            continue;
        }
        let empty = c.phase == Phase::Head && c.have == 0;
        let released = if lost || (empty && c.read_eof) {
            close(index as u32, lost).is_ok()
        } else if empty && c.served {
            reclaim(index as u32).unwrap_or(false)
        } else {
            false
        };
        if released {
            *c = Connection::EMPTY;
            retired += 1;
        }
    }
    retired
}

/// Complete declared body within the buffered HTTP request.
pub fn body_range(connection: &Connection) -> Option<core::ops::Range<usize>> {
    if !connection.used
        || !matches!(connection.phase, Phase::Body | Phase::Adopt | Phase::Stream)
        || (connection.phase == Phase::Stream && connection.admitted_rows >= connection.count)
        || connection.length == 0
    {
        return None;
    }
    let end = connection.length.checked_add(connection.body)?;
    (end <= connection.have).then_some(connection.length..end)
}

/// Admit a complete body, retaining any suffix that awaits capacity.
pub fn admit_body(
    owner: (u64, &mut Instance<'_>),
    now: u64,
    connection: &mut Connection,
    scratch_words: &mut [u32],
) -> Result<(usize, usize)> {
    let (identity, instance) = owner;
    connection.instance = identity;
    let admission = (|| -> Result<(usize, Option<Error>, u64)> {
        let mut storage: [Request<'_>; 128] = [Request {
            id: 0,
            budget: 0,
            sampling: crate::engine::Sampling::GREEDY,
            prompt: &[],
        }; body::MAX_REQUESTS];
        let range = body_range(connection).ok_or(Error::State)?;
        let slice = &connection.input[range.clone()];
        let count_words = if connection.phase == Phase::Body
            && slice.iter().copied().find(|b| !b.is_ascii_whitespace()) == Some(b'{')
        {
            // Tokenize once, retaining the encoded wire across admission retries.
            if crate::server::text_binding::available() == 0 {
                return Err(Error::Capacity);
            }
            let capacity = scratch_words.len().min((crate::server::stage::INPUT_BYTES - range.start) / 4);
            connection.text_id = crate::server::text_binding::open(
                slice, &mut scratch_words[..capacity], instance.image().key() as usize,
            )?;
            let bytes = 16 + scratch_words[2] as usize;
            let end = range.start + bytes;
            let required = end + (connection.have - range.end);
            let input = &mut connection.input;
            if required > input.len() {
                input.try_reserve_exact(required - input.len())?;
                input.resize(required, 0);
            }
            input.copy_within(range.end..connection.have, end);
            for (raw, word) in input[range.start..end].as_chunks_mut::<4>().0.iter_mut().zip(scratch_words.iter()) {
                *raw = word.to_le_bytes();
            }
            connection.body = bytes;
            connection.have = required;
            bytes / 4
        } else {
            let count = slice.len() / 4;
            if slice.len() % 4 != 0 || count > scratch_words.len() {
                return Err(Error::Capacity);
            }
            for (word, bytes) in scratch_words.iter_mut().zip(slice.as_chunks::<4>().0) {
                *word = u32::from_le_bytes(*bytes);
            }
            count
        };
        let first = connection.phase == Phase::Body;
        let pending = body::decode(
            &scratch_words[..count_words],
            (!first).then_some((connection.count - connection.admitted_rows) as usize),
            &mut storage,
        )?;
        if first {
            connection.count = pending.len() as u32;
            connection.length += body::HEADER_WORDS * 4;
            connection.body -= body::HEADER_WORDS * 4;
            connection.phase = Phase::Adopt;
        }
        let deadline = (connection.request_deadline != 0).then_some(connection.request_deadline);
        let interval = (connection.token_interval != 0).then_some(connection.token_interval);
        let queue = instance.queue();
        let mut admitted = 0;
        let mut refused = None;
        for row in pending {
            match crate::engine::owner_loop::admit_with_sampling(
                instance,
                connection.session,
                row.id,
                row.prompt,
                row.budget,
                &queue,
                now,
                deadline,
                interval,
                row.sampling,
            ) {
                Ok(handle) => {
                    crate::log::defer_note(
                        b"ROLE_REQUEST_ADMITTED session=",
                        &[
                            (b"", connection.session),
                            (b" request=", u64::from(row.id)),
                            (b" handle=", u64::from(handle.slot)),
                            (b" prompt=", row.prompt.len() as u64),
                            (b" output=", u64::from(row.budget)),
                            (b" now_ns=", now),
                            (b" received_ns=", connection.received_ns),
                            (b" trace_id=", connection.trace_id),
                            (b" instance=", identity),
                            (b" admitted_ns=", crate::platform::envelope::now_ns()),
                            (b" image_layout=", instance.image().key()),
                        ],
                    );
                    admitted += 1;
                    PROMPT_TOKENS.fetch_add(row.prompt.len() as u64, Ordering::Relaxed);
                }
                Err(error) => {
                    refused = Some(error);
                    break;
                }
            }
        }
        let consumed = pending[..admitted].iter().map(|row| (body::REQUEST_WORDS + row.prompt.len()) * 4).sum::<usize>();
        connection.length += consumed;
        connection.body -= consumed;
        connection.state_tokens = pending[admitted..].iter().fold(0u32, |sum, row| {
            sum.saturating_add((row.prompt.len() as u32).saturating_add(row.budget))
        });
        let refused_demand = pending
            .get(admitted)
            .map_or(0, |row| row.prompt.len() as u64 + u64::from(row.budget));
        Ok((admitted, refused, refused_demand))
    })();
    if admission.is_err() && connection.phase == Phase::Body && connection.text_id != 0 {
        // Every row of the prepared wire holds a decoder slot, not only the first.
        let mut at = 4;
        for _ in 0..scratch_words[3] {
            crate::server::text_binding::drop(scratch_words[at]);
            at += body::REQUEST_WORDS + scratch_words[at + 1] as usize;
        }
        connection.text_id = 0;
    }
    let (admitted, refused, refused_demand) = admission?;
    if refused.is_some_and(|error| !matches!(error, Error::Capacity | Error::State)) {
        connection.state_tokens = 0;
    }
    if admitted == 0 && connection.admitted_rows == 0 {
        if refused == Some(Error::Invalid) {
            let ceiling = instance.state_ceiling();
            connection.refusal = Some(if refused_demand > ceiling {
                crate::server::stage::Refusal::Context {
                    tokens: refused_demand,
                    ceiling,
                }
            } else {
                Refusal::Invalid
            });
        }
    }
    ADMITTED.fetch_add(admitted as u64, Ordering::Relaxed);
    if admitted == 0 && connection.admitted_rows == 0
        && matches!(connection.route, http::Route::OpenAi(_)) && connection.refusal.is_none()
    {
        // A full slot table drains while rows are live, so the request keeps waiting.
        connection.refusal = refused.and_then(|error| match error {
            Error::Capacity if instance.accounting().live != 0 => None,
            Error::Capacity => Some(Refusal::Busy),
            _ => Some(Refusal::Unavailable),
        });
    }
    connection.live += admitted as u32;
    connection.admitted_rows += admitted as u32;
    if admitted != 0 {
        connection.phase = Phase::Stream;
    }
    Ok((admitted, usize::from(refused.is_some())))
}

/// Release the retained suffix's decoders without touching admitted rows.
fn drop_pending_decoders(connection: &Connection) {
    if connection.text_id == 0 { return; }
    let mut at = connection.length;
    for _ in connection.admitted_rows..connection.count {
        let id = u32::from_le_bytes(connection.input[at..at + 4].try_into().unwrap());
        let tokens = u32::from_le_bytes(connection.input[at + 4..at + 8].try_into().unwrap());
        crate::server::text_binding::drop(id);
        at += (body::REQUEST_WORDS + tokens as usize) * 4;
    }
}

fn lose_reply(connection: &mut Connection) {
    connection.phase = Phase::Lost;
    connection.unsent.clear();
    if connection.live == 0 {
        drop_pending_decoders(connection);
        connection.text_id = 0;
    }
}

/// Accept every connection the transport has, each with a fresh session.
pub fn accept(connections: &mut [Connection], session: u64) -> usize {
    let mut accepted = 0;
    while let Some(index) = unsafe { stack::accept() } {
        // The transport index names the socket used by read/write. Accept
        // order may differ from slot order, including after a socket closes.
        let Some(conn) = connections.get_mut(index as usize) else {
            break;
        };
        *conn = Connection::EMPTY;
        conn.used = true;
        conn.phase = Phase::Head;
        conn.session = session.wrapping_add(accepted as u64);
        accepted += 1;
    }
    accepted
}

/// The most bytes one connection may owe its transport: as many as it may receive
/// (`http::BODY_BYTES`).
pub const UNSENT_BYTES: usize = crate::server::http::BODY_BYTES;

/// Hand `bytes` to the transport behind whatever this connection still owes it (`owed`).
fn send(index: usize, connection: &mut Connection, bytes: &[u8]) -> usize {
    let owed = &mut connection.unsent;
    if connection.gone {
        return 0;
    }
    let mut taken = 0;
    if owed.is_empty() {
        match unsafe { stack::write(index as u32, bytes) } {
            Ok(n) => taken = n.min(bytes.len()),
            // The peer is gone: `cancel_gone` stops its Requests, and the
            // other connections still stream.
            Err(_) => {
                connection.gone = true;
                return 0;
            }
        }
    }
    let rest = &bytes[taken..];
    if rest.is_empty() {
        return taken;
    }
    let pending = owed.len() - connection.send_at;
    if pending.saturating_add(rest.len()) > UNSENT_BYTES {
        connection.gone = true;
        owed.clear();
        return taken;
    }
    // Reclaim transmitted bytes only when appending would grow storage or
    // retain more than the queue limit, rather than shifting on every write.
    if connection.send_at != 0
        && owed.len() + rest.len() > owed.capacity().min(UNSENT_BYTES)
    {
        owed.copy_within(connection.send_at.., 0);
        owed.truncate(pending);
        connection.send_at = 0;
    }
    if owed.try_reserve(rest.len()).is_err() {
        connection.gone = true;
        owed.clear();
        return taken;
    }
    owed.extend_from_slice(rest);
    taken
}

/// Send what this connection still owes from earlier passes, oldest byte
/// first, as far as the transport takes it. A gone peer's bytes are dropped.
fn send_owed(index: usize, connection: &mut Connection) -> usize {
    let owed = &mut connection.unsent;
    if owed.is_empty() {
        return 0;
    }
    let taken = if connection.gone { 0 } else {
        match unsafe { stack::write(index as u32, &owed[connection.send_at..]) } {
            Ok(n) if n <= owed.len() - connection.send_at => n,
            _ => { connection.gone = true; 0 }
        }
    };
    connection.send_at += taken;
    if connection.gone || connection.send_at == owed.len() {
        owed.clear();
        connection.send_at = 0;
    }
    taken
}

pub fn drain(
    now: u64,
    connections: &mut [Connection],
    events: &[Option<Event>],
    output: &mut Vec<u8>,
    mut release: impl FnMut(u64, &Event) -> Result<()>,
    mut decode: impl FnMut(u32, u32, u32, u32, &mut [u8]) -> Result<Option<usize>>,
    mut drop_decoder: impl FnMut(u32),
) -> Result<usize> {
    let mut written = 0;
    for (index, connection) in connections.iter_mut().enumerate() {
        if !connection.used || !matches!(connection.phase, Phase::Stream | Phase::Response) {
            continue;
        }
        written += send_owed(index, connection);
        if connection.phase != Phase::Stream {
            continue;
        }
        if !connection.head_sent && connection.streaming {
            let mut head = [0; 256];
            let n = http::response_head(http::OK, None, "text/event-stream", connection.close, None, connection.route.cors(), &mut head).ok_or(Error::Capacity)?;
            written += send(index, connection, &head[..n]);
            connection.head_sent = true;
        }
        for event in events.iter().flatten() {
            if event.session != connection.session
                || connection.terminal_rows[..connection.ended as usize]
                    .iter()
                    .flatten()
                    .any(|row| row.handle == event.handle)
            {
                continue;
            }
            if !event.cancelled {
                COMPLETION_TOKENS.fetch_add(1, Ordering::Relaxed);
                if event.sequence == 1 {
                    TTFT_NS.fetch_add(now.saturating_sub(connection.received_ns), Ordering::Relaxed);
                    TTFT_COUNT.fetch_add(1, Ordering::Relaxed);
                }
            }
            let last = event.terminal && connection.ended + 1 >= connection.count.max(1);
            if !connection.gone {
                let framed = (|| -> Result<_> {
                    let mut frame = http::CHUNK_HEAD..http::CHUNK_HEAD;
                    if connection.text_id != 0 {
                        // The decoder knows the output budget: its final token already
                        // returns the completed frame. Cancellation consumes no token.
                        let op = if event.cancelled { 17 }
                            else if event.terminal && matches!(connection.route, http::Route::OpenAi(_)) { 22 }
                            else { 16 };
                        let mut render = op;
                        loop {
                            let room = output.len() - http::CHUNK_HEAD - 2 - http::SSE_END.len();
                            let Some(bytes) = decode(
                                event.request, render, event.sequence,
                                if event.cancelled { 1 } else { event.token }, &mut output[http::CHUNK_HEAD..http::CHUNK_HEAD + room],
                            )? else { break; };
                            let required = http::CHUNK_HEAD + bytes + 2 + http::SSE_END.len();
                            if required > output.len() {
                                output.try_reserve(required - output.len())?;
                                output.resize(required, 0);
                            }
                            if bytes <= room {
                                if bytes != 0 {
                                    if connection.streaming {
                                        frame = http::chunk(bytes, output).ok_or(Error::Capacity)?;
                                    } else {
                                        let mut head = [0; 256];
                                        let n = http::response_head(http::OK, Some(bytes), "application/json", connection.close, None, connection.route.cors(), &mut head).ok_or(Error::Capacity)?;
                                        written += send(index, connection, &head[..n]);
                                        frame = http::CHUNK_HEAD..http::CHUNK_HEAD + bytes;
                                        connection.head_sent = true;
                                    }
                                }
                                break;
                            }
                            render = if matches!(op, 16 | 22) { 18 } else { 19 };
                        }
                    }
                    // A missing decoder still closes the body's final terminal.
                    if last && connection.streaming {
                        output.get_mut(frame.end..frame.end + http::SSE_END.len()).ok_or(Error::Capacity)?
                            .copy_from_slice(http::SSE_END);
                        frame.end += http::SSE_END.len();
                    }
                    Ok(frame)
                })();
                match framed {
                    Ok(frame) if !frame.is_empty() => {
                        written += send(index, connection, &output[frame]);
                    }
                    Ok(_) => {}
                    Err(_) => {
                        connection.gone = true;
                        connection.unsent.clear();
                    }
                }
            }
            // A terminal row is recorded whatever its frame did, so its
            // Request always releases.
            if event.terminal {
                connection.terminal_rows[connection.ended as usize] = Some(*event);
                connection.ended += 1;
                if last {
                    connection.phase = Phase::Response;
                }
            }
        }
    }
    if written == 0 && connections.iter().all(|c| c.released == c.ended) {
        return Ok(0);
    }
    let framed_ns = crate::platform::envelope::now_ns();
    unsafe { stack::poll(now) }?;
    let flushed_ns = crate::platform::envelope::now_ns();
    // The owner already acknowledged the token publication.
    for connection in connections.iter_mut() {
        if !connection.used || (!connection.gone && !connection.unsent.is_empty()) {
            continue;
        }
        for event in connection.terminal_rows
            [connection.released as usize..connection.ended as usize]
            .iter()
            .flatten()
        {
            crate::log::defer_note(b"ROLE_REPLY_FLUSHED session=", &[
                (b"", event.session), (b" request=", u64::from(event.request)),
                (b" framed_ns=", framed_ns), (b" flushed_ns=", flushed_ns),
            ]);
            release(connection.instance, event)?;
            connection.released += 1;
            connection.live = connection.live.saturating_sub(1);
            // Each row owns one decoder. The first row ID may already have
            // been reused elsewhere by the time this body's last row ends.
            if connection.text_id != 0 {
                drop_decoder(event.request);
            }
        }
        if connection.live == 0 && connection.ended != 0 && connection.count == connection.ended {
            let gone = connection.gone;
            connection.served = true;
            connection.restart();
            if gone {
                connection.phase = Phase::Lost;
            }
        }
    }
    Ok(written)
}

#[cfg(test)]
#[path = "serve_tests.rs"]
mod tests;

fn write_management(
    json: &mut Buffer<'_>,
    instance: u64,
    state: u64,
    live: u64,
    error: Option<Error>,
) -> fmt::Result {
    write!(json, "{{\"accepted\":{},\"instance\":{instance},\"state\":{state},\"live\":{live},\"error\":{}}}",
        error.is_none(), error.map_or(0, |error| error as u32))
}

fn write_operation(
    json: &mut Buffer<'_>,
    outcome: Result<crate::engine::LoadOperation>,
) -> fmt::Result {
    match outcome {
        Ok(op) => {
            write!(json, "{{\"operation\":{},\"source\":{},\"instance\":{},\"state\":\"{}\",\"status\":{},\"class\":\"{}\",\"vram_share\":",
                op.operation, op.source, op.instance, op.state.name(), op.status, op.class.name())?;
            if let Some(bytes) = op.vram_share {
                write!(json, "{bytes}")?;
            } else {
                json.write_str("null")?;
            }
            json.write_str("}")
        }
        Err(error) => write!(
            json,
            "{{\"accepted\":false,\"state\":\"failed\",\"status\":{}}}",
            error as u32
        ),
    }
}

fn write_control(json: &mut Buffer<'_>, connection: &Connection, active: usize) -> fmt::Result {
    write_live_control(json, connection, active, None)
}

fn write_live_control(
    json: &mut Buffer<'_>, connection: &Connection, active: usize, live: Option<&mut crate::engine::Live>,
) -> fmt::Result {
    use crate::engine::{self, Management};
    use http::{Name, Route, Verb};
    let route = connection.route;
    let name = &connection.name[..connection.named];
    match route {
        Route::Copy { source, class, vram_share } => {
            write_operation(json, engine::post_image_copy(source, class, vram_share))
        }
        Route::LoadOperation(id) => write_operation(json, engine::load_operation(id)),
        Route::Lifecycle(verb, selector) => {
            let id = match selector {
                Name::Id(id) => Some(id),
                Name::Key => unsafe { engine::owner::registry::id_by_name(name) }.ok(),
                Name::First => unsafe { engine::first_instance() },
            };
            if verb == Verb::Load
                && id.is_none_or(|id| unsafe { engine::owner::registry::get(id) }.is_err())
            {
                return write_operation(
                    json,
                    engine::load_image(match selector {
                        Name::First => engine::ImageSelect::First,
                        Name::Id(key) => engine::ImageSelect::Key(key),
                        Name::Key => engine::ImageSelect::Name(name),
                    }),
                );
            }
            let Some(id) = id else {
                return write_management(json, 0, 0, 0, Some(Error::Invalid));
            };
            let error = match verb {
                Verb::Unload => unsafe { engine::stop_for(id) }.err(),
                Verb::PrefixSpill => unsafe { engine::owner::registry::get(id) }
                    .and_then(|instance| {
                        if instance.state() != crate::InstanceState::Ready
                            || instance.accounting().live != 0
                        {
                            return Err(Error::State);
                        }
                        instance.engine.prefix.request_spill()
                    })
                    .err(),
                _ => {
                    let management = match verb {
                        Verb::Park => Management::Park,
                        Verb::Activate | Verb::Load => Management::Activate,
                        Verb::State => Management::State,
                        _ => Management::FlushPrefix,
                    };
                    match engine::manage(id, management) {
                        Ok(info) => return write_management(json, info.id, info.state, info.live, None),
                        Err(error) => Some(error),
                    }
                }
            };
            let info = unsafe { engine::owner::registry::get(id) }.ok();
            write_management(
                json,
                id,
                info.as_ref().map_or(
                    if verb == Verb::Unload && error.is_some() { 4 } else { 0 },
                    |info| info.state() as u64,
                ),
                if verb == Verb::Unload && error.is_none() { 0 }
                else { info.map_or(0, |info| info.accounting().live) },
                error,
            )
        }
        Route::FlushCache => {
            write_management(json, 0, 0, 0, unsafe { engine::flush_all_prefixes() }.err())
        }
        Route::Train(id) | Route::Training(id) | Route::CancelTraining(id) => {
            let outcome: Result<_> = (|| unsafe {
                if matches!(route, Route::Train(_)) {
                    let body = &connection.input[connection.length..connection.length + connection.body];
                    engine::training::submit(id, body)?;
                }
                let instance = engine::owner::registry::get(id)?;
                let (active, status, updates) = if instance.engine.training_active() {
                    let status = instance.engine.training_status(matches!(route, Route::CancelTraining(_)))?;
                    if status == engine::Status::Cancelled && !instance.engine.training_active() {
                        instance.reset(b"ROLE_TRAINING_RESET image=", Error::Engine);
                    }
                    (instance.engine.training_active(), status, 0)
                } else {
                    let (status, updates) = instance.engine.training_result.ok_or(Error::State)?;
                    (false, status, updates)
                };
                let failed = !active && status != engine::Status::Complete;
                let status = match status {
                    engine::Status::Ready => "ready", engine::Status::Running => "running",
                    engine::Status::Draining => "draining", engine::Status::Complete => "complete",
                    engine::Status::Cancelled => "cancelled", engine::Status::Failed(_) => "failed",
                };
                Ok((active, updates, failed, status))
            })();
            match outcome {
                Ok((active, updates, failed, status)) => write!(json,
                    "{{\"accepted\":true,\"active\":{active},\"fenced_updates\":{updates},\"failed\":{failed},\"status\":\"{status}\"}}"),
                Err(error) => write!(json, "{{\"accepted\":false,\"error\":{}}}", error as u32),
            }
        }
        Route::Tuning { instance, write } => {
            let body = write.then(|| &connection.input[connection.length..connection.length + connection.body]);
            unsafe { crate::tuning::control(json, instance, body, live) }
        }
        Route::PolicyStatus(instance) | Route::PolicyRollback { instance, .. } | Route::PolicyCancel { instance, .. } => {
            let result = unsafe { engine::owner::registry::get(instance) }.and_then(|live| {
                if let Route::PolicyRollback { expected, .. } = route {
                    live.rollback_policy(expected)?;
                } else if let Route::PolicyCancel { next, .. } = route {
                    live.updates.cancel_next(next)?;
                }
                Ok(&live.updates)
            });
            match result {
                Ok(u) => write!(json, concat!(
                    r#"{{"accepted":true,"latest":{},"active":{},"previous":{},"queued":{},"superseded":{},"#,
                    r#""failed":{},"rolled_back":{},"migrated":{},"can_rollback":{}}}"#),
                    u.latest, u.active, u.previous, u.queued, u.superseded, u.failed, u.rolled_back, u.migrated, u.can_rollback()),
                Err(error) => write!(json, r#"{{"accepted":false,"error":{}}}"#, error as u32),
            }
        }
        Route::PolicyObject { instance, expected } => {
            if let Some(ticket) = expected {
                let current = unsafe { engine::owner::registry::get(instance) };
                if !current.is_ok_and(|i| i.updates.latest == ticket && i.updates.queued == 0 && !i.updates.can_rollback()) {
                    return write!(json, r#"{{"accepted":false,"error":{}}}"#, Error::State as u32);
                }
            }
            let body = &connection.input[connection.length..connection.length + connection.body];
            let result = unsafe { engine::attach_policy(instance, body) };
            let update = unsafe { engine::owner::registry::get(instance) }.map_or(0, |live| live.updates.latest);
            match result {
                Ok((bytes, version, placement, installed)) => write!(json, concat!(
                    r#"{{"accepted":true,"installed":{},"instance":{},"bytes":{},"version":{},"#,
                    r#""placement":{{"lru":{},"pcie_num":{}}},"update":{},"error":0}}"#),
                    installed, instance, bytes, version, placement.lru != 0, placement.pcie_num, update),
                Err(error) => write!(json, r#"{{"accepted":false,"error":{},"update":{update}}}"#, error as u32),
            }
        }
        Route::Class { instance, .. } | Route::VramShare { instance, .. } => {
            let applies = if matches!(route, Route::Class { .. }) { "new-channel" } else { "placement" };
            let result: Result<_> = (|| unsafe {
                let (metadata, owner) = crate::tuning::target(instance)?;
                let channel = owner.engine.channel();
                match route {
                    Route::Class { class: Some(class), .. } => crate::tuning::assign(metadata, class, None, None),
                    Route::VramShare { bytes: Some(bytes), .. } => {
                        let class = metadata.class;
                        crate::tuning::assign(metadata, class, Some(bytes), None);
                    }
                    _ => {}
                }
                Ok((metadata.class, metadata.vram_share, channel))
            })();
            match result {
                Ok((class, share, channel)) => write!(json, "{{\"accepted\":true,\"instance\":{instance},\"class\":\"{}\",\"vram_share\":{share},\"channel\":{channel},\"applies\":\"{applies}\",\"error\":0}}", class.name()),
                Err(error) => write!(json, "{{\"accepted\":false,\"instance\":{instance},\"class\":null,\"vram_share\":null,\"channel\":-1,\"applies\":\"{applies}\",\"error\":{}}}", error as u32),
            }
        }
        Route::Policy { instance, policy } => {
            let (result, policy, placement) = match unsafe { engine::owner::registry::get(instance) } {
                Ok(instance) => {
                    let result = crate::tuning::select(instance, policy, policy.placement());
                    let policy = instance.policy;
                    (result, policy, instance.policy_table())
                }
                Err(error) => (Err(error), policy, engine::policy::abi::Placement::NONE),
            };
            write!(json, "{{\"accepted\":{},\"instance\":{instance},\"policy\":\"{}\",\"placement\":{{\"lru\":{},\"pcie_num\":{}}},\"error\":{}}}",
                result.is_ok(), policy.name().to_str().unwrap_or("unknown"), placement.lru != 0,
                placement.pcie_num, result.err().map_or(0, |error| error as u32))
        }
        Route::OwnerObjectStatus | Route::OwnerRollback(_) | Route::OwnerCancel(_) => {
            let mut live = live;
            let accepted = match route {
                Route::OwnerCancel(next) => live.as_ref().is_some_and(|l| l.owner.previous().is_none())
                    && engine::owner_loop::cancel_next(next),
                Route::OwnerRollback(ticket) => live.as_deref_mut().is_some_and(|l| l.rollback_owner(ticket)),
                _ => true,
            };
            let (ticket, active, rejected, state) = engine::owner_loop::install_status();
            let rolled_back = engine::owner_loop::rolled_back();
            write!(json, r#"{{"accepted":{accepted},"ticket":{ticket},"state":"{state}","active":{active},"rejected":{rejected},"rolled_back":{rolled_back},"previous":"#)?;
            match live.and_then(|l| l.owner.previous()) {
                Some(previous) => write!(json, "{previous}}}"),
                None => json.write_str("null}"),
            }
        }
        Route::OwnerObject(expected) => {
            let body = &connection.input[connection.length..connection.length + connection.body];
            let (ticket, active, _, state) = engine::owner_loop::install_status();
            if ticket == u64::MAX || expected.is_some_and(|value| value != ticket
                || state == "staged" || live.as_ref().is_none_or(|l| l.owner.previous().is_some())) {
                return write!(json, r#"{{"accepted":false,"error":{}}}"#, Error::State as u32);
            }
            match engine::policy::loaded::OwnerPolicy::new(body) {
                Ok(object) => {
                    let bytes = object.bytes();
                    let ticket = engine::owner_loop::install(object);
                    write!(json, "{{\"accepted\":true,\"bytes\":{bytes},\"version\":{},\"error\":0,\"state\":\"staged\",\"ticket\":{ticket},\"active\":{active}}}", engine::policy::abi::VERSION)
                }
                Err(error) => write!(json, "{{\"accepted\":false,\"error\":{},\"state\":\"rejected\",\"active\":{active}}}", error as u32),
            }
        }
        Route::NativeImages => {
            json.write_str("{\"native_sources\":[")?;
            for (i, row) in engine::sources().enumerate() {
                if i != 0 {
                    json.write_char(',')?;
                }
                write!(
                    json,
                    "{{\"source\":{},\"slot\":{},\"device\":{},\"bytes\":{}}}",
                    row.slot + 1,
                    row.slot,
                    row.device,
                    row.bytes
                )?;
            }
            json.write_str("]}")
        }
        Route::ControlStats => {
            json.write_str("{\"models\":[")?;
            for (index, (info, _, instance)) in unsafe { engine::owner::registry::entries() }.enumerate() {
                if index != 0 {
                    json.write_char(',')?;
                }
                let state = instance.as_ref().map_or("failed", |instance| instance.state().name());
                let name = instance.and_then(|instance| core::str::from_utf8(instance.image().name()).ok())
                    .unwrap_or("unknown");
                let id = if info.copy { alloc::format!("native-copy-{}", info.id) } else { name.into() };
                write!(json, "{{\"id\":{},\"instance\":{},\"state\":\"{state}\",\"image\":{},\"live\":{}}}",
                    serde_json::to_string(&id).map_err(|_| fmt::Error)?, info.id, info.image, info.live)?;
            }
            json.write_str("]}")
        }
        Route::Health | Route::Ready => json.write_str("{}"),
        Route::Metrics => {
            let cycles = crate::platform::processor::owner_cycles();
            // Extend the owner's fixed-width PMU counter over successive scrapes.
            static mut CYCLES: (u64, u64) = (0, 0);
            let cycles = cycles.map(|(value, mask)| unsafe {
                let state = &mut *core::ptr::addr_of_mut!(CYCLES);
                state.1 = state.1.saturating_add(value.wrapping_sub(state.0) & mask);
                state.0 = value;
                state.1
            });
            let mut states = [0u64; 9];
            let mut live = 0;
            for (info, _, _) in unsafe { engine::owner::registry::entries() } {
                states[info.state as usize] += 1;
                live += info.live;
            }
            let (vram_free, ram_free) = unsafe { crate::platform::objects::free_bytes() };
            for (name, kind, help, value) in [
                ("cpu_cycles_total", "counter", "Owner CPU cycles extended between scrapes.", cycles),
                ("interrupts_total", "counter", "External interrupts observed by the owner.", crate::platform::processor::execution_counts().1),
                ("active_connections", "gauge", "Currently accepted HTTP connections, including this scrape.", Some(active as u64)),
                ("active_requests", "gauge", "Engine requests holding a reservation.", Some(live)),
                ("requests_admitted_total", "counter", "Engine rows successfully admitted through HTTP.", Some(ADMITTED.load(Ordering::Relaxed))),
                ("requests_rejected_total", "counter", "HTTP responses with a 4xx or 5xx status.", Some(REJECTED.load(Ordering::Relaxed))),
                ("prompt_tokens_total", "counter", "Prompt tokens of admitted engine rows.", Some(PROMPT_TOKENS.load(Ordering::Relaxed))),
                ("completion_tokens_total", "counter", "Completion tokens delivered to HTTP connections.", Some(COMPLETION_TOKENS.load(Ordering::Relaxed))),
                ("ttft_seconds_count", "counter", "Rows whose first token reached an HTTP connection.", Some(TTFT_COUNT.load(Ordering::Relaxed))),
                ("vram_free_bytes", "gauge", "Free bytes in the VRAM tier of the object table.", Some(vram_free)),
                ("ram_free_bytes", "gauge", "Free bytes in the RAM tier of the object table.", Some(ram_free)),
            ] {
                write!(json, "# HELP modelos_{name} {help}\n# TYPE modelos_{name} {kind}\nmodelos_{name} ")?;
                if let Some(value) = value { writeln!(json, "{value}")?; } else { json.write_str("NaN\n")?; }
            }
            writeln!(json, "# HELP modelos_ttft_seconds_sum Seconds from request head to first token.\n# TYPE modelos_ttft_seconds_sum counter\nmodelos_ttft_seconds_sum {}.{:09}", TTFT_NS.load(Ordering::Relaxed) / 1_000_000_000, TTFT_NS.load(Ordering::Relaxed) % 1_000_000_000)?;
            json.write_str("# HELP modelos_instances Registered instances by owner state.\n# TYPE modelos_instances gauge\n")?;
            for (state, count) in ["unloaded", "ready", "quiescing", "drained", "failed", "retained", "restoring", "parking", "activating"].into_iter().zip(states) {
                writeln!(json, "modelos_instances{{state=\"{state}\"}} {count}")?;
            }
            Ok(())
        }
        Route::Models | Route::Model => {
            let list = route == Route::Models;
            if list { json.write_str("{\"object\":\"list\",\"data\":[")?; }
            for (index, (info, _, instance)) in unsafe { engine::owner::registry::entries() }
                .filter(|(info, _, i)| i.is_some() && (list || info.id == connection.instance)).enumerate() {
                if index != 0 { json.write_char(',')?; }
                let id = if info.copy { alloc::format!("native-copy-{}", info.id) }
                    else { core::str::from_utf8(instance.unwrap().image().name()).unwrap_or("unknown").into() };
                write!(json, "{{\"id\":{},\"object\":\"model\",\"created\":0,\"owned_by\":\"modelos\"}}", serde_json::to_string(&id).map_err(|_| fmt::Error)?)?;
            }
            if list { json.write_str("]}") } else { Ok(()) }
        }
        Route::ServerInfo => json.write_str("{\"internal_states\":[]}"),
        Route::Stats => {
            let cycles = crate::platform::processor::owner_cycles();
            let (threads, interrupts) = crate::platform::processor::execution_counts();
            #[cfg(all(feature = "kernel", target_os = "none"))]
            unsafe { crate::log::ring::flush() };
            for (prefix, value) in [
                ("{\"cpu_cycles\":", cycles.map(|(value, _)| value)),
                (",\"cpu_cycle_mask\":", cycles.map(|(_, mask)| mask)),
                (",\"threads\":", threads.map(u64::from)), (",\"interrupts\":", interrupts),
            ] {
                json.write_str(prefix)?;
                if let Some(value) = value { write!(json, "{value}")?; } else { json.write_str("null")?; }
            }
            json.write_str("}")
        }
        _ => json.write_str("{\"control_plane\":true}"),
    }
}

/// Frame and send one control or refusal response per connection.
pub fn reply(connections: &mut [Connection], out: &mut [u8]) -> Result<usize> {
    reply_with_handoff(connections, out, None)
}

pub(crate) fn reply_with_handoff(
    connections: &mut [Connection], out: &mut [u8], handoff: Option<&mut crate::engine::boot::Handoff>,
) -> Result<usize> {
    reply_inner(connections, out, handoff, None)
}

/// The live scheduler mapping is borrowed for a control turn only.
#[cfg(any(test, feature = "kernel"))]
pub(crate) fn reply_with_engine(
    connections: &mut [Connection], out: &mut [u8], live: &mut crate::engine::Live,
) -> Result<usize> {
    reply_inner(connections, out, None, Some(live))
}

fn reply_inner(
    connections: &mut [Connection], out: &mut [u8], mut standalone: Option<&mut crate::engine::boot::Handoff>,
    mut live: Option<&mut crate::engine::Live>,
) -> Result<usize> {
    use crate::engine::boot::Handoff;
    let mut moved = 0;
    let active = connections.iter().filter(|c| c.used).count();
    for (index, c) in connections.iter_mut().enumerate() {
        let mut handoff = live.as_deref_mut().map(|engine| &mut engine.handoff).or_else(|| standalone.as_deref_mut());
        if c.used && c.phase == Phase::Body && c.unsent.is_empty()
            && c.have >= c.length.saturating_add(c.body)
            && handoff.as_deref().is_some_and(|h| h.blocks())
            && !matches!(c.route, http::Route::GpuHandoff(_) | http::Route::Health)
        {
            c.phase = Phase::Adopt;
            c.refusal = Some(Refusal::Unavailable);
        }
        let control = c.phase == Phase::Body
            && !matches!(c.route, http::Route::Generate(_) | http::Route::OpenAi(_))
            && c.have >= c.length.saturating_add(c.body);
        let refusal = (c.phase == Phase::Adopt).then_some(c.refusal).flatten();
        if !c.used || (!control && refusal.is_none()) {
            continue;
        }
        if c.unsent.is_empty() {
            let refusal = if control && c.route == http::Route::Model {
                c.instance = unsafe { crate::engine::owner::registry::id_by_name(&c.name[..c.named]) }.unwrap_or(0);
                refusal.or_else(|| (c.instance == 0).then_some(Refusal::Model))
            } else { refusal };
            let refusal = refusal.or_else(|| (control && c.route == http::Route::Ready && !unsafe { crate::engine::owner::registry::entries() }
                .any(|(_, _, i)| i.is_some_and(|i| i.state() == crate::InstanceState::Ready))).then_some(Refusal::Unavailable));
            let mut json = Buffer {
                bytes: out,
                used: 0,
            };
            let instance = c.instance;
            let (status, written) = match refusal {
                Some(Refusal::KvState { tokens }) if !matches!(c.route, http::Route::OpenAi(_) | http::Route::Model) => (
                    http::INSUFFICIENT_STORAGE,
                    write!(&mut json, "{{\"error\":\"kv_state_refused\",\"instance\":{instance},\"state_tokens\":{tokens}}}"),
                ),
                Some(Refusal::Context { tokens, ceiling }) if !matches!(c.route, http::Route::OpenAi(_) | http::Route::Model) => (
                    http::BAD_REQUEST,
                    write!(&mut json, "{{\"error\":\"context_exceeded\",\"instance\":{instance},\"state_tokens\":{tokens},\"max_state_tokens\":{ceiling}}}"),
                ),
                Some(Refusal::TooLarge) if matches!(c.route, http::Route::Generate(_)) => (http::TOO_LARGE, json.write_str("{\"error\":\"request_too_large\"}")),
                Some(refusal) => {
                    let (status, kind, code, message) = match refusal {
                        Refusal::Busy | Refusal::KvState { .. } => (http::TOO_MANY, "rate_limit_error", "capacity_exceeded", "Request capacity is exhausted"),
                        Refusal::Unavailable => (http::UNAVAILABLE, "server_error", "model_unavailable", if c.route == http::Route::Ready { "No model is ready" } else { "Model is unavailable" }),
                        Refusal::Model => (http::NOT_FOUND, "invalid_request_error", "model_not_found", "Unknown model"),
                        Refusal::Context { .. } => (http::BAD_REQUEST, "invalid_request_error", "context_length_exceeded", "Prompt and requested completion exceed the model context length"),
                        Refusal::TooLarge => (http::TOO_LARGE, "invalid_request_error", "request_too_large", "Request body exceeds the 4 MiB limit"),
                        Refusal::Invalid => (http::BAD_REQUEST, "invalid_request_error", "invalid_request", "Malformed request or unsupported parameters"),
                    };
                    (status, write!(json, "{{\"error\":{{\"message\":\"{message}\",\"type\":\"{kind}\",\"param\":null,\"code\":\"{code}\"}}}}"))
                }
                None if matches!(c.route, http::Route::GpuHandoff(_)) => {
                    let submit = c.route == http::Route::GpuHandoff(true);
                    let mut status = http::OK;
                    if submit {
                        match handoff.as_deref_mut() {
                            Some(h) if !h.blocks() => *h = Handoff::Requested,
                            _ => status = http::UNAVAILABLE,
                        }
                    }
                    let state = match handoff.as_deref().copied().unwrap_or(Handoff::Unavailable) {
                        Handoff::Idle => "idle", Handoff::Requested => "queued", Handoff::Running => "running",
                        Handoff::Complete => "complete", Handoff::Busy => "busy",
                        Handoff::Unavailable => "unavailable", Handoff::Failed => "failed",
                    };
                    (status, write!(json, "{{\"gpu_handoff\":\"{state}\"}}"))
                }
                None if c.route == http::Route::Preflight => (http::NO_CONTENT, Ok(())),
                None if matches!(c.route, http::Route::MethodNotAllowed(_)) => (http::METHOD_NOT_ALLOWED,
                    json.write_str("{\"error\":{\"message\":\"Method not allowed\",\"type\":\"invalid_request_error\",\"param\":null,\"code\":\"method_not_allowed\"}}")),
                None if c.route != http::Route::Unknown => (http::OK, match live.as_deref_mut() {
                    Some(engine) => write_live_control(&mut json, c, active, Some(engine)),
                    None => write_control(&mut json, c, active),
                }),
                None => (http::NOT_FOUND, json.write_str("{\"error\":{\"message\":\"Unknown route\",\"type\":\"invalid_request_error\",\"param\":null,\"code\":\"not_found\"}}")),
            };
            let mut head = [0; 320];
            let mime = if status == http::OK && c.route == http::Route::Metrics { "text/plain; version=0.0.4; charset=utf-8" } else { "application/json" };
            let allow = if let http::Route::MethodNotAllowed(allow) = c.route { Some(allow) } else { None };
            c.close |= c.read_eof;
            let count = http::response_head(status, Some(json.used), mime, c.close, allow, c.route.cors(), &mut head).ok_or(Error::Capacity)?;
            if written.is_err() || c.unsent.try_reserve(count + json.used).is_err() {
                lose_reply(c);
                return Err(Error::Capacity);
            }
            if status[9] == b'4' || status[9] == b'5' { REJECTED.fetch_add(1, Ordering::Relaxed); }
            c.unsent.extend_from_slice(&head[..count]);
            if !c.head_only { c.unsent.extend_from_slice(&json.bytes[..json.used]); }
        }
        let count = send_owed(index, c);
        if c.gone {
            lose_reply(c);
            continue;
        }
        if c.unsent.is_empty() {
            drop_pending_decoders(c);
            c.served = true;
            if c.have < c.length.saturating_add(c.body) {
                c.length = c.have;
                c.body = 0;
                c.read_eof = true;
            }
            c.restart();
        }
        moved += usize::from(count != 0);
    }
    Ok(moved)
}
