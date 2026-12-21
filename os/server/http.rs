// SPDX-License-Identifier: MIT
//! HTTP framing for the owner loop: request head, body length, keep-alive.
//!
//! The owner reads bytes from the polled NIC and hands them here; this module
//! decides when a head is complete, what route it names, and how many body
//! bytes to expect. It allocates nothing and reads no clock: the owner owns
//! storage and time, so a parse is a pure function of (bytes, capacity).
use core::fmt::{self, Write};

/// The shared response buffer for JSON, HTTP heads and chunk sizes.
pub(crate) struct Buffer<'a> {
    pub bytes: &'a mut [u8],
    pub used: usize,
}

impl Write for Buffer<'_> {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        let end = self.used + text.len();
        self.bytes.get_mut(self.used..end).ok_or(fmt::Error)?
            .copy_from_slice(text.as_bytes());
        self.used = end;
        Ok(())
    }
}

/// A request head longer than this is rejected rather than grown.
pub const HEAD_BYTES: usize = 16 << 10;
/// The largest body `/generate` accepts. Context limits belong to the Image.
/// Includes a full 262,144-token Request as JSON IDs or binary wire words.
pub const BODY_BYTES: usize = 4 << 20;

/// How a lifecycle route named its Instance: the registry's number, or a
/// model name the connection carries.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Name {
    Id(u64),
    Key,
    /// No Instance was named: the one a single-model boot created.
    First,
}

/// What a lifecycle route asks of its Instance.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Verb {
    Park,
    Activate,
    State,
    /// Hide cached prefixes from new Requests; existing readers retain ownership.
    PrefixFlush,
    /// Request a Move of one saved, unleased RAM prefix onto its bound medium.
    PrefixSpill,
    /// Activate a parked Instance, or create one from an Image by name.
    Load,
    /// Quiesce, retire and release the registry entry.
    Unload,
}

/// The route a request line names. Anything the owner does not serve is
/// `Unknown`, which it answers 404 to. Unsupported methods carry `Allow`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Route {
    /// `POST /generate` and `POST /generate/<instance>`; carries the ordinal.
    Generate(u64),
    /// OpenAI completions; true selects chat messages.
    OpenAi(bool),
    Models,
    Model,
    /// `OPTIONS /v1/*`: the browser CORS preflight.
    Preflight,
    Health,
    Ready,
    Metrics,
    /// POST requests a quiescent GPU handoff, GET and HEAD observe it.
    GpuHandoff(bool),
    /// `GET /modelos/control/native-images`: the catalogue's Image list.
    NativeImages,
    /// `GET /modelos/control/stats`: the Instance snapshot every scene
    /// reads before it names an Instance to unload, load or address.
    ControlStats,
    /// Discover or submit a single tuning patch on the serving owner.
    Tuning { instance: Option<u64>, write: bool },
    /// Existing Instance lifecycle: command acceptance is not completion.
    Lifecycle(Verb, Name),
    /// Create a new Instance from the first or explicitly selected Image source;
    /// an explicit class is queued with creation before a channel is assigned.
    Copy {
        source: Option<u64>,
        class: Option<crate::engine::policy::schedule::Class>,
        vram_share: Option<u64>,
    },
    /// Inspect a previously accepted creation, never drive it from HTTP.
    LoadOperation(u64),
    /// `GET /modelos_stats`.
    Stats,
    /// `POST /modelos/control/policy/<instance>/<name>`: select the policy this Instance runs,
    /// answering the name and the placement table it now holds.
    /// Original Image Programs for one forward/backward/optimizer update.
    Train(u64),
    Training(u64),
    CancelTraining(u64),
    PolicyStatus(u64),
    PolicyRollback { instance: u64, expected: u64 },
    PolicyCancel { instance: u64, next: u64 },
    PolicyObject {
        instance: u64,
        expected: Option<u64>,
    },
    Policy {
        instance: u64,
        policy: crate::engine::Policy,
    },
    /// Stage a cross-Instance scheduler or read the latest trial result.
    OwnerObject(Option<u64>),
    OwnerRollback(u64),
    OwnerCancel(u64),
    OwnerObjectStatus,
    /// Intent for newly assigned channels; a retained binding keeps affinity.
    Class {
        instance: u64,
        class: Option<crate::engine::policy::schedule::Class>,
    },
    /// The existing placement share table, in bytes; zero removes the cap.
    VramShare {
        instance: u64,
        bytes: Option<u64>,
    },
    /// `POST /flush_cache`: the SGLang dialect's cache reset, which the harness posts before
    /// every measured batch.
    FlushCache,
    /// `GET /server_info`: the harness reads `internal_states` from it and fails when the
    /// request itself fails.
    ServerInfo,
    /// Anything else: the owner answers 404.
    Unknown,
    MethodNotAllowed(&'static str),
}

/// What one pass over a connection's buffered bytes concluded.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Progress<'a> {
    /// More bytes are needed; the connection keeps reading.
    Pending,
    /// A complete head was parsed. `used` bytes belong to it, so the owner can
    /// keep a pipelined request that followed it.
    Complete {
        route: Route,
        used: usize,
        body: usize,
        name: &'a [u8],
        deadline_ms: Option<u64>,
        token_interval_ms: Option<u64>,
        trace_id: Option<u64>,
        head_only: bool,
        close: bool,
        /// The client sent `Expect: 100-continue` and waits for it before the body.
        expect: bool,
    },
    /// The head is malformed, or too long to complete.
    Invalid,
}

/// The headers one head may carry. Real clients send a handful; a head with
/// more than this is refused, the way one longer than `HEAD_BYTES` is.
const HEADERS: usize = 64;

/// Parse one decimal ordinal, as `/generate/<instance>` carries it.
pub fn ordinal(text: &[u8]) -> Option<u64> {
    let (value, used) = atoi::FromRadix10Checked::from_radix_10_checked(text);
    (used == text.len() && !text.is_empty()).then_some(value?)
}

/// A lifecycle path's Instance: the registry's ordinal, or a model name.
fn lifecycle(rest: &str) -> Option<Name> {
    if let Some(id) = ordinal(rest.as_bytes()).filter(|id| *id != 0) {
        return Some(Name::Id(id));
    }
    let bytes = rest.as_bytes();
    // Digits that are not an ordinal are not a model name either:
    // `park/0` names no Instance, which the owner answers 404 to.
    if bytes.is_empty()
        || bytes.len() > crate::server::stage::NAMED_BYTES
        || bytes.iter().all(u8::is_ascii_digit)
        || bytes.contains(&b'/')
    {
        return None;
    }
    Some(Name::Key)
}

fn instance_id(text: &str) -> Option<u64> {
    ordinal(text.as_bytes()).filter(|id| *id != 0)
}

impl Route {
    /// Browser clients read the `/v1/*` API cross-origin.
    pub fn cors(self) -> bool {
        matches!(self, Route::OpenAi(_) | Route::Models | Route::Model | Route::Preflight)
    }
}

fn route_of(method: &str, path: &str) -> Option<Route> {
    use Route::*;
    if method == "OPTIONS" && path.starts_with("/v1/") { return Some(Preflight); }
    let (route, allow) = if let Some(control) = path.strip_prefix("/modelos/control/") {
        let (verb, operand) = control.split_once('/').map_or((control, None), |(v, p)| (v, Some(p)));
        match (verb, operand) {
            ("gpu-handoff", None) => (GpuHandoff(method == "POST"), "GET, HEAD, POST"),
            ("native-images", None) => (NativeImages, "GET, HEAD"),
            ("stats", None) => (ControlStats, "GET, HEAD"),
            ("tuning", id) => (Tuning {
                instance: match id { Some(id) => Some(instance_id(id)?), None => None },
                write: method == "POST",
            }, "GET, HEAD, POST"),
            ("loads", Some(id)) => (LoadOperation(instance_id(id)?), "GET, HEAD"),
            ("state", Some(name)) => (Lifecycle(Verb::State, lifecycle(name)?), "GET, HEAD"),
            ("class" | "vram-share", Some(operand)) => {
                let (id, value) = operand.split_once('/').map_or((operand, None), |(id, v)| (id, Some(v)));
                let instance = instance_id(id)?;
                let route = if verb == "class" {
                    Class { instance, class: match value { Some(v) => Some(crate::engine::policy::schedule::Class::named(v)?), None => None } }
                } else {
                    VramShare { instance, bytes: match value { Some(v) => Some(ordinal(v.as_bytes())?), None => None } }
                };
                (route, if value.is_some() { "POST" } else { "GET, HEAD" })
            }
            ("copies", Some(operand)) => {
                let rest = operand.strip_prefix("post")?;
                if rest.is_empty() { (Copy { source: None, class: None, vram_share: None }, "POST") }
                else {
                    let mut parts = rest.strip_prefix('/')?.splitn(3, '/');
                    let first = parts.next()?;
                    let class = parts.next();
                    (Copy {
                        source: if class.is_some() && first == "class" { None } else { Some(instance_id(first)?) },
                        class: match class { Some(v) => Some(crate::engine::policy::schedule::Class::named(v)?), None => None },
                        vram_share: match parts.next() { Some(v) => Some(ordinal(v.as_bytes())?), None => None },
                    }, "POST")
                }
            }
            ("training", Some(id)) => {
                let id = instance_id(id)?;
                (match method { "POST" => Train(id), "DELETE" => CancelTraining(id), _ => Training(id) }, "GET, HEAD, POST, DELETE")
            }
            ("policy-object", Some(args)) if args.contains('/') => {
                let (id, expected) = args.split_once('/')?;
                (PolicyObject { instance: instance_id(id)?, expected: Some(instance_id(expected)?) }, "POST")
            }
            ("policy-object", Some(id)) => {
                let instance = instance_id(id)?;
                (if method == "POST" { PolicyObject { instance, expected: None } } else { PolicyStatus(instance) }, "GET, HEAD, POST")
            }
            ("policy-cancel", Some(args)) => {
                let (id, next) = args.split_once('/')?;
                (PolicyCancel { instance: instance_id(id)?, next: instance_id(next)? }, "POST")
            }
            ("policy-rollback", Some(args)) => {
                let (id, expected) = args.split_once('/')?;
                (PolicyRollback { instance: instance_id(id)?, expected: instance_id(expected)? }, "POST")
            }
            ("policy", Some(operand)) => {
                let (id, name) = operand.split_once('/')?;
                (Policy { instance: instance_id(id)?, policy: crate::engine::Policy::named(name.as_bytes())? }, "POST")
            }
            ("owner-cancel", Some(next)) => (OwnerCancel(instance_id(next)?), "POST"),
            ("owner-rollback", Some(ticket)) => (OwnerRollback(instance_id(ticket)?), "POST"),
            ("owner-object", Some(ticket)) => (OwnerObject(Some(ordinal(ticket.as_bytes())?)), "POST"),
            ("owner-object", None) => (
                if method == "POST" { OwnerObject(None) } else { OwnerObjectStatus }, "GET, HEAD, POST",
            ),
            ("park" | "activate" | "prefix-flush" | "load" | "unload" | "prefix-spill", operand) => {
                let verb = match verb {
                    "park" => Verb::Park, "activate" => Verb::Activate, "prefix-flush" => Verb::PrefixFlush,
                    "load" => Verb::Load, "unload" => Verb::Unload, _ => Verb::PrefixSpill,
                };
                let name = match operand {
                    Some(name) => lifecycle(name)?,
                    None if matches!(verb, Verb::Park | Verb::Load | Verb::Unload) => Name::First,
                    _ => return None,
                };
                (Lifecycle(verb, name), "POST")
            }
            _ => return Some(Unknown),
        }
    } else {
        match path {
            "/generate" => (Generate(0), "POST"),
            "/v1/completions" => (OpenAi(false), "POST"),
            "/v1/chat/completions" => (OpenAi(true), "POST"),
            "/v1/models" => (Models, "GET, HEAD"),
            "/healthz" => (Health, "GET, HEAD"),
            "/readyz" => (Ready, "GET, HEAD"),
            "/metrics" => (Metrics, "GET, HEAD"),
            "/flush_cache" => (FlushCache, "POST"),
            "/modelos_stats" => (Stats, "GET, HEAD"),
            "/server_info" => (ServerInfo, "GET, HEAD"),
            path if path.starts_with("/v1/models/") => {
                let name = &path[b"/v1/models/".len()..];
                if name.is_empty() || name.len() > 3 * crate::server::stage::NAMED_BYTES { return Some(Unknown); }
                (Model, "GET, HEAD")
            }
            path => match path.strip_prefix("/generate/") {
                Some(id) => (Generate(ordinal(id.as_bytes())?), "POST"),
                None => return Some(Unknown),
            },
        }
    };
    Some(if allow.split(", ").any(|m| m == method) { route } else { MethodNotAllowed(allow) })
}

#[cfg(test)]
pub(crate) fn route(line: &[u8]) -> Route {
    let head_bytes = [line, b"\r\n\r\n"].concat();
    match head(&head_bytes, head_bytes.len(), HEAD_BYTES) {
        Progress::Complete { route, .. } => route,
        _ => Route::Unknown,
    }
}

/// Progress one connection's buffered head. `have` is how many bytes are
/// buffered; `capacity` is the head buffer's size.
pub fn head(bytes: &[u8], have: usize, capacity: usize) -> Progress<'_> {
    let have = have.min(bytes.len());
    let buffered = &bytes[..have];
    let mut headers = [httparse::EMPTY_HEADER; HEADERS];
    let mut request = httparse::Request::new(&mut headers);
    match request.parse(buffered) {
        Ok(httparse::Status::Complete(used)) => {
            if used > capacity { return Progress::Invalid; }
            let (Some(method), Some(path)) = (request.method, request.path) else {
                return Progress::Invalid;
            };
            let path = path.split_once('?').map_or(path, |(path, _)| path);
            let route = route_of(method, path).unwrap_or(Route::Unknown);
            let name = match route {
                Route::Model => path[b"/v1/models/".len()..].as_bytes(),
                Route::Lifecycle(_, Name::Key) => {
                    path.rsplit('/').next().unwrap_or_default().as_bytes()
                }
                _ => &[],
            };
            let (mut body, mut deadline, mut interval, mut trace) = (None, None, None, None);
            let (mut closing, mut keep_alive, mut expect) = (false, false, false);
            for header in request.headers {
                let name = header.name;
                if name.eq_ignore_ascii_case("transfer-encoding") {
                    return Progress::Invalid;
                }
                if name.eq_ignore_ascii_case("expect") {
                    if !header.value.trim_ascii().eq_ignore_ascii_case(b"100-continue") { return Progress::Invalid; }
                    expect = true;
                }
                if name.eq_ignore_ascii_case("connection") {
                    for token in header.value.split(|&b| b == b',') {
                        let token = token.trim_ascii();
                        closing |= token.eq_ignore_ascii_case(b"close");
                        keep_alive |= token.eq_ignore_ascii_case(b"keep-alive");
                    }
                }
                let slot = if name.eq_ignore_ascii_case("content-length") {
                    &mut body
                } else if name.eq_ignore_ascii_case("x-deadline-ms") {
                    &mut deadline
                } else if name.eq_ignore_ascii_case("x-token-interval-ms") {
                    &mut interval
                } else if name.eq_ignore_ascii_case("x-modelos-request-id") {
                    &mut trace
                } else {
                    continue;
                };
                *slot = if slot.is_none() && header.value.len() <= 19 {
                    Some(ordinal(header.value))
                } else {
                    Some(None)
                };
            }
            let body = match body
                .unwrap_or(Some(0))
                .and_then(|n| usize::try_from(n).ok())
            {
                Some(body) => body,
                None => return Progress::Invalid,
            };
            Progress::Complete {
                route,
                used,
                body,
                name,
                deadline_ms: deadline.flatten(),
                token_interval_ms: interval.flatten(),
                trace_id: trace.flatten(),
                head_only: method == "HEAD",
                close: closing || (request.version != Some(1) && !keep_alive),
                expect,
            }
        }
        Ok(httparse::Status::Partial) if have < capacity => Progress::Pending,
        _ => Progress::Invalid,
    }
}

/// The status lines a reply can carry.
pub const OK: &[u8] = b"HTTP/1.1 200 OK\r\n";
pub const METHOD_NOT_ALLOWED: &[u8] = b"HTTP/1.1 405 Method Not Allowed\r\n";
pub const CONTINUE: &[u8] = b"HTTP/1.1 100 Continue\r\n\r\n";
pub const NO_CONTENT: &[u8] = b"HTTP/1.1 204 No Content\r\n";
pub const NOT_FOUND: &[u8] = b"HTTP/1.1 404 Not Found\r\n";
/// A `/generate` whose KV growth no reclaimable memory could back
/// (`serve::reply`).
pub const INSUFFICIENT_STORAGE: &[u8] = b"HTTP/1.1 507 Insufficient Storage\r\n";
/// API limits for body size and admission capacity.
pub const TOO_LARGE: &[u8] = b"HTTP/1.1 413 Content Too Large\r\n";
pub const TOO_MANY: &[u8] = b"HTTP/1.1 429 Too Many Requests\r\n";
pub const UNAVAILABLE: &[u8] = b"HTTP/1.1 503 Service Unavailable\r\n";
pub const BAD_REQUEST: &[u8] = b"HTTP/1.1 400 Bad Request\r\n";

/// A complete response head; no length selects the chunked SSE body.
pub fn response_head(status: &[u8], value: Option<usize>, mime: &str, close: bool, allow: Option<&str>, cors: bool, out: &mut [u8]) -> Option<usize> {
    out.get_mut(..status.len())?.copy_from_slice(status);
    let mut buffer = Buffer { bytes: out, used: status.len() };
    write!(buffer, "Content-Type: {mime}\r\n").ok()?;
    if let Some(value) = value { write!(buffer, "Content-Length: {value}\r\n").ok()?; }
    else { buffer.write_str("Transfer-Encoding: chunked\r\n").ok()?; }
    if status == TOO_MANY || status == UNAVAILABLE { buffer.write_str("Retry-After: 1\r\n").ok()?; }
    if cors { buffer.write_str("Access-Control-Allow-Origin: *\r\n").ok()?; }
    if status == NO_CONTENT {
        buffer.write_str("Access-Control-Allow-Methods: GET, POST, OPTIONS, HEAD\r\nAccess-Control-Allow-Headers: Authorization, *\r\n").ok()?;
    }
    if let Some(allow) = allow { write!(buffer, "Allow: {allow}\r\n").ok()?; }
    write!(buffer, "Connection: {}\r\n\r\n", if close { "close" } else { "keep-alive" }).ok()?;
    Some(buffer.used)
}

/// The terminal SSE event and the HTTP zero chunk.
pub(crate) const SSE_END: &[u8] = b"e\r\ndata: [DONE]\n\n\r\n0\r\n\r\n";

/// Reserved space before a payload for the longest chunk size and CRLF.
pub const CHUNK_HEAD: usize = 2 * core::mem::size_of::<usize>() + 2;

/// Frame the payload already written at `CHUNK_HEAD`, returning its wire span.
pub fn chunk(payload_bytes: usize, out: &mut [u8]) -> Option<core::ops::Range<usize>> {
    let end = CHUNK_HEAD.checked_add(payload_bytes)?.checked_add(2)?;
    out.get_mut(end - 2..end)?.copy_from_slice(b"\r\n");
    let mut text = [0u8; CHUNK_HEAD];
    let mut head = Buffer { bytes: &mut text, used: 0 };
    write!(head, "{payload_bytes:x}\r\n").ok()?;
    let start = CHUNK_HEAD - head.used;
    out[start..CHUNK_HEAD].copy_from_slice(&head.bytes[..head.used]);
    Some(start..end)
}
