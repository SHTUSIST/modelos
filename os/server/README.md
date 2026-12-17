# os/server

## What it is

The HTTP/SSE server inside the Image: connection storage, head parsing, body
decoding, admission into an Instance, and the text path.

## Public interface

`server/mod.rs` exports the HTTP head parser and route types, the binary body
decoder, and the serving functions the owner calls to accept, read, admit
and drain connections. The head parser reads framing, the model name and the
optional scheduling headers in one pass. Route parsing propagates missing or
invalid operands to the single unknown-route result.
`GET /modelos_stats` publishes owner-core `cpu_cycles` and its
`cpu_cycle_mask`, observed online execution contexts as `threads`, and actual
external `interrupts`. Hardware observations absent on this platform remain
JSON null. `eval/perf.py` retains the starting snapshot and differences the
ending snapshot over scene traffic, recording the scopes in its receipt.
The native stats response drains deferred diagnostics after sampling these
counters, retaining final output timestamps before guest teardown.
The load generator's numeric `X-ModelOS-Request-Id` is retained with the first
parsed head time and logged at admission with the resolved Instance. It joins
client rows to owner submit/first/last output observations without matching
request order or transforming host and guest clocks.

- Serving calls the one `net::stack` directly, polling with the owner's
  round time. Tests supply the NIC ABI under a real client, so they run
  the same admission over real TCP.
- The kernel encodes/adopts JSON in one call to the original text component before
  Core decodes that exact wire and owns its prompts. An explicit generate
  ordinal selects that Instance, not the next registry entry. Admission pairs
  the resolved registry ID with that Instance and retains the ID in its
  connection through output release, including when the route used ordinal 0.
- `serve::body_range` gates admission using the parsed header extent and
  declared Content-Length. It selects that exact slice even when a TCP read
  also carries bytes of the next request. Partial bodies stay unadmitted.
- `body::decode` validates the complete body once before any row is admitted.
  Each connection owns its original binary bytes, including pipelined requests;
  the text component replaces JSON with that same word format in the input span.
  Successful admission advances the span past the header and admitted rows,
  keeping its end fixed so pipelined bytes stay intact. Admission copies only
  the unadmitted suffix into shared words on retries. Decoding that suffix skips
  validation and duplicate-ID checks; no reference into shared words survives
  the admission turn. Refusal replies use the connection's retained Instance.

Core's last successful Event contains the final token. Drain feeds each token
to the retained decoder once; at the output budget it returns the final JSON
directly, followed by the normal DONE/zero
chunk. The decoder writes each SSE payload directly behind reserved HTTP
chunk headroom; the one chunk encoder fills its head and tail in place.
HTTP heads, chunk sizes and control JSON use the same bounded formatting buffer.
The owner confirms publication first. After the terminal frame is accepted and transport flush
succeeds, drain separately acknowledges the Request to release its input/KV
reservation. A failed flush or release retains that exact handle in the same
connection; it does not repeat the frame or let placement free live data.
With no outgoing bytes or terminal acknowledgement pending, drain returns to
the owner without polling TCP again; serving already advanced it before the Step.
Deferred admission records retain the complete-body and successful-admission
clock endpoints. Terminal flush records retain the framing and transport-poll
endpoints before release; these are owner-clock boundaries, not peer ACKs.
A frame the transport takes only in part keeps its remainder on its
connection (`stage::Connection::unsent`); `send_at` advances over accepted bytes
without shifting its tail on every write. Appending reclaims that sent prefix
before growing storage or exceeding the queue's byte limit; the queue clears
only when fully sent. Pending
bytes leave before any later byte, so no chunk is ever cut; the terminal
releases its Request only after its own bytes left. A stream that cannot go on whole (more than `serve::UNSENT_BYTES` owed,
or a frame that cannot be built) is written no more, its Requests are
cancelled, and its socket is reset once they release.

## Depends on

`os::engine` (Instance, `admit_paced`), `os::net` (kernel build only).

## Test

```sh
cargo test --lib --manifest-path os/Cargo.toml server::
```

Lifecycle management uses `POST /modelos/control/park/<instance>`,
`POST /modelos/control/activate/<instance>` and
`GET /modelos/control/state/<instance>`. A reply reports the current numeric
Instance state and live Request count; command acceptance is not completion.
A refused command reports that same current accounting when its owner exists.
Lifecycle replies read that accounting directly from the resolved Instance.
Class and VRAM-share routes resolve one registry entry, update its original
metadata and report it; stats traverse those same entries once in registry order.
`POST /modelos/control/policy-object/<instance>` attaches the policy object in
its body. Its reply carries `"installed": false` when a Step was in flight: the
object installs when that Step retires, and `placement` is still the old table.
Parking needs drained
Request/output work. A generate for a Retained model starts its activation
while preserving the original buffered body. Replies remain frozen through
partial transport writes and share the stream's pending-byte sender.

The original ObjectMemory-backed role allocator owns the HTTP input and
connection tables. Each socket owns its input and pending output buffers, including any next
request that arrived before the current one retired. Registered
Image batch and publication widths size the tables, including a waiting cohort
and the control port. Each capacity query walks the registry once, using each
ready Instance directly. Growth reserves all tables and grows the same NIC stack
before committing new logical sizes, retaining sessions, partial bodies and
terminal releases. Accepted socket indices select the same input and response.
CPU transport tests cover fragmented unequal bodies, accept order and growth.
A failed socket read retires that connection while the same pass keeps reading
the others. Resident on-time and undated admission rows keep their already
sorted local order without a quadratic suffix scan; missed deadlines and timed
wakes retain the cross-model positions and per-Instance deadline repair.
An accepted socket keeps its input buffer across polls with no incoming bytes;
idle reads skip head parsing, while restart presents retained next-request bytes once.
Request restart retains input and drained output capacity, moves pipelined bytes
in place and resets their actual received extent; connection retirement releases both buffers.
Completed streaming and JSON generation replies mark the connection as served
only after terminal release, allowing the existing idle-socket reclamation to
free capacity under connection pressure.

A full Instance or private KV pool leaves a complete POST in `Adopt`. The
already charged per-socket input span retains its encoded wire and original
text decoder slot. Later owner passes copy only the unadmitted suffix into shared scratch
and retry admission, without resending the POST, reparsing JSON or tokenizing
again. The same transport index, session and resolved Instance remain owned.
Only successful admission enters `Stream`; terminal transport release returns
the Request's actual KV reservation. The existing multi-row primitive still
reports an admitted prefix; the independent HTTP-client cohorts use one row
per POST. Server CPU cases cover refusal, release and later adoption, while
the actual-Image fixture runs 128 original-length reservations over a smaller
private pool with emulated math/MMU. Physical receipts qualify guest behaviour.

Each retained wire also records prompt plus output reservation demand. The
serving pass reports each waiting wire once; active Requests come from the
Instance's separate retained ledger. Capacity growth can stop new admission
while those old Requests and their output references drain, without reparsing
the pending JSON or changing the original POST.

Serving-table growth reserves the text component's decoder credits together
with connection/input/event storage and the existing network stack. This keeps
encoded waiters visible to the Image owner's KV-demand accounting beyond the
boot floor, without tokenizing again or allocating a second request table.

Training control uses `POST`, `GET` and `DELETE` on
`/modelos/control/training/<instance>`. Admission waits for the complete binary
body, then delegates to the original engine owner; replying never drives a GPU.
The retained Program and operand ABI, exclusive Instance lifetime and training
scope are documented in [the engine interface](../engine/README.md).

`POST /v1/completions` accepts a string `prompt`; `POST /v1/chat/completions`
accepts nonempty `messages` with string content and system/developer/user/assistant roles; developer is encoded as system.
Both select the registry's model name (or `native-copy-<id>`), as listed by
`GET /v1/models`. `GET /v1/models/<id>` returns the same model object for one
registered model, including a retained (parked) model, or the standard 404
`model_not_found` error. Model IDs accept URL percent encoding; malformed
escapes or decoded names beyond the connection's name capacity return 400.
Both model routes support HEAD and advertise `Allow: GET, HEAD` for unsupported
methods. Chat uses the existing Qwen ChatML transcript with thinking
disabled; tokenizers without its markers are refused. Tool calls and structured
output are refused. The original engine is greedy: omitted/null temperature or
`temperature: 0` and omitted/null `top_p` or `top_p: 1` are supported; other
sampling values return a 400 error rather than being ignored. Token bias is
unsupported: `logit_bias` accepts only omitted, null or empty-object values;
nonempty maps and other types return 400.
`max_completion_tokens` (or its older name `max_tokens`) is a positive u32
(default 16 for omitted/null values); the newer field takes precedence when
both are supplied. Empty/missing chat messages or completion prompts, blank model
names, and nonpositive, fractional or out-of-range token limits return 400 before
model availability is checked, including during boot or while models are parked.
One choice is served per request (`n: 1` or null). Optional
`user` strings and signed 64-bit `seed` values are accepted; greedy decoding
has no random sampling to seed. Chat accepts `logprobs: false`; requested
probabilities remain unsupported. Completion prompt
batches, token-ID prompts and non-string message content return 400.
Chat messages may contain an empty string in `content`.

The API defaults to one JSON response with prompt/completion/total usage.
`stream: true` selects SSE deltas and the original `[DONE]` terminator;
`stream_options.include_usage` adds a terminal usage chunk for streaming responses;
valid stream options are ignored when `stream` is false or omitted. `finish_reason` is
`length` at the budget or `stop` for an EOS/stop sequence. Up to four nonempty
stop strings are supported, including multibyte UTF-8 and sequences split across token boundaries;
possible stop prefixes are withheld. Every successfully completed SSE body ends
with exactly one `data: [DONE]` event. Frames are fully rendered before
publication. A disconnected peer is cancelled and released without further
writes; an encoding or transport failure closes the response without a success
terminator. A matched stop cancels the existing engine Request and the final reply follows its terminal cancellation event. Response
IDs are unique within this boot; creation times are zero because this component
has no wall-clock input. Invalid input returns an error object; missing models
return 404, exhausted admission capacity 429, and unavailable models 503.
Context overflow returns 400 with `error.code: context_length_exceeded`;
malformed or unsupported input uses `invalid_request`. Both carry
`error.type: invalid_request_error` and a human-readable `error.message`.
429 and 503 responses include `Retry-After: 1`; retry after at least one second.
Malformed framing, nonnumeric/duplicate Content-Length and invalid UTF-8 JSON
return the same 400 error envelope. EOF before a complete head or declared body
returns 400 and closes the connection; an open connection can still supply the
remaining bytes of a fragmented request.
Bodies over 4 MiB return 413 with `request_too_large` before allocating body storage.
Model-list, health, readiness, metrics and stats routes use the same structured
error object for oversized bodies. `/generate` keeps its legacy string error.
Legacy `/generate` retains its original waiting/admission and SSE dialect.

`GET /healthz` and `HEAD /healthz` return 200 while the owner serves HTTP.
`GET /readyz` and `HEAD /readyz` return
200 when a registered Instance is Ready, otherwise 503 with the standard error
envelope. Neither drives work. HEAD sends the same status and Content-Length as GET, with
no response body. Recognized paths with an unsupported method return a JSON
405 error and an Allow header. HTTP/1.1 connections persist by default.
Header names are case insensitive; JSON bodies also accept
`Content-Type: application/json; charset=utf-8`. Query strings do not change
routing; trailing slashes and unknown paths return the JSON 404 error envelope.
Connection: close sends the current response, discards pipelined successors
and closes normally. HTTP/1.0 persists only with explicit keep-alive.
Nonempty request bodies require Content-Length. Transfer-Encoding and Expect headers
return 400 and close the connection immediately, without waiting for a body;
proxies must buffer chunked uploads and remove Expect before forwarding.
Browser CORS requires a reverse proxy: the owner has no OPTIONS preflight
route or Access-Control response headers.
`GET /metrics` uses Prometheus text 0.0.4 and exposes owner CPU cycles and
interrupts, currently accepted connections, live engine requests, successfully
admitted engine rows and HTTP responses with 4xx/5xx status. Each family has
HELP and TYPE metadata. The connection reserves 2 KiB for these fixed-label
samples on its first scrape, so growing decimal counters do not allocate on
later scrapes. Instance counts use the registry's existing numeric
states, with fixed state labels including ready and retained (parked); request
and instance gauges are sampled directly at scrape time. Admission retries do
not count as rejections. The admitted counter counts engine rows, while the
rejected counter counts HTTP responses, including failed probes and unknown
routes; these are different units. Neither gauge is a lifetime token counter.
Missing hardware observations are NaN. The cycle counter extends its hardware
mask at each scrape, so it must be sampled before a full hardware wrap.
`/modelos_stats` keeps its existing JSON fields, sampling and diagnostic drain.
Disconnected waiters release their decoder credits; a partially admitted batch
also drops its pending suffix before cancelling only that connection's session.
Accepted engine work retains the original Step/fence and terminal release path.
