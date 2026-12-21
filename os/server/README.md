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
  Each Request row carries its temperature, top_p (f32 bits) and 64-bit seed
  words after the budget (body version 10); `serve` admits them with
  `owner_loop::admit_with_sampling`.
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

## Joint runtime tuning

An agent can read the complete numeric settings for one Instance and the
shared I/O, admission, scheduler and memory settings with one GET. Send a subset to the same URL in one POST.

```sh
url=http://guest:8000/modelos/control/tuning/7
curl "$url"
curl --data 'disk.read_lanes=2&net.ingress=8&policy=2&budget.ram=2&owner.pacing_divisor=4' "$url"
```

Use a registered id from `/modelos/control/stats`. Omit `/7` for global
settings alone. Each entry in `parameters` gives its scope, current value,
inclusive integer bounds and when consumers read the value. Policy and class
also list numeric choices. Send literal decimal pairs separated by `&`.
Use exact integers for byte counts, including the unsigned 64-bit maximum.

Successful GET and POST replies include a boot-local `revision` shared
by all tuning URLs. To reject a stale patch, put `_revision=N` first,
where N is the revision read before preparing the change. Every accepted
POST advances the revision once, including a POST containing only the
guard. This lets a recovering controller invalidate a delayed write even
when it still sees the original values. Older clients may omit the guard.
Separate lifecycle and compatibility routes do not advance this counter.
A versioned patch can restore the original byte grant and automatic mode
together, for example `_revision=12&ram_share=4096&ram_auto=1`. The next
policy publication may resize that grant. A legacy unguarded request
combining a fixed target with automatic mode remains invalid.
Use one management writer for the entire trial.

The owner validates the whole patch in one turn. Check `accepted` in the
JSON reply. An unknown, repeated, malformed or out-of-range field rejects
the entire patch. Changes to Step limits, policy or placement require an
idle Step boundary. Error 0 means invalid input or an unknown id. Error 2
means the Instance is unavailable or busy. Read `step_in_flight` and retry
after the Step retires. A successful write publishes all settings in one
owner turn. Each consumer picks them up at its own `applies` boundary.
All shared scalar declarations in [tuning.rs](../tuning.rs) generate both
a read-only consumer handle and a discoverable entry. The owner checks
the default against the bounds at compile time. Instance creation and the
class and VRAM compatibility routes use the same assignment as a patch.
Existing work keeps its original limits. After a lost response, read back
the settings before retrying.

- `disk.read_lanes` caps pending logical reads per Image or weight reader.
  Hardware can supply fewer lanes. `net.ingress` and `net.egress` bound
  ingress packets and egress passes per TCP poll across all Instances.
  `net.congestion` selects Reno (1) or CUBIC (2), `net.nagle` enables
  Nagle's algorithm (1) or disables it (0), and `net.ack_delay_ms` sets
  delayed ACKs (0 disables the delay). They apply to the next incoming
  connection. Established streams keep their congestion state.
- `gpu.copy` selects independent COPY loans (1) or the compute channel (2)
  for new data transfers. An accepted loan drains normally, and privileged
  control work retains its own eligibility checks. `kv.placement` enables
  counter-based placement (1) or disables new KV moves (2). The observation
  half-life also sets the interval before the next placement scan.
- `admission.policy` orders pending requests by deadline (1) or connection
  slot (2). `wake.policy` defers a parked model behind an earlier feasible
  deadline (1) or requests its activation eagerly (2). The owner still
  waits for resources and fences before placement.
- `schedule.priority` lets the scheduler select High (1) or requests Low
  for all compute lists (2). The owner retries a demotion while the GPU
  is busy. Existing channels remain bound. Firmware preemption capability
  is established at bootstrap.
- `budget.ram` and `budget.vram` divide surplus by measured value (1) or
  equally (2), after fixed grants and automatic floors. `ram_share` sets
  a byte target at the next share publication. Zero leaves no RAM for
  caches. Send `ram_auto=1` without a target to restore automatic sharing.
  An explicit target never frees backing for active work.
- `budget.pool_reserve_bytes` leaves RAM for other activations when sizing
  an Expert pool. `reclaim.record_reserve` is the free Object count below
  which idle neighbours may yield VRAM even within their share.
- `reclaim.policy` tries idle prefixes (1) or pool surplus (2) first under
  RAM pressure. Both try the other source before evicting an idle neighbour.
  `kv.half_life_ms` controls the decay of observed KV heat on the next read.
  `gpu.fault_batch` caps new fault events and queued GPU fault retries per owner pass.
- `policy` selects 1 round-robin, 2 deadline or 3 round-robin with LRU.
  `class` selects 1 latency or 2 batch for scheduling and new bindings.
  Existing channels stay bound. `vram_share` sets a byte cap (0 uncapped)
  and disables automatic assignment. Send `vram_auto=1` alone to return
  the share to the placement policy. `prefix_bytes` caps prefix cache RAM
  within the available grant. The default is the largest unsigned 64-bit value.
- `prefill_tokens` limits prompt tokens per Request per Step. `prefill_batch`
  and `decode_batch` cap rows by phase within the Image's batch limit.
  `deadline_ms` and `interval_ms` supply defaults at admission when the
  Request omits its own deadline or token interval.
- Flash uses `pcie_num` and `ram_keep` in 256ths. A PCIe value of -1 lets
  the policy choose. Reducing the RAM share releases surplus keep marks.
  `prefill` enables the dedicated prompt path. `tail_skip` changes which
  missed experts contribute in eligible single-request decode windows
  (0 disables skipping) and can change model output. Other runtimes may
  ignore these placement fields.

Tuning lasts for the logical Instance or, for global fields, the boot.
The `parameters` map records the operator's settings. The separate
`placement` table shows what the engine currently uses, including any
changes a loaded policy object made in its last round.
The legacy named policy route still restores that preset's placement defaults.
Uploading executable policy code, creating an Image and issuing a lifecycle
command remain separate operations. Build features and Image capacities
cannot be changed through this endpoint.

### Optional policy parameters

A trusted Instance policy can export `mos_policy_tuning_v1`, a C function
returning a pointer to its writable [Registration](../policy-abi/src/tuning.rs).
Omit the export or return an empty registration to manage settings privately.
The [sample](../policy-sample/src/lib.rs) registers two slots. For example,
`policy.pcie=64&policy.eviction=2&net.ingress=8` chooses a PCIe share,
random eviction and a network budget in one request.

A trusted cross-Instance scheduler can export `mos_schedule_tuning_v1`
with the same signature and table layout. Its `owner.*` settings appear
on both tuning URLs. A staged replacement blocks writes to those settings
until the trial resolves. A refusal preserves the incumbent parameters.
The default scheduler uses `owner.pacing_divisor` (8) to damp longer
Steps and `owner.aging_steps` (1) to age late work in measured Steps.

The default Instance object exposes `policy.adapt_every` (decode windows),
`policy.adapt_decay_pct` (percent of usage retained), `policy.adapt_candidate`
(minimum usage), `policy.adapt_gain_pct` (hundredths of a usage count),
`policy.swap_budget` (new swaps per round), `policy.swap_expiry` (rounds),
`policy.pool_factor_pct` (PCIe estimator multiplier in hundredths) and
`policy.draft_min_match` (matching tokens). The adaptive clock counts
actual rounds across period changes. Its extra counter changes the default
policy's private migration schema to version 2.

The PCIe measurement window starts at the first eligible one-request
observation after a change to `policy.pool_factor_pct` or any of the
`policy.pcie_*` fields. `first_windows` and `next_windows` set the
measurement intervals. `min_jobs` sets a sample floor, `idle_windows`
stops an unproductive measurement and `updates` limits refinements.
A new setting reopens a previously completed measurement.

Under `policy.draft_*`, `width` caps the entire verification window
(including the primary token), so 1 disables additional proposals.
`cost_pct` and `token_pct` weight new latency and accepted-token samples.
`decay_pct` retains a percentage of previous lookup observations.
`margin_pct`, `confidence_pct`, `probes`, `stale` (rounds) and `prior`
(pseudo-observations per match bucket) control the lookup decision.

Version 1 provides eight signed 64-bit slots per mapping. To publish up to
32 slots use `Registration<EXTENDED_PARAMETERS>` and export
`mos_policy_tuning_v2` or `mos_schedule_tuning_v2` for the matching role.
A v2 export takes precedence. Omitting both exports keeps settings private. Supply inclusive
bounds or one to four labels with IDs starting at 1. Names (24 bytes) and
labels (16 bytes) accept ASCII letters, digits, hyphens and underscores.
The loader rejects malformed tables. Only the owner writes the value slots.
The policy reads them on its next hook. Private writes require an idle
Instance with no queued replacement. Rebinding the same object on wake
retains its settings. A replacement declares its own defaults.

### Updating an Instance policy

Only load trusted native code. A hook shares the owner's address space.
The control path can recover from a refused trial, not a crash or a hang.

```sh
root=http://guest:8000/modelos/control
curl --data-binary @candidate.so "$root/policy-object/7"
curl "$root/policy-object/7"
curl -X POST "$root/policy-rollback/7/2"
```

A POST returns an `update` number. The boot object is 1. GET reports the
latest request, active and queued generations, the available previous
generation and the most recent superseded, failed and rolled-back numbers.
Zero means none. Poll until the returned number becomes active or terminal.
Read back before issuing a second update, since only the last event of
each kind is retained. A newer valid upload replaces a queued candidate.
A device reset fails the queued update. To prevent superseding pending work,
POST to `policy-object/<instance>/<latest>` using the observed latest number.
Both guarded upload and cancellation refuse an occupied rollback slot.
The owner rejects stale generations or a queued candidate before loading
the body. GET reports `can_rollback` for the active mapping. See also
[cross-Instance scheduler updates](../engine/README.md).

When the outcome of a guarded upload is unknown, read back its generation.
If the counter has not advanced, POST to `policy-cancel/<instance>/<next>`
or `owner-cancel/<next>` with the expected successor of the observed
counter. This consumes only the next unissued ticket while no trial is
pending, and reports it as `rolled_back`. A late guarded POST then fails.
If cancellation lost the race, read back again before deciding whether
to undo a staged or active update. Keep one writer across this sequence.
The fence applies within a boot and does not identify an uploader.

At the Step fence the owner transfers compatible state and tries the
candidate's first placement round. A schema mismatch or refused round
leaves the incumbent and its tables in place. Successful installation
retains one previous mapping until another install, rollback or rebind.
A rollback naming the queued generation cancels that upload immediately.
A rollback naming the active generation needs an idle boundary and no
pending update. It restores the previous mapping and table while respecting
newer operator settings.
Already executed work, cache movement and model output are irreversible.

To carry learned state, both objects export `mos_policy_state_v1` returning
a [StateRegion](../policy-abi/src/lib.rs) with identical nonzero schema and
size. It must cover pointer-free data owned by the mapping, disjoint from
the tuning table. The default policy transfers measured PCIe and draft
statistics. If either export is absent, the candidate starts with its own
state and the operator's placement defaults. GET reports `migrated` for
the active object. The policy ABI version and the update number are distinct.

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
accepts nonempty `messages` with system/developer/user/assistant/tool roles; developer is encoded as system. `content` is a string, an array of `{"type":"text","text":...}` parts (concatenated in order), or `null` for assistant messages; other part types return 400.
Both select the registry's model name (or `native-copy-<id>`), as listed by
`GET /v1/models`. `GET /v1/models/<id>` returns the same model object for one
registered model, including a retained (parked) model, or the standard 404
`model_not_found` error. Model IDs accept URL percent encoding; malformed
escapes or decoded names beyond the connection's name capacity return 400.
Both model routes support HEAD and advertise `Allow: GET, HEAD` for unsupported
methods. Chat uses the existing Qwen ChatML transcript with thinking
disabled by default; `chat_template_kwargs.enable_thinking: true` opens the
assistant turn with `<think>` and returns the text before `</think>` as
`reasoning_content` and the rest as `content`, in both JSON and SSE deltas. Tokenizers without its markers are refused. Chat accepts OpenAI `tools` (type `function`),
`tool_choice` (`auto`, `none`, `required` or a named function), assistant `tool_calls` history and
`role: "tool"` messages. Declarations use the Qwen `<tools>` system block and
history uses `<tool_call>`/`<tool_response>` turns; without tools, or with `tool_choice: "none"`, the
transcript is unchanged. `required` and a named function are accepted but not enforced. `<tool_call>{...}</tool_call>`
output becomes `tool_calls` (object arguments are stringified) with `finish_reason: "tool_calls"`, in JSON and as a final SSE delta, and never appears in `content`.
Legacy `functions`/`function_call` and structured output are refused. `temperature` (finite, at least 0; default 0, greedy) and `top_p` (in (0, 1]; default 1)
select sampling; values outside those ranges, NaN or non-numbers return 400. A
runtime that cannot sample from logits refuses non-greedy admission. Token bias is
unsupported: `logit_bias` accepts only omitted, null or empty-object values;
nonempty maps and other types return 400.
`max_completion_tokens` (or its older name `max_tokens`) is a positive u32
(default 4096 for omitted/null values); the newer field takes precedence when
both are supplied. Empty/missing chat messages or completion prompts, blank model
names, and nonpositive, fractional or out-of-range token limits return 400 before
model availability is checked, including during boot or while models are parked.
One choice is served per request (`n: 1` or null). Optional
`user` strings and 64-bit `seed` values are accepted; seed 0 (or omitted) draws a
fresh time-seeded stream and any other seed makes non-greedy draws reproducible. Chat accepts `logprobs: false`; requested
probabilities remain unsupported. Completion prompt
lists with one nonempty string are accepted; larger batches and token-ID prompts return 400.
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
return 404, exhausted admission capacity 429 (a request waits while live rows can free a slot), and unavailable models 503.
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
Nonempty request bodies require Content-Length. Transfer-Encoding and Expect values
other than `100-continue` return 400 and close the connection immediately, without
waiting for a body; proxies must buffer chunked uploads. `Expect: 100-continue` is
answered with `100 Continue` before the body is read.
`OPTIONS /v1/*` answers `204` with `Access-Control-Allow-Origin: *`, allowed methods
and the `Authorization, Content-Type` headers; every `/v1/*` response carries
`Access-Control-Allow-Origin: *`.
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
`modelos_prompt_tokens_total` counts prompt tokens of admitted rows,
`modelos_completion_tokens_total` counts tokens delivered to connections, and
`modelos_ttft_seconds_sum` / `modelos_ttft_seconds_count` accumulate the time from
request head to first token. `modelos_vram_free_bytes` and
`modelos_ram_free_bytes` are gauges of the free bytes in the VRAM and RAM tiers
of the object table, sampled at scrape time.
Missing hardware observations are NaN. The cycle counter extends its hardware
mask at each scrape, so it must be sampled before a full hardware wrap.
`/modelos_stats` keeps its existing JSON fields, sampling and diagnostic drain.
Disconnected waiters release their decoder credits; a partially admitted batch
also drops its pending suffix before cancelling only that connection's session.
Accepted engine work retains the original Step/fence and terminal release path.
