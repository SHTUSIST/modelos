# Request execution

Runtime Image creation is queued through `owner::loading`: `copies/post`
selects a catalogue source token, and `load` without a registered Instance
selects the published Image by name or key. The one activation owner forks
that retained source into its existing stages, creates a fresh registry
Instance and publishes the operation Ready only at the actual binding fence.
Image outcome handling calls that same queue's methods directly, with each
access serialized by the existing engine owner.
The growable retained-owner table moves handles whose referents remain in
their original pinned frames; it does not clone resources or limit runtime
activations to the number of catalogue entries. The first physical agent
scene on this path is pending; host proofs are not GPU results.

The [tuning endpoint](../server/README.md#joint-runtime-tuning) sets each
Instance's admission defaults, Step limits, memory shares and placement
together with the cross-Instance admission, wake, budget, reclaim and
scheduler policies in one owner turn. The scheduler and each Instance
use separate registrations in their own object mappings.
Image bounds remain the upper limits when policies change.

## What it is

`owner_loop::pass_once(&mut Live, now)` is the engine's public running pass.
The server owns admission/transport and calls it between input and output.
Admission and fenced Step completion publish the retained owners' RAM/VRAM
budgets through the same activation callback. Placement changes publish there
too; activating and suspended Instances remain in the same publication.
Retained owners pair RAM/VRAM claims and reuse the replaced ledger table
for share calculations; every publication recomputes the current values.
Native weight floors use the uploader's 2 MiB extent rounding, so a floor-sized
share can place its weights in VRAM even when no divisible room remains.
Reclaim and wake read those published Instance shares; waiting for a device
leaves both share tables and wake holds in place.
RAM pressure also leaves the original wake placement pending: retrying admission
reclaims room without repeating routing or advancing its ticket. A fitting
waiting Image can still use the vacant pipeline ahead of that blocked wake.
Request lifecycle eligibility and circular slot traversal share the same helpers
across admission, scheduling, deadlines and completion polling.
Prompt and decode work share `Runnable`; position determines the phase.
The prefix restore ticket holds readiness until its fence, including cancellation.
Batch selection queries each Request's committed output once and records ready activity
in that same traversal, using the owner's current time.
Requests read committed outputs directly from the retained runtime.
The pass polls original in-flight Instances, refreshes their actual channel
ownership, then submits real ranked work, including the first idle Step.
Only after all polls and ranked submissions does it prepare successor Steps,
so another model's first submission or fenced token precedes speculative recording.
Policy choice and ranked posting borrow the same Candidate slice, with its
post-poll deadlines, Step timing and channel occupancy. Choice excludes occupied
channels; accepted in-flight posts disable conflicting candidates in that slice,
including the captured path's global exclusion. Prefix save/restore
waits publish no compute deadline once accepted compute drains: their retained
Flight, Requests and copy fences still own all original resources. They no longer
pace another Instance while this Instance cannot post. Live retains candidate
capacity, pairing each candidate with its Instance in one registry walk;
those borrows end before activation resumes.
Missing or overflowed owners forbid dispatch. Counters report accepted
submissions; a refusal returns its error without a guessed-shape retry.
Success and error results carry the same Pass and its published event prefix;
the server reads that prefix even if a later poll, acknowledgement or post refuses.
Each Instance's Flight retains its original Step ID and start time. Trace profile
and request rows join on `(instance, step)`, even when prefix publications use
later serials. Completion records
post-to-answer time once, even when snapshot copies keep the Flight alive;
registry insertion cannot move that timing to another Instance.
While a Step runs, its accepted Work retains the exact useful row counts.
The owner projects accepted predecessor rows once into the existing Work table.
Policy ordering and pass allocation reuse those candidates alongside the charged
ready table's Request identities and row capacity upper bounds. While the predecessor runs, the owner reserves the
other binding slot, preserving its command source until shape selection.
The model binding initializes Planner and pass-fact capacity once from the
immutable architecture and the Instance's declared Request capacity.
No token, scratch or writer is borrowed. Preparation selects known rows and
immutable Program references; seal fills returned tokens and takes writers after Commit.
Binding copies its command source only when it is not already materialized in the slot.
One admitted slot runs serially. Admission, cancellation, policy changes and
retirement drop
the unsubmitted lease; accepted work retains its slot through the actual fence.

First binding reuses the registered policy object and installs its initial table;
reactivation resets the same policy counters before installing the table.
New Instances use deadline ordering for initial and queued activation. A queued
request ages after one measured wake of lateness; expired wake deadlines precede
new in-share arrivals. An overdue RAM wake can also drain busy donors after
idle reclamation, provided their RAM covers the wake. Accepted Requests finish
before their backing is reclaimed, and explicit VRAM shares stay set.
By default an accepted Request ages after one measured Step of
lateness. The oldest aged Instance stops yielding to shorter Steps and receives
the high runlist; conflicting shared/captured channels drain before posting it.
The owner's `HOOK_SCHEDULE` decides pacing and runlist priority across
Instances. The engine still enforces one Step per shared channel.

`POST /modelos/control/owner-object` takes a trusted policy ELF. Objects
without `HOOK_SCHEDULE` are refused before staging. An accepted POST returns
`state: "staged"`, a new `ticket` and the current `active` ticket. A later
accepted POST supersedes an untried candidate. The next nonempty schedule
tries the candidate with the actual contenders. Only dispatch, the two
`kept` words per Instance and the High compute index may change. If the hook
refuses or changes other fields, the incumbent decides the same pass with
its last accepted state. The hook runs as native code without isolation.

`GET /modelos/control/owner-object` reports the latest staged ticket and its
`state` (`staged`, `active`, `rejected` or `rolled_back`), the active ticket,
the most recent failed trial as `rejected` and the last undone ticket as
`rolled_back`. Zero denotes the boot object or no event. `previous` is null
without a backup and can be zero when the backup is the boot mapping.
On replacement, matching nonzero `mos_schedule_state_version` exports (u32)
carry the last accepted words by Instance ID. Otherwise the words start at
zero. The default scheduler uses version 1 for the paced Step duration in
nanoseconds and the number of observed Steps.

A controller can append the observed ticket to the upload URL, including
`/0` for the first update. This conditional POST rejects stale tickets and a
pending trial. Serialize control writers through the response and recovery.
`POST /modelos/control/owner-rollback/<ticket>` cancels the latest untried
upload or restores the incumbent after a successful trial. It refuses a
stale, rejected or already undone ticket. A rollback keeps the ticket counter
monotonic. The owner retains one previous executable, its parameter slots
and its last accepted contender rows. Restoration drops any unpublished
priority proposal. The next schedule uses current hardware and Instance
facts. Already dispatched work and published device effects persist.

The earliest token deadline selects the batch phase before phase fairness;
equal deadlines retain rotation, and explicitly selected round-robin keeps phase fairness.
Overdue prompt work takes a prompt-only turn so decode cannot spend its physical
pass budget first. Other mixed turns keep decode before prompt in causal metadata.
The existing trace records a failed node completion as TRACE_STEP_DONE; per-Op
posts and successes are not traced, which would flood the serial ring.

Two bounded diagnostics explain slow Steps. A GPU fault pass that served at
least one fault and took 5 ms or more logs one `ROLE_GPU_FAULT_PASS count=
placed= place_ns= replay_ns=` line; faster passes log nothing. A Step still in
flight after 10 s logs one `ROLE_STEP_STALL instance= ticket= elapsed_ms=`
line, once per Step.

The default policy object and its private core build once per Cargo profile,
shared by the host feature/test variants under the same Cargo build lock.
The default policy places decode Requests before prompt Requests within one
Image batch bound, reserving a prompt slot when prefill is selected. Decode uses
one row per Request; prompt Requests share the remaining Image row budget.

The boot is the same kind of pass, but it is not the engine's: its stages
name the disk, the System over it and the Image on it, and never an engine
type. They live in `platform::boot_stages`. `Owner::poll` walks one ordered
list (`STAGES`), each stage owning one owner for its whole life, and returns
whether the pass moved anything; `platform::entry::owner_loop` runs one
serving turn beside it and spins on both answers and nothing else.

## Public interface

`Step`, `Op`, `Device`, `Worker`, and `owner_loop::pass_once`. CPU workers
call a retained `FnMut(u64, u64, Rows) -> Poll<Result<()>>` callback.

`Step` and `Device` share the original ordered Ops and completion tickets.
Serving posts and polls the runtime's original GPU, CPU and worker COPY devices
directly; the Instance reports its native compute channel to the owner.
Opening a Step directly constructs its descriptor; appending Ops still returns
capacity errors, and posting retains device refusals.
`ModelGpu` binds the Image's original Program builders and uses the same Step,
channel, immutable Work, readback and Commit. `CpuQueue`, `CpuDevice` and Worker
provide the CPU role contract; production math remains in its upstream objects.
## Depends on

`owner/` owns charged Instance lifetime metadata. Memory owns objects, version
and reuse; devices own DMA/fences; model adapters in `modelos_models` own
operands, compilation and math. The engine retains the generic Instance
handoff; the OS `model::runtime` trait dispatches to architecture builders in
`models/src/` without a compatibility model module or second owner in the
engine.
Image identity and name stay on Image/Instance. `Gpu` uses its retained
Image key and execution bounds.

## Test

```sh
CARGO_TARGET_DIR=/workspaces/core/mtp-build/cargo cargo test --manifest-path os/Cargo.toml --lib engine::owner_loop::tests
CARGO_TARGET_DIR=/workspaces/core/mtp-build/cargo cargo test --manifest-path models/Cargo.toml --test qwen_native_program actual_native_single_prefill128 -- --exact
```

The automatic128-row CPU case drives prefill, pending polling, canonical
publication acknowledgement and decode through this same pass, without a
queued Round. Its device math/activation/fences are emulated. The original
`modelos test boot --mode native-request` qualifies actual GPU output against
the retained reference; CPU cases or activation receipts cannot replace it.

`Instance::park` and `activate` now post placement to the same Image owner.
An idle park accepts an outstanding KV move and drops its prepared successor;
the Image owner drains that move before detaching. Placement completion publishes the lifecycle state;
no separate placement completion or error record is polled. The old model cannot
admit work after detachment. Weight charges change only when backing retirement
or re-activation has completed.
Wake and suspended reclamation share one ordering: within the equal VRAM
share first, then on-time before expired deadlines, posted order and Instance id.
Wake eligibility is evaluated during selection; reading the selected owner's RAM
need uses that same retained entry. Both suspended and parked wakes restore their
Body, Code and Resources through one handoff before resuming their stage progress.
Live and buffered demand may borrow an idle dynamic peer's unused RAM/VRAM share
through the same fenced park/eviction. An overdue wake can close a dynamic
VRAM peer's admission even within its floor; accepted Requests drain before
parking. Explicit shares retain their existing floor and record-pressure rules.
Runlist priority uses current token deadlines and preserves acknowledged
preemption modes; it does not repeatedly request an unacknowledged mode.
Pacing permits concurrent long work when the acknowledged compute runlists let
the shorter Step preempt it. Shared FIFOs remain exclusive in ranked posting.
Fenced activation receives the retained runtime reference; reactivation keeps
placement and accounting refusal paths and returns the same reference on failure.
The same `Gpu` holds the policy's host placement table, read directly by
Instance policy hooks and Join and published to the bound model between Steps.

An empty ready set releases preparation without entering the native planner.
The owner supplies the Image batch bound directly; selection packs only ready
Requests within that bound, without a preliminary ready-count traversal. `owner_loop::pass` accepts
caller-sized publication storage and delivers events in collection order,
preserving each Request's sequence without sorting across Requests. The serving
owner grows publication storage from registered Image widths.
The actual-Image B128 CPU port remains distinct from a physical B128 run.

Policy counter snapshots reuse the Instance's retained input buffer. Each
round refreshes the values and clears rows absent from the bound model.
KV heat folds all staged notification counts once at that Step boundary.
Policies expose their placement directly, without an aggregate prefill query.
Batch planning consumes model demands grouped in ready-Request order and
deducts each accepted action directly from the owner's refilled pass worktable. Selection preserves
that order without rescanning all demands or previously selected allocations.
The owner borrows the completed plan directly after successful planning;
allocation failures stop submission before selection or device posting.

The serving pass clears Instance demand, then folds connections once into each Instance's retained
fields. This grants no Request or allocation. The Image owner combines it with
the still-owned Request ledger and advances the original placement lifecycle.

Owner-loop service eligibility is separate from compute-channel occupancy.
`owner_loop::Instance::needs_poll` includes a restoring admission or pending
cancellation before a compute Flight exists. The owner polls these exact
receipts and can then submit their ordinary suffix work; `in_flight` keeps
its original scheduling/occupancy meaning.
During a KV placement hold, runnable rows alone do not request polling: their
next Step is paused until the Move finishes. Accepted Steps, prefix restores
and cancellations still request service, so placement drains their actual work
without waiting for the runnable requests it has paused. Paused rows publish no
dispatch deadline once accepted compute has drained; they resume competition
when the hold clears.

RAM-pool mappings may advance while a Step runs. Their publication replaces
the model's borrowed operand list only at the existing Step boundary, after
prior readers have drained; shrink and retirement retain their actual fences.
Parking retains the runtime while its CPU worker acknowledges stop. A pending
detach returns no channel; the Image owner records its retirement operation only
after detach returns the original channel, without resetting the Instance.
Serving and training reset both cancel and retain the original Step ticket.
The owner keeps polling accepted work before returning graph storage or
publishing Request cancellation; the original device fences prove drainage.

The loaded object's HOOK_PLAN publishes admission sizing and the ready batch
order. Each ReadyRequest carries Work, deadline and progress; Work gives phase.
The object orders that table, and Planner allocates pass capacity in that order.
Phase rotation, deadlines and the mixed decode prefix stay in the default object.
Mixed rounds fill spare decode capacity with prompt rows and use prefill geometry
when their candidates include a prompt; the deadline winner remains their scheduling identity.
Deadline order applies to every row within each phase, including mixed prompts;
equal deadlines retain the slot cursor's rotation.
One slot-indexed boundary check admits policy output; selection projects Work
once, without suffix searches or another reordered table. Image bounds limit Steps.
Restore, cancellation, policy changes and acknowledgements that reorder rows
invalidate affected plans at the owner transition; ordinary token publication
preserves the prepared successor. Reuse does not rescan readiness.
An absent or refused batch publishes no Step;
admission retains the request's output budget when no scalar Plan is published.

Training uses `POST /modelos/control/training/<instance>` on a Ready Instance
holding no Request or Step. It admits one Job over one packed parameter group
and three already linked GPU Programs: forward, backward and optimizer. Each
phase binds the original command range and release directly into BoundProgram. The
normal owner scheduler posts its first Op on the original channel; StepTicket
polling advances the dependent Ops only at the actual predecessor fence.
COPY dependencies remain inside those original Programs. No CPU rendezvous or
owner-generated command is supported between the three phases in this scope.

The binary body is exactly sixteen little-endian u64 words. Words 0..4 are
whole mapped Object VAs for the weight, first moment, second moment and private
gradient scratch, all equally sized and distinct. Each of the next three
four-word records is `(push VA, word count, coherent release VA, release value)`.
These are initialized Image data and registered production kernels; the HTTP
request selects retained mappings and never uploads commands or kernel math.
The Image must include the prelinked training Programs and their initialized
operands; backward initializes each update's gradients before optimizer reads. Ordinary serving Images do not acquire backward/optimizer kernels
merely by exposing this control entry.

`Job::begin` now leases that Image-owned mapped scratch with the weights and
moments, rather than allocating an unmapped gradient. `finish` releases the
leases after the whole update drains; Image keeps the scratch backing available
for the next update and retires it through its original MMU/Mapping owner.
`Round` and its separate lifecycle representation are removed. Cancellation
keeps accepted work pinned and posts no successor phase. A cancelled or failed
update resets the Instance through its existing recovery path because weights
may have changed. Serving admission, park, unload and policy replacement cannot
borrow an active Job's state. Prefix lookup is flushed before a weight update.
One terminal status/count record survives detach until the next admitted Job.
`GET` on the same path reports status and fenced updates; `DELETE` cancels the
Job. A POST creates a new Job and reports acceptance, not optimizer completion.

The loaded placement hook writes the retained ABI Block/target table beside
its model counters. The default object ranks independent KV tail blocks by
decaying heat within the Instance VRAM share after mandatory memory. Resources
stages facts while compute runs; only between-Step hooks write destinations. The activation owner
holds admission and successor submission, drains existing compute and prefix
transfers, then uses the original COPY pool for one block Move. Completion
releases that hold after Memory publication and temporary mapping retirement.
The original Request and its Commit state remain live. Counter placement can be
disabled with `--disable-counter-placement`; counter collection and the existing
whole-Instance pressure order remain enabled in both arms. With independent
copy engines disabled, the same Move/Step borrows the drained compute device.
Move errors enter the retained Image owner's existing Instance reset drain.
The original BlockMove keeps its resources through accepted COPY and MMU
fences, restores unpublished placement and retires its alias before releasing
the hold. COPY leases return only after their native tickets are collected.

Request capacity is the retained Request slice length. A pass has one event
count for publication and progress. Training retains the four operand leases
directly; its weight/moment/gradient IDs are admission inputs only.
The activation owner also holds the prefix medium and its share observations.
Startup and activation read one System pointer and scheduling table from the
activation owner. Registration reads model names from the retained Image.

The owner constructs each Step with node indices that fit the u16 ticket field.
`Step::new` and `append` return the built graph and node index directly;
device submission and completion retain their fallible fence protocol.

## Sampling

`Admission.sampling` (`engine::Sampling`: `temperature`, `top_p`, `seed`)
defaults to `Sampling::GREEDY`, the only mode the device argmax executes today.
`sample_logits_f32` is the `no_std` FP32 sampler for the other modes: greedy is
the exact argmax (lowest index wins ties); `temperature > 0` takes a stable
softmax and a top-p nucleus drawn from a fixed 256-entry candidate buffer
(no vocabulary sort, no allocation), so a nucleus wider than 256 tokens is
truncated to those 256 and renormalized. NaN and masked (`-infinity`) logits
have zero mass; positive infinities share the mass equally. Empty or entirely
NaN/masked logits return no token. Draws are keyed by `(seed, step)` and
reproducible on host and freestanding builds; `seed == 0` mixes in the
timestamp counter. `owner_loop::admit_with_sampling` carries the parameters; `admit` is greedy.
`Instance::admit` rejects invalid parameters, and after `reserve` it calls
`Runtime::set_sampling` for non-greedy requests. The default method accepts
only greedy, so a runtime without logit readback refuses the request and its
reservation is released. The device path still executes argmax only.
