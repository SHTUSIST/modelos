# GPU bootstrap

Executes the original paired producer's boot tape without RM linkage or new
GPU code. Native context parsing alone grants no device readiness.

The public execution interface is `execution::Executor`, an Engine `Device`.
`execution::Program::parse` validates operation boundaries and decodes native
contexts with scratch sizes and owner metadata in one pass. Runlist refresh and acknowledgement
observation index that table without scanning the boot tape again. The four
provisioned contexts occupy 1,152 bytes in the existing allocator; no per-pass
allocation is added and parsed metadata grants no hardware readiness.
`Program::parse` admits the complete immutable tape before hardware writes;
`Executor::new` takes the retained physical resources and charged scratch.
`Mapped::after_resources` retains those already supplied ports directly;
actual resource admission and device operations still return their errors.
Each poll advances up to 64 ready operations or 4 KiB store/copy fragments,
yielding immediately when a register, clock or firmware reply is not ready.
The original ordering, per-fragment flushes and 4 KiB scratch bound remain. `finish`
requires the same exact nonempty Op and whole completed activation Step.
It returns retained `Booted` resources, not initialized weights or model Ready.
Cancellation drains accepted protocol work; unknown publication retains its resources.
Only actual reset may justify recovery after uncertainty. The first refusal
retains its mechanism error, original tape offset/op/part and any live reply
length/first differing byte before the Device error conversion; observation
neither retries nor releases the original scratch or hardware ownership.

`identity::Allocation` retains the acknowledged channel's INST extent.
During the idle handoff, `Space` uses `enable_replay` on compute channels:
only PDBs matching the private root acquire TEX/GCC replay bits, with actual
write/flush/readback before fault attribution. This includes both priority
channels and matching subcontexts; it preserves the existing root and format.

### Hand off a live GPU within the same guest

The serialized owner can replace its scheduling policy without a PCI probe,
GPU reset or bootstrap replay. The owner keeps the original `Restore`, channel
registry, MMU and all their mappings. This operation is opt-in. Ordinary boot
and incremental `replace_schedule` calls do not request a handoff.

The serving loop accepts `POST /modelos/control/gpu-handoff` with an empty
body. Stop sending work first. A response of `{"gpu_handoff":"queued"}`
means the owner will check for idle channels and device users between passes.
Read `GET /modelos/control/gpu-handoff` until `complete`, `busy`, `unavailable`
or `failed`. Only one request can run at a time. This rebinds the GSP queue
and republishes the current compute priorities with the owner's preemption
policy. It does not replace the guest or load new code.

While queued or running, the service pauses admission and model work.
Health and handoff status remain available. New model requests and duplicate
handoff submissions receive HTTP 503. A refusal before publication returns
`busy` or `unavailable` and ordinary passes resume. If a control fails after
acceptance, `failed` keeps admission closed and resources pinned for recovery.
A pending reply keeps the state at `running`.

The service uses this sequence on the serialized owner.

1. Stop admitting new work. Drain the users of the GPU, including MMU and
   fault handling, COPY, transfers and peer I/O. Between passes call
   `let saved = restore.checkpoint(&channels)?;`. Every channel view must have
   collected its own releases. A pending schedule replacement or cache flush
   also returns `Busy`; advance the original operation and retry.
2. While submissions remain stopped, call
   `unsafe { restore.begin_handoff(&channels, &saved, preemption)?; }`.
   The owner compares the checkpoint with current channel positions and
   bootstrap facts, prepares the complete schedule and checks the live GSP
   ring registers against its owned cursors. A refusal leaves the original
   queue and schedule in place. Success binds the same ring in place and
   holds the new schedule, without sending a control yet.
3. On each subsequent owner pass call
   `restore.poll_with_preemption(preemption)?`. A false result means the
   handoff still owns the queue. Resume normal submissions only after true.
   The first post uses the saved next sequence. A failed post or reply
   retains the resources for recovery. Do not start a second handoff or
   assume that an accepted control can be undone.

An opaque `Checkpoint` retains the ring address and positions, RM handles, channel
allocations, compute geometry and acknowledged modes in `GpuResume`. The
in-guest path keeps the same channel views and uses their outstanding counts
as the release proof. Checkpoint cursors omit release addresses because
drivers can recycle a release word immediately after collection.

The separate low-level `Booted::record` and unsafe `Booted::resume` interfaces
support a caller that can preserve every required mapping and final release
word. Bind fresh ports with `Mapped::resume_at` before resuming. Rebuilding
a used channel with `Context::inherit` requires its saved USERD put and a
matching aligned release word, including when the put wrapped to zero.
`Cursor::FRESH` is reserved for a never-used channel. An in-guest checkpoint
alone cannot rebuild the registry in another image.

The host tests simulate BAR registers and DMA. Firmware acceptance on a
physical GPU and replacement of the guest image require separate validation.

Depends on the original Memory Object pins and coherent RAM aliases, actual
PCI/BAR claims, wall-clock and exact-width PCI ports, the sole GSP Queue, the
shared MMU PRAMIN aperture mechanism and Engine Step. Private VAS scope comes
from actually posted typed requests and successful live replies. Recorded
expected bytes are compared with live RX; they are never the RX source.

Run `cargo test --manifest-path os/Cargo.toml --test gpu_bootstrap --test gpu_gsp
--test gpu_mmu` with `CARGO_TARGET_DIR=/workspaces/core/mtp-build/cargo` and the
Workspace's canonical build leases. These CPU checks use explicit simulated
BAR/DMA/clock/firmware. Real boot still needs platform resource import,
clock/PCI providers and entry construction; code/weight/KV activation follows.

Named op33 carries the original device identity/BDF/BAR bases/capacity.
`hardware::windows` checks the original tape against actual PCI resources and
returns only its required page-rounded windows, including channel doorbells.
It admits ranges before mapping and does not emulate hardware writes. Legacy
tapes remain readable, but cannot be claimed by a physical resource factory
without those facts. NativeContext v2 stays exactly 288 bytes.

The earlier exclusive full-VRAM BAR1 takeover required a separate producer
input, independent of NVMe. Current CPU code upload instead observes the
actual BAR1 bind/PDB through Space, preserves every inherited occupied slot,
and maps only owner VRAM into free intervals. Its complete mapping and first
module execution are queued for the unified device check; see
`docs/design-status.md`. The source investigation below records the exclusive
takeover boundary; it does not describe the new shared-root CPU layout.
At `095e1e7eb`, `kernels/capture/replay.py:480–482` emits op31 only for the
private VAS; `execution::Program::parse` imports that Domain and op33 Facts,
and `Booted::domain` returns the same private root. Neither record carries
the BAR1 instance, its PDB/format, retired old mappings or relinquished BAR1
management. Completing this bootstrap Step and the initial runlist replies
does not supply those missing facts.

The retained NVIDIA source (`nvidia-capture`, `229880ff`) separates these
operations: `gpu/bus/arch/maxwell/kern_bus_gm107.c:5054–5124` initializes the
BAR1 instance from the BAR VAS, flushes it and rebinds it;
`gpu/bus/arch/hopper/kern_bus_gh100.c:2812–2907` writes LOW before HIGH and
waits for both pending and outstanding to clear. That bind completion says
the hardware fetched the instance, not that GSP's BAR VAS relinquished its
mappings. `gpu/bus/kern_bus.c:769–829` instead patches CPU-RM's walker to
GSP's `bar1PdeBase` and invalidates the shared BAR VAS. The BAR1 address
query `NV2080_CTRL_CMD_INTERNAL_GPU_GET_PF_BAR1_SPA` returns a physical
address, not an ownership transfer. No relinquishment command was found in
the retained control headers or the current tape producer. This source
search does not establish that no such firmware facility exists elsewhere.

The GSP path does not supply the non-GSP driver's BAR1 exit sequence.
In nouveau's [GSP BAR implementation](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/nouveau/nvkm/subdev/gsp/rm/r535/bar.c),
`r535_bar_bar1_fini` and `r535_bar_bar1_wait` are empty;
`r535_bar_bar1_init` replaces its root backing with `gsp->bar.rm_bar1_pdb`.
The older [gf100 implementation](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/nouveau/nvkm/subdev/bar/gf100.c)
creates its own instance/VMM and clears the bind enable at fini. Those are
different ownership paths, not a GSP relinquishment procedure.

There are also continuing host BAR1 users to account for. Retained NVIDIA
`gpu/fifo/arch/hopper/kernel_fifo_gh100.c:121–144` maps the VF register page
through BAR1; `gpu/bus/arch/turing/kern_bus_tu102.c:448–493` reserves BAR1
space for doorbells, USERD, console and mailboxes alongside static VRAM.
ModelOS keeps the producer's doorbell in `device/channels.rs`, and
`channel.rs` writes it on every submission. The producer must establish
whether that actual doorbell lies in BAR1 and preserve or replace its mapping
before an identity VRAM window replaces the old layout.

The documented Hopper bind uses VF-relative LOW `0xf60`, HIGH `0xf64`
(BAR0 VF base `0xb80000`); LOW holds mode bit 9, target bits 11:10 and
instance address bits 31:12. HIGH holds address bits 63:32. Prepare the
instance's VAS state, flush its writes and send a sysmembar, write LOW then
HIGH, then wait for LOW bits 0 (pending) and 1 (outstanding) to clear before
any BAR1 access. `kern_bus_gm107.c:5054–5124` and
`kern_bus_gh100.c:2812–2907` describe this sequence; the generated VF HAL routes
Blackwell's bind to that GH100 implementation. The wait completes the bind,
not old-client retirement or firmware ownership transfer.

`UPDATE_BAR_PDE` (RPC 70) includes a BAR1 enum, but the retained host and
nouveau callers demonstrate BAR2 updates only, not BAR1 release.
`gpu/gsp/kernel_gsp.c:5853–5944` instead suspends and tears down GSP-RM;
that cannot be inserted as a local BAR1 exit while `Booted::replace_schedule`
still posts runtime controls to the same GSP queue.

The remaining producer input is an acknowledged BAR1 retirement/transfer,
or a takeover with the retained users accounted for and firmware management
settled. Its actual instance/PDB and walk format must reach Booted before
Space changes BAR1 PTEs. The current op31 private domain and schedule replies
do not provide it. The current segmented owner-only mapping preserves those
retained users instead of clearing or rebinding their root.

`gpu::device::Claim` supplies actual identity-checked UC BAR and exact-width
PCI ports to this interface. It retains partial ownership on failure and does
not grant bootstrap success. Its privileged path is not CPU-qualified by the
metadata fixtures; an actual entry caller/RAM/clock/Step is still required.
