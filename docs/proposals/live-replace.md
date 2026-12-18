# Proposal: replace the running ModelOS image in place while the GPU keeps running

Status: a proposal for the repository owner. Section 10 lists the decisions it asks for. File references are at commit `f13a0818d`. Stage 1 of the plan is open as #157 (changes requested on 2026-12-17) and has been tested on the host only. Nothing else described here has been built, and nothing has been run on a GPU. Numbers marked "estimate" are arithmetic on existing receipts.

## 1. Summary

Today a running ModelOS can change exactly one kind of code without a reboot: a policy object attached to an Instance. #151 (merged 2026-12-17) lets that path work under load, by installing an object attached during a Step at the next Step boundary.

Every other change needs the full cold cycle:
- a rebuild;
- a new QEMU process;
- a VFIO release, which resets the GPU;
- a GPU System Processor (**GSP**) firmware boot (the GSP is the processor on the GPU that runs NVIDIA's resource-manager firmware, GSP-RM);
- a full read of the model weights from disk.

This applies to the engine, the server, the models, and also the GPU driver code under `os/gpu`, the memory manager and the platform code.

This proposal adds one capability, called **in-place replacement**. The running ModelOS image receives a newly built image over its control port. It finishes its in-flight work and writes a small record of device state. It then jumps into the new image.
- QEMU keeps running and the GPU is never reset.
- GSP-RM keeps its context, the channels keep their rings, and the model weights stay in VRAM.
- The new image boots through its normal startup code, with two exceptions. It binds the live GPU instead of booting it. It reuses the weights already in VRAM when its own placement code asks for exactly the bytes that are there.

The case, in the order it carries weight (section 2 gives the details):
- **Coverage.** Of 4,551 commits since 2026-11-01 that changed OS code, 4,320 (94.9%) touch no file that would require a cold boot under the rule in section 4.6. Only 3 could use the policy-object path.
- **Below the driver.** 1,338 of those commits touch `os/gpu`, `os/memory` or `os/platform`, the code that user-space engine reload systems cannot change without a restart. 1,115 of them can take the in-place path.
- **Device resets.** In-place replacement causes 0 GPU resets per measured candidate, against 1 per cold boot. On this card a failed reset can leave the device reading 0xffff until the host reboots.
- **Time, against a fair baseline.** For the 27B model, the time from start to first token falls from 10.506–10.846 s (measured) to an estimated 1.6–3.7 s, and the teardown disappears. Against a cold baseline that runs the GPU continuously and builds outside GPU time, with a 25-second measurement and a teardown that takes no time (T = 0), a cold A/B arm costs an estimated 1.24–1.35× the GPU time of an in-place arm. The upper end of 2.48× holds only if the teardown takes its full 30 s. With a 600-second window the ratio is 1.01–1.06×. In the measurement chain of section 6, at T = 0, in-place replacement pays only from the second decision per session. The case therefore rests mainly on reach below the driver, avoiding GPU resets and coverage, not on speed.

**What is measured and what is not.** Every saving above is an estimate. The replacement time (R), the teardown time of a cold boot (T), the extra error that a replacement adds, and the drift over the real gap between measurements are not measured. Nothing has run on a GPU. The 1% error target covers 27B decode time per token only. It is estimated from 15 receipts whose windows were 2–4 s apart. Correction (2026-12-18): an earlier version compared it with a 1.7% spread across cold boots; that figure came from November Flash one-client windows of 5 requests and does not apply to 27B. Grouping the hourly 27B records in `results/bench` by unchanged `os/`, `models/`, `kernel/` and `kernels/` content gives a same-code spread between boots of 0.21–0.54% (5 groups of 6–12 boots), so cold boots alone resolve a 1% step with about 1–9 boots per arm. Precision is therefore not claimed as an advantage of in-place replacement; the case rests on coverage, reach below the driver, zero device resets and, with the KV option of section 5, a session that continues across the replacement. No 1% claim is made for 0.6B, for time to first token, or for Flash.

One device run decides it (stage 5, section 9): after one cold boot, the incumbent is replaced by itself 9–10 times, inside an existing 30-minute GPU slot. The benefit is falsified if any of these happens (r and d are defined in section 6.2):
- the median measured R is at least 7.0 s for 27B or 4.65 s for 0.6B. Then a session with a single decision loses to cold boots, and if R is at least the cold boot time plus T, no number of decisions per session wins;
- a null decision, the incumbent against itself, shows |r| > 1% (or |d| > 1.2%) at the real gap. Then the precision advantage is not shown;
- the level the incumbent measures after an in-place replacement differs from its level after a cold boot by more than the spread across cold boots. That is bias, not noise;
- any FLR or 0xffff read, GSP refusing the first control after a replacement, or more than 10% of replacements falling back to a cold boot. Then the mechanism itself fails, and the fallback design of section 12 applies.

**Motivation and contribution.** Evaluating agent-written candidates quickly and reusing weights already in VRAM are the motivation, not the contribution; engine-level systems already target both (section 8.3). The contribution is that the OS that is the GPU's only GSP-RM client replaces its whole image, including its own GPU driver, memory manager and page tables, while the firmware context, the channels and VRAM stay live and the new image re-binds the GSP queue at recorded cursors. The insight is that, with no host-side resource-manager object graph to rebuild, the device state after bootstrap reduces to a small record of device facts, so no per-version state-transfer code is needed (section 8.8).

The first step is open as draft #157. It lets `os/gpu` resume a booted GSP message queue and its channels from recorded positions, which is the step where this repository's 2026-11-01 K2 experiment stopped.

## 2. The case for the work

### 2.1 Where this sits in the RSI loop

The README says ModelOS "is designed for OS-level RSI (recursive self-improvement)" (`README.md:18`), and the design says it is "Built for fast change, so that agents can iterate the OS themselves" (`docs/design.md:24-25`). In that loop an agent changes the OS, builds it, boots it, measures it on the GPU, and then the change is accepted or rejected. The loop is only as wide as the set of changes that can reach a measurement cheaply. Today that set is policy objects: 3 of 4,551 OS-code commits since 2026-11-01 (section 3.1).

#151 argued for a different route to a wider set: split the engine, model and server code into units loaded at run time on a fixed base that owns the devices. That route covers at most the 2,126 commits (46.7%) that touch only `os/engine`, `os/model`, `os/server`, `models/` or `os/policy-*`, and it needs the single crate `modelos-core` split first (section 12). This proposal reaches further without that split, because it replaces the whole image instead of a unit inside it.

### 2.2 Coverage

The count uses `git log --since=2026-11-01 --no-merges --name-only` at `f13a0818d`, with files under `os/`, `models/`, `kernel/` and `kernels/`, excluding `*.md` and test files. A commit takes a cold boot if it touches a file in the cold list of section 4.6.

| Since | OS-code commits | Cold boot | In place, weights reused | In place, weights read |
|---|---:|---:|---:|---:|
| 2026-11-01 | 4,551 | 231 (5.1%) | 3,977 (87.4%) | 343 (7.5%) |
| 2026-12-01 | 1,679 | 137 (8.2%) | 1,346 (80.2%) | 196 (11.7%) |

These are upper bounds by path, because a candidate can still fail after it is classified.

### 2.3 Reach below the driver

Systems that reload an inference engine while GPU memory survives (RSInfer, Dynamo fast recovery and SwiftReboot; section 8.3) run as Linux processes. The NVIDIA driver and the CUDA context stay fixed underneath them, so they cannot change the driver, VRAM allocation, page tables or copy-engine routing without a restart. Our own gpu_ext work exposes scheduling and UVM decisions inside NVIDIA's driver as eBPF policy hooks (`docs/research/competitors.md:100`). It makes those decisions programmable; it does not replace the driver's code.

In ModelOS that code is `os/gpu`, `os/memory` and `os/platform`, and agents change it often. Of the 4,551 commits:
- 1,338 touch `os/gpu`, `os/memory` or `os/platform`, and 1,115 of them take the in-place path;
- 670 touch `os/gpu`, and 449 of them take the in-place path;
- 2,425 touch something outside the unit boundary of section 2.1, and 2,194 of them take the in-place path.

The rest of the GPU driver, the 221 `os/gpu` commits that take a cold boot, is the code that boots the device or interprets the device state carried across a replacement (section 4.6).

### 2.4 No device resets

Every cold boot releases the VFIO device, and the release resets the GPU. `docs/research/feasibility.md:142-162` records the RTX 5090 reset defect: after a failed function-level reset (**FLR**), configuration space is unusable and recovery requires a node reboot. One of the 2,346 rows in `results/index.jsonl` that record `vendor_after` shows 0xffff (line 4604), after which the launcher writes STOP (`eval/guest.py:830-831`). An in-place replacement does not release the device, so a candidate measured that way adds no reset.

### 2.5 Time, against a fair baseline

The fair baseline counts GPU time only (section 7): the GPU runs continuously, builds happen outside the GPU slot, and each A/B arm gets one cold boot. Against it:
- per arm, 27B, with a 25-second measurement and T = 0: 35.5–35.8 s cold against 26.6–28.7 s in place, a ratio of 1.24–1.35×. The full range of 35.5–65.8 s and 1.24–2.48× in section 7 is reached only if the teardown takes its full 30 s (estimates; section 7 shows how they are built);
- with a 600-second window the ratio falls to 1.01–1.06×;
- in the measurement chain of section 6, a decision saves an estimated 21.5–28.5 s plus twice the teardown time for 27B, but at T = 0 the chain pays only from the second decision per session;
- correction (2026-12-18): an earlier version said that reaching a 1% error with cold boots alone would take about 22–25 boots per arm, from a 1.7% single-window spread. That spread came from November Flash one-client windows and does not hold for 27B: the same-code spread between boots of 27B decode time per token in `results/bench` is 0.21–0.54%, so about 1–9 boots per arm suffice (n = 15.7 (s/d)^2 for a 1% step d). In-place replacement is not claimed to be more precise than cold boots. The 1% claim covers 27B decode time per token only, estimated from 15 receipts whose windows were 2–4 s apart; no 1% claim is made for 0.6B, for time to first token, or for Flash (section 6.5).

Two larger figures are not claimed here. The build itself (builder 32.896 and 31.624 s, `analysis/g485-preparation-20261203.md:94-103`) still runs; the in-place build only skips the XZ compression and the disk writes. And the median time from commit to GPU result reported in #151 (1.57 h, p90 6.63 h) is dominated by the once-an-hour GPU check rule (`docs/design.md:331-333`), which this proposal does not change.

## 3. Problem

### 3.1 The design promises run-time change; the code delivers it for policies only

The design says: "A general framework that is easy to extend at run time (399): a new model is data, and new policies and kernels join a running system without a rebuild" (`docs/design.md:112-114`). It also says "A policy is loaded into a running Instance and attached to its hooks" (`docs/design.md:155-156`).

The policy loader loads one ELF object that "imports nothing" (`os/engine/policy/loaded.rs:10-11`). The relocation resolves against an empty scope (`loaded.rs:156-160`). Attaching is refused while a Step is in flight (`os/engine/objects.rs:847-849`). A Step is one submission of GPU work for one model Instance.

Counting commits since 2026-11-01 shows how little this path covers. The count uses `git log --since=2026-11-01 --no-merges --name-only`, with files under `os/`, `models/`, `kernel/` and `kernels/`, excluding `*.md` and test files. It finds 4,551 commits that changed OS code. Only 3 touched nothing but `os/policy-*`.

Of the same 4,551 commits:
- 670 touched `os/gpu`;
- 533 touched `os/memory`;
- 292 touched `os/platform`;
- 2,126 touched only `os/engine`, `os/model`, `os/server`, `models/` or `os/policy-*`.

### 3.2 Every other change pays a full cold boot, including a GPU reset

The 27B cold start on the benchmark host measured 10.506–10.846 s from QEMU start to the first HTTP token over five samples (`analysis/27b-cold-start-comparison-20261203.md:68-74`). The sample whose total equals the median (10.627 s) breaks down as follows (`:34-44`, `:59-64`):

| Phase | Seconds |
|---|---:|
| QEMU initialization before resume | 3.957 |
| Resume to ModelOS entry (firmware, EFI stub, decompression) | 0.807 |
| Entry to Image metadata (disk controller start) | 0.107 |
| Image metadata to GPU boot start (System payload reads) | 0.441 |
| GPU boot start to SERVE_READY | 1.954 |
| SERVE_READY to first disk acceptance | 0.022 |
| Weight disk window, 21,234,802,688 bytes | 2.420 |
| Last disk fence to work_data_ready | 0.849 |
| Admission and reply | 0.072 |

After each guest, the launcher sends QMP `quit` and waits up to 15 s, then up to another 15 s. It then copies the writable disks (`eval/guest.py:796-811`). The real duration of this teardown has not been measured.

The VFIO release that follows resets the GPU, with the risk described in section 2.4.

### 3.3 Why the existing approaches cannot get there

**Making the engine a loadable unit**, beside policy objects, meets three problems:
- Engine state lives in engine-defined Rust types. `os/engine` alone is 16,204 lines, 4,065 of them tests.
- The loader resolves no imports, so a loaded engine could not call the code that owns the devices.
- Nothing about it has been measured.

It would also require splitting the single crate `modelos-core` (`os/Cargo.toml:1-7`). It would cover at most the 2,126 engine-side commits, not the changes below the engine.

**This repository's own kernel-replacement experiments** stopped short:
- K1 re-initialized the GPU after the replacement. Its pause medians were 6.030 and 6.138 s (`docs/history/design-2026-11-01.md:1098`).
- K2 tried to keep the running GPU context. NVIDIA's kernel driver refused to start because GSP was already running: "unexpected WPR2 already up, cannot proceed with booting GSP" (`:834`; `git show 69ee0f8b4^:docs/gpu-serve/kexec.md`, lines 165-203). That record names what was missing: a driver-owned ABI for the GSP queue's memory and positions, and "a matching RM attach entry. Numeric handles alone do not supply this" (lines 195-202).
- The later resident run continued a running GPU kernel. It had no control plane, and it kept about 15 GiB of old memory unusable (quarantined) until QEMU exited (`results/archive/experiments/gpu-kexec/runs/resident/README.md:23-32`, `:150-151`).

**User-space engine reload systems** keep the NVIDIA driver and the CUDA context fixed:
- RSInfer (arXiv 2612.05815, preprint; the paper states that its code is public);
- Dynamo fast recovery (arXiv 2609.25451, preprint; its GPU Memory Service is released open-source software in the ai-dynamo/dynamo repository);
- SwiftReboot (arXiv 2612.16000, preprint).

Code below that line, which in ModelOS is `os/gpu`, `os/memory` and `os/platform`, cannot change without a restart in those designs.

## 4. Design

### 4.1 Terms

- **In-place replacement.** The running ModelOS image loads a new ModelOS image into guest RAM and jumps to it. The QEMU process, the VFIO device assignment and the GPU's firmware state all stay as they are.
- **Cold boot.** Today's path: a new QEMU process, GPU reset, GSP firmware boot, weights read from disk.
- **Handoff record.** A small fixed-layout structure the old image writes and the new image reads. It is the only data passed between versions.
- **Weight reuse.** The new image takes over weights that are already in VRAM instead of reading them from disk.

### 4.2 Why ModelOS can keep the GPU running across a replacement

After bootstrap, ModelOS sends GSP messages at only three places:
- the bootstrap tape (`os/gpu/bootstrap/execution.rs:272`);
- the schedule controls (`:620`);
- one cache-flush control (`:650`).

The runtime controls are runlist scheduling policy, interleave level and preemption mode (`os/gpu/rm.rs:1-30`). So the host side of the GPU control plane consists of:
- the queue's location and positions (`os/gpu/gsp.rs:140-147`);
- the next message sequence number (`execution.rs:485`);
- the numeric handles acknowledged during bootstrap (`os/gpu/bootstrap/schedule.rs:25-31`);
- each channel's ring position.

ModelOS keeps no host-side copy of the resource manager's object graph. NVIDIA's kernel driver does, and that is what K2 could not carry. Whether GSP-RM accepts messages from a new host image at the carried sequence number is the one question that only the GPU can answer (section 9, stage 5).

### 4.3 Contents of the handoff record

The record is `#[repr(C)]` with fixed-width fields. It contains no engine type and no digest. It has a header and three parts.

**Header:** a version, the number of in-place replacements since the last cold boot, and the guest tick rate. Carrying the tick rate lets the new image skip clock calibration (`calibrate_tsc`, `os/platform/processor.rs:321`), so every image in a measurement chain reads time at the same rate (section 6).

**GPU part:**
- the GSP queue address and its two positions;
- the next sequence number;
- the client, subdevice, channel-group and channel handles;
- each channel's acknowledged allocation and preemption mode;
- the compute geometry;
- the BAR addresses;
- for every channel, its producer position (GP_PUT in USERD at offset 0x8c), plus the address and expected value of its last completion word.

The channel layouts themselves are not recorded. The new image parses them again from the same bootstrap Program payload (`execution.rs:79-102`).

**Address-space part.** The page-table intervals that bootstrap created, for the compute address space and for the BAR1 and BAR2 windows (PCI windows through which the CPU reaches GPU memory, each with its own GPU page tables).

**Memory rows,** each a physical range:
- the boot arenas: the GSP queue, channel rings and page-table roots that the GPU is using, listed in the System Image catalogue;
- the record's own pages;
- the weight ranges in VRAM, with where their bytes came from: disk, part, file offset, length, and the tier and size the placement code requested;
- the old image's runtime page-table pages and its GPU fault-ring memory. These are held only until the new image has cleared them.

### 4.4 Steps in the running image

These steps run on the owner core between engine passes, where `attach_policy` already runs (`os/engine/owner/mod.rs:203-206`):

1. The harness uploads the new image in chunks of at most 4 MiB (`BODY_BYTES`, `os/server/http.rs:30`) to new routes under `/modelos/control/`. It then requests the replacement.
2. The image stops admitting requests and waits until no Instance has a Step in flight (`objects.rs:847`).
3. It stops the GPU fault ring (`FaultBuffer::stop`, `os/gpu/fault_buffer.rs:126`) and the access counters (`Events::pause`, `os/gpu/device/events.rs:72`). Both write guest RAM that the new image would otherwise reuse (`events.rs:56-65`).
4. It writes the handoff record.
5. It resets every emulated I/O device that writes guest RAM:
   - virtio-net and virtio-blk get status 0, the same register write the NIC driver uses (`os/nic/mod.rs:124`);
   - the NVMe controller is disabled.

   GPU bus mastering stays on, because clearing it broke continuation in the resident run (resident README, lines 40-45).
6. It copies the new image's loadable segments to a RAM range away from the running image and zeroes its bss.
7. It stops the other cores. A short assembly routine (about one page) switches to an identity-mapped page table and jumps to the new image's 64-bit entry point, passing a copy of the boot parameters that points at the record.

### 4.5 Steps in the new image

- **Memory.** Immediately after it admits RAM from the firmware memory map, and before its first allocation (`os/platform/entry.rs:84-120`), the new image reserves every range in the record. Without this, the heap could land on the live GSP queue. In a cold boot the arenas are imported later, at the System stage (`os/engine/boot.rs:131-159`, `os/image/boot_memory.rs:57-59`), which is safe only because nothing in them is live yet.
- **Disk.** Disk and System startup run unchanged. The System payloads it reloads are never arenas (`os/platform/system/initialize.rs:129-130`, `:161`).
- **GPU device claim.** The new image checks the device identity as today (`os/gpu/device.rs:61-66`). It skips the PCI command clear (`device.rs:94`) and the BAR sizing writes (`os/pci.rs:160-171`).
- **GSP queue.** It binds the live queue at the recorded positions. The existing `Queue::after_ring_init` already accepts positions and refuses if they differ from the hardware registers (`gsp.rs:156-180`). A host test already binds it at positions 62 and 62 (`tests/gpu_gsp.rs:100`).
- **Schedule controls.** It then posts the complete initial schedule again, from its own build settings (`os/gpu/device/restore.rs:109-114`, `os/engine/policy/schedule.rs:46-51`), followed by one cache flush.
- **Channels.** A channel is accepted only if its producer position equals the recorded one and its last completion word holds the recorded value. The completion word is the GPU's own proof that it consumed every earlier entry, the same argument the code uses today (`os/gpu/channel.rs:195-197`). Blackwell does not publish the consumer position (`channel.rs:82`).
- **Page tables.** The new image walks the GPU page tables and clears every directory entry outside the recorded bootstrap intervals (compute, BAR1, BAR2). It issues one full invalidation (`os/gpu/page_tables/mmu.rs:61-75`) and only then frees the old image's page-table pages.
- **Weights.** For native Images, the upload stage (`os/image/activation/upload.rs:193-378`) compares its own disk ranges and its own (tier, size) requests (`upload.rs:152-169`) with the recorded ones.
  - If they match, it takes over those VRAM ranges and skips the copies. ModelOS already skips copies for weights that stay resident (`upload.rs:203-212`, `:540-574`).
  - If they do not match, it places and reads the weights as in a cold boot, and counts a miss.
- **Everything else** runs the cold code unchanged: kernel modules, resources, KV, prefix caches, tier state, policy objects.
- **Failure.** If the new image does not report ready in time, or panics, the harness tears the guest down and cold-boots it. Every such fallback is counted.

### 4.6 Which changes take a cold boot

The decision is made on the host before the build, from `git diff --name-only` between the running image's commit and the candidate. The reason is recorded with the result.

A candidate takes a cold boot when it touches any of these:
- GPU bring-up and device claim: `os/gpu/bootstrap*`, `os/gpu/device.rs`, `os/gpu/device/restore.rs`, `os/pci.rs`;
- boot and kernel configuration: `os/boot/`, `kernel/modelos.config`, `kernel/configs/`, the kernel patches;
- code that interprets device state carried across the replacement: `os/gpu/gsp.rs`, `os/gpu/channel.rs`, `os/gpu/device/channels.rs`, `os/gpu/page_tables*`, `os/gpu/device/space.rs`, `os/gpu/device/events.rs`, `os/gpu/fault_buffer.rs`, `os/gpu/access.rs`, `os/gpu/notification.rs`;
- the handoff record and jump code.

It also takes a cold boot when its cargo features or compiler flags differ, or when its build would rewrite the boot disk or a model disk.

A candidate is replaced in place but reads its weights from disk when it touches the weight placement and upload code: `os/image/activation/{upload,body,residency}.rs`, `os/memory/state/kv.rs` or `os/disk/weights.rs`. All other candidates are replaced in place with weight reuse.

Applied to the commits counted in section 3.1, this rule gives the classes in section 2.2.

**The agent learns the path before it pays for a build.** The classification is reported to the agent that wrote the candidate, before the build: the path (cold boot, in place reading weights, or in place reusing weights) and, for a cold boot, the first file, feature or flag that forced it. The result row records the same path and reason. This shape is not new. DeepSeek Harness gives every configuration or plugin change a result whose `application` is `applied`, `restart-required`, `overridden` or `failed`, names a `restartReason` for every `restart-required`, and has its agent-facing tool append a next-step sentence when a change is not plainly applied (deepseek-harness at commit d87fa15, `packages/boot/plugin-manager/README.md:128` and `:156`). DeepSeek Harness decides at apply time, from whether the profile runs hot reload, from per-field metadata and from a comparison of module records by inode, size and modification time. Here the decision is a path rule on the diff, made on the host before the build, and it computes no digest.

### 4.7 Build and harness

`tools/build.py --warm` runs the same cargo build and runtime link as today (`tools/build.py:232-307`). It then runs `make vmlinux` instead of `make bzImage` (`:328`). It skips the XZ compression (`kernel/modelos.config:54`) and the disk writes.

The in-place path therefore boots exactly the `vmlinux` that the cold path's bzImage contains. One build directory and one image remain (`AGENTS.md:8`, `:13`). The incoming image exists only in guest RAM.

`eval/live.py` starts one guest through `eval/guest.py` and does the following:
- records the size and modification time of every attached disk, and cold-boots if they change;
- replaces the image;
- runs the existing measurement windows;
- writes result rows that state the path taken and its reason (section 4.6), the stage times and the reused and read bytes.

The cold suite stays unchanged and remains the reference.

## 5. How the three problems are addressed

**Passing state between versions.** No engine-defined state crosses a replacement. The record holds what the GPU and the disks define: queue and channel positions, handles, physical ranges, and where weight bytes came from. A changed struct, a new field or a new placement algorithm in the new image cannot misread old state, because the new image rebuilds all of it. What is given up on purpose:
- live requests (drained first);
- KV and prefix contents, unless the KV option below is enabled;
- expert usage counters;
- tier measurements;
- attached policy objects (the harness attaches them again).

**Option: carry the KV of live sessions across a replacement (asks the owner, section 10).** The rule that no engine-defined state crosses a replacement can be relaxed for one kind of state, under the same exact-match rule that weights already use. The old image drains the requests to a Step boundary, writes into the record the physical ranges of each session's KV pages and the KV layout descriptor of its model (layer count, head geometry, page size, element type), and leaves those pages in VRAM. The new image reuses a session's pages only if its own layout descriptor for that model is byte-for-byte the one in the record; otherwise it drops them and the session is prefilled again, as today. No conversion code exists, so a changed layout can only cost a prefill, never a misread. Benefit: a 48,064-token session no longer pays a prefill of about 8.5 s after a replacement (estimate from existing 27B prefill receipts), and the demonstration "the model rewrites the driver beneath it, ModelOS replaces itself, and the session continues from the same token" becomes possible. Cost: about one page-range list per session in the record and one comparison per model in the new image.

**Linking code into a running kernel.** Nothing is linked into a running image. The new image is the ordinary static kernel link. The policy loader's rule that a loaded object imports nothing stays as it is.

What remains open is whether the trimmed `head.S` accepts a physical load address other than the default. `CONFIG_RELOCATABLE=y` (`kernel/modelos.config:330`) and the physical-offset handling in `os/platform/envelope.rs:101-107` suggest it does. `head.S` is not in this repository, so stage 4 tests it in a CPU-only guest. The fallback is to copy the new image over the default load address before the jump.

**Measurement.** Two earlier unknowns no longer matter: the compile time of a separate loadable unit (there is none) and the 27B park and wake time (nothing is parked). Existing receipts bound the remaining ones (section 7). Every replacement records its stage times. Stage 4 measures the jump on a CPU-only guest, and one 30-minute GPU slot measures the rest (stage 5).

## 6. Measuring a candidate after a replacement: the single-shot bracket

### 6.1 What a replacement keeps and what it resets

**What the new image shares with its predecessor:**
- the QEMU process and the guest RAM backing;
- the VFIO DMA mappings and the host IOMMU tables;
- the vCPU pinning;
- the GSP-RM firmware context and the channels;
- the bootstrap page-table roots;
- the reused weight bytes, which are byte-for-byte the disk ranges the new image itself asked for.

**What every replacement resets:**
- all engine state, rebuilt from defaults as in a cold boot;
- KV, the prefix cache and live requests, dropped (with the KV option of section 5, the KV pages of drained sessions are kept when the layout descriptor matches exactly);
- the GPU schedule controls, posted again from the new image's own settings;
- the GPU L2 cache (flushed) and the GPU TLBs (fully invalidated);
- every GPU page table beyond bootstrap, rebuilt;
- the network and disk controllers, reset and initialized again.

A change to GPU feature flags always takes a cold boot, so a candidate never runs under its predecessor's device settings.

**What is not reset:** host IOTLB contents, CPU cache contents and the GPU's temperature and clock history. In-place results are compared with in-place results, and cold with cold. A mixed comparison is recorded and labelled as mixed.

### 6.2 The chain and the bracket

This section replaces the repeated-alternation design of #152 (closed) and #153, which alternated the two arms many times in one session and repeated the comparison in further sessions. For 27B at its default block size that design costs an estimated 71.8 s per arm, against a cold-boot budget of 11.5 s per arm, so it is withdrawn.

**What is compared.** A decision measures the incumbent once and the candidate once, in one guest, inside a chain of in-place replacements I0, C1, I1, C2, I2, and so on. An I segment is a half-length measurement of the incumbent. A C segment is a full-length measurement of a candidate. Every segment, the incumbent's included, is entered by an in-place replacement, so both arms reach the GPU by the same path. Candidate Ci is reported as r_i = mean(Ci) / Î − 1. Here Î is the incumbent's level, interpolated linearly to Ci's window-centre time between I(i−1) and Ii. Each I segment serves the decisions on both sides of it, so a decision costs one incumbent measurement and one candidate measurement. The harness also records d_i = Ii / I(i−1) − 1, which is the incumbent measured twice. Both numbers are recorded as numbers, not as pass or fail (`AGENTS.md:37`).

**Why the candidate is bracketed by the incumbent.** The repository has 15 27B receipts with five back-to-back 128-token windows per request shape in one guest. They are `results/index.jsonl` lines 4087, 4132, 4226, 4404, 4422, 4433, 4543, 4630, 4635, 4640, 4643, 4648, 4650 and 4712, plus the 27B scene of `results/bench/20261203T050006Z-7e87b877c-modelos-g485.json`; the window order is in `eval/perf_client.py:169-175`.

When those windows are arranged as A then B, two windows each, the 95th-percentile A/A error on client decode time per token is 1.26%, 0.38% and 0.93%. The three shapes (batch, input, output) are (1,128,128), (1,2048,128) and (16,128,128). Two of the 15 receipts exceed 1% at the first shape.

Arranged as incumbent, candidate, incumbent with one, two and one windows, the same windows give 0.68%, 0.37% and 0.47%, with maxima of 0.99%, 0.48% and 0.61%. The token count is the same in both arrangements. The difference comes from level steps between windows, such as the −2.0% step between windows 2 and 3 of line 4712. No reading taken before a window predicts such a step, so the bracket runs for every decision.

### 6.3 Each segment

At the start of a session, run `eval/quiet-host.sh`, cold-boot the incumbent (not measured), and replace it with itself to get I0. Then every segment, I or C, does the same steps:
1. Drain the engine.
2. Replace the image in place, with the resets of section 6.1.
3. Keep the guest tick rate carried in the handoff record (section 4.3), so that no image re-calibrates its clock. Two boots once read guest time at 1.36x and 1.83x of host time, cause unmeasured (`docs/reports/boot-wake-floor.md:32-36`).
4. Attach the same policy object, fresh.
5. Warm up for 5 s, then discard the first window of every shape (two windows for 0.6B). In the receipts, the first window after the 5 s warm-up was off by up to +26.64% on 27B and by a median of −21.22% on 0.6B at batch 128.
6. Measure: C gets two windows per shape and I gets one. For 27B that is 15.7 s and 7.85 s, from median window lengths of 1.907, 2.137 and 3.805 s in the receipts.
7. Record the `/modelos_stats` CPU cycles and the host load average before and after the window.

The deciding outcome is client decode time per token on the host clock. Client time to first token is recorded as well. Candidates that must cold-boot go to the unchanged cold suite.

### 6.4 What is assumed, and how it is checked

- **PCIe link and IOMMU:** taken as equal in both arms, because both arms run on the same link, host ASPM policy and VFIO mappings.
  - Their absolute share is estimated at no more than 0.30% (link) and 0.02% (IOMMU) of a 27B token.
  - The check is the host's LnkSta and LnkCtl, read before and after the session.
- **PcieAuto link-rate probe:** irrelevant. It does not start at this commit, because `link` is 0 (`os/gpu/channel.rs:99`, `os/policy-default/src/lib.rs:163-165`).
- **Placement and GSP state after a replacement:** assumed at 0.1% each, and measured once in the verification run (section 9, stage 5).

### 6.5 Error

For 27B decode time per token, the within-guest bracket error plus the assumed 0.2% residual from the replacement gives an estimated 95% half-width of 0.88%, 0.57% and 0.67%. At the observed maxima it is 1.19%, 0.68% and 0.81%. These are estimates: the receipts give only 15 samples, with 2–4 s between windows instead of the 26–28 s of this protocol.

0.6B has three such receipts, all at batch 128, with a bracket maximum of 0.99%. No 1% claim is made for 0.6B, for time to first token, or for Flash, whose windows are not stationary (`results/index.jsonl:1244`, `:1285`).

### 6.6 Cost

With R the replacement time and T the teardown, the per-decision saving over a cold A/B pair with the same windows is 21.5–28.5 s + 2T for 27B and 10.8–15.8 s + 2T for 0.6B. The session opening costs 32.8–36.3 s + T and 22.3–24.7 s + T. At T = 0, the in-place chain wins from the second decision per session for 27B, and from the second or third for 0.6B.

Correction (2026-12-18): an earlier version said the cold pair cannot reach 1%. For 27B decode time per token it can: the same-code spread between boots is 0.21–0.54% (section 2.5), so about 1–9 cold boots per arm suffice. The in-place chain is therefore compared with cold boots on GPU time, device resets and session continuity, not on precision. R (estimated at 1.6–3.7 s for 27B) and T are not yet measured.

### 6.7 Verification

Stage 5 (section 9) already replaces the same commit by itself ten times. Nine of those replacements run in the pattern I0 C1 I1 C2 I2 C3 I3 C4 I4, with every image being the incumbent. This gives seven null decisions per shape at the real gap, four values of d, and nine measured replacement times. It costs 243–263 s + T for 27B and 162–184 s + T for 0.6B.

After that, every decision adds its d_i for free, and every rejected candidate adds a null at double the gap. When a model's null results do not support the budget, its decisions use the unchanged cold suite.

## 7. Cost compared with a cold boot

The fair comparison counts GPU time only:
- builds happen outside the GPU slot;
- the GPU is continuously available;
- each side of an A/B comparison (one "arm") gets either one cold boot or one in-place replacement;
- the hourly cadence of GPU checks (`docs/design.md:331-333`) is excluded. It is a scheduling rule, and this mechanism does not change it.

| Per arm, 27B | Cold boot | In-place replacement |
|---|---|---|
| Start to first token | 10.506–10.846 s, measured | 1.6–3.7 s, estimate |
| Teardown | QMP quit plus waits up to 30 s; not measured | none |
| VFIO release and GPU reset | 1 | 0 |
| 5 s warmup + 20 s window | 25 s | 25 s |
| Total | 35.5–65.8 s | 26.6–28.7 s |

The in-place estimate is built from three parts:
- The phases it keeps from section 3.2 add up to 1.489 s.
- Starting 7 application processors adds about 0.07 s (about 10.4 ms each, `os/platform/processor.rs:371-376`), plus the jump, the drain and the upload.
- Somewhere between none and all of the 1.954 s from GPU boot start to SERVE_READY, which the receipts do not split further.

Reading the weights from disk instead of reusing them adds 2.420–2.521 s.

With a 25-second measurement and a teardown that takes no time (T = 0), a cold arm costs 1.24–1.35× the GPU time of an in-place arm (35.5–35.8 s against 26.6–28.7 s). The upper end of 2.48× needs the full 30 s teardown. With a 600-second window the ratio is 1.01–1.06×. Section 6.6 gives the same comparison per decision for the measurement chain. A 30-minute slot holds 27–50 cold arms or 62–67 in-place arms. All of these are estimates, because the in-place time and the teardown are not measured.

This repository's own experiments point the same way, but only as an indication: the kernel replacement that re-initialized the GPU paused 6.030 and 6.138 s, and the one that left a GPU kernel running paused 0.475 s (the kexec.md cited in section 3.3, line 656). The two runs differ in more than GPU initialization.

## 8. How this differs from prior work

Run-time replacement of operating-system code is old, and every system below that does it ran on CPUs. The differences are in what is replaced, what crosses between versions, and which device state stays live. Each is stated by mechanism, followed by what is not new.

### 8.1 Theseus

Theseus (Boos et al., OSDI 2020) replaces running OS components, which it calls cells, one Rust crate each. A cell swap loads the new cells into an isolated namespace, checks dependencies in both directions, rewrites relocations and on-stack references, transfers state if necessary, and atomically moves the new cells in (Theseus paper, section 5). Swaps start when a maintainer commits to the repository, which triggers a build server that produces an evolution manifest (same section). Theseus trusts the Rust compiler and requires components to be written in safe Rust (section 8). Hardware-required state such as the GDT, TSS and IDT is kept in a key-value store called state_db (section 4.3). State-transfer functions are written by hand (section 5). The swap code in the Theseus repository says "Correctness not guaranteed … this responsibility is currently left to the caller" and looks up transfer functions by name under the comment "FIXME SAFETY: None" (`kernel/crate_swap/src/lib.rs`). Theseus is implemented on x86_64 and was evaluated on an Intel NUC; its paper does not mention GPUs, and its one device example swaps an Ethernet driver while keeping the network card's settings. It describes swapping "a large monolithic cell" as inefficient and impractical, and its 385 µs median downtime is for a fault-recovery case, not a planned update.

In-place replacement differs by mechanism:
- **Unit replaced.** Theseus relinks small cells into a running address space. This proposal replaces the whole image, the case Theseus calls impractical, and makes it workable by not relinking at all: the new image is the ordinary static link and boots through its own startup code. Nothing of the old image runs after the jump, so there are no on-stack references to rewrite.
- **What crosses between versions.** Theseus hands state over through transfer functions written for each change. Here no version-specific code runs: the record holds only device facts (queue and channel positions, handles, physical ranges, the disk origin of weight bytes), and the new image rebuilds every engine structure from defaults.
- **Device state.** Theseus keeps small CPU tables in state_db. Here the state that survives is on a coprocessor: the GSP-RM firmware context, the channels, the bootstrap page tables and gigabytes of weights in VRAM. A channel is accepted only when the GPU's own completion word proves it consumed every earlier entry.
- **What safety rests on.** Theseus relies on safe Rust so that a new cell is consistent with the cells around it. ModelOS code is not safe Rust: `os/engine`, `os/model`, `os/server` and `models/` contain about 770 non-test source lines with `unsafe` (`git grep -w unsafe`, test files excluded). In-place replacement does not need that guarantee, because the new image shares no Rust object with the old one; a candidate that fails before it reports ready costs one cold boot (section 4.5).

The setting differs too. Agents write the changes: 4,551 OS-code commits between 2026-11-01 and 2026-12-16, about 99 a day (4,551 over 46 days), and most candidates in a self-improvement loop are rejected. A replacement is a trial of one candidate, not an upgrade written and tested by a maintainer.

**Theseus code.** Theseus and ModelOS are both MIT-licensed (`os/Cargo.toml:5`), so its code could be copied with its copyright notice kept. In-place replacement uses none of it, because it links nothing into a running image. The part that would be worth copying is small: the dependency records Theseus keeps while resolving relocations and the rewriting of dependents on a swap (`kernel/mod_mgmt/src/lib.rs:2364-2376` and `:968-1032`, roughly 400 lines without the standard library together with the x86_64 relocation writer). It is relevant only to the loadable-engine fallback in section 12. Its byte copy of static data, its stack patching and its loader, which depends on Theseus's own file system, page-mapping types, thread-local storage and timer, do not fit ModelOS.

### 8.2 Enoki, Proteos, Ksplice, KUP, IncludeOS, and Linux KHO, LUO and VFIO live update

- **Enoki (EuroSys 2024)** upgrades Linux CPU schedulers with a pause of about 10 µs, by passing a typed state object from the old version to the new one; the two versions must agree on that object exactly. Here nothing typed by the engine crosses.
- **Proteos (ASPLOS 2013)** replaces whole processes on the MINIX 3 message-passing microkernel, using compiler-generated state transfer and hot rollback, with a median update time of 272 ms. Its only device-related mechanism remaps DMA buffers at state-transfer time; its text has no GPU, accelerator or CUDA mention.
- **Ksplice** patches object code when the patch does not change the meaning of persistent data structures.
- **KUP (USENIX ATC 2016)** updates a running Linux kernel by checkpointing user processes with CRIU, booting the new kernel with kexec and restoring the processes, with about 3 s of overall downtime. Its kexec step resets device state before booting the new kernel, so devices are reinitialised.
- **IncludeOS LiveUpdate** serializes all application state, boots the new image and deserializes it. This proposal boots a new image too, but serializes no software state.
- **Kexec HandOver (KHO) and the Live Update Orchestrator (LUO) in Linux** carry memory across a kernel switch, let DMA continue through the transition, and version their handover data with a `_COMPATIBLE` string. Preserving running devices needs per-driver support (`docs/research/feasibility.md:126-131`), and that review found no demonstration of GSP or CUDA state surviving. ModelOS is its own GPU driver, so the per-driver part is the record of section 4.3, and ModelOS performs the jump itself (`CONFIG_KEXEC`, `KEXEC_FILE` and `KEXEC_HANDOVER` are off, `kernel/modelos.config:201-203`).
  - Status: KHO was merged in Linux 6.16 and LUO in the 6.19 cycle ([LWN on KHO](https://lwn.net/Articles/1033364/), [LWN on LUO](https://lwn.net/Articles/1072531/)). VFIO live update is not merged. Its v4 patch series resets the device and disables bus mastering just before kexec ("VFIO resets the device, disables BME and restores the original state of the device", [v4 cover letter](https://lkml.indiana.edu/2605.1/06376.html)). Its [v3 cover letter](https://lkml.iu.edu/2603.2/16478.html) says the device "itself is not preserved in a fully running state across Live Update".

### 8.3 User-space engine reload systems

Three systems keep GPU memory alive while a user-space engine is replaced. Their papers are unpublished preprints, but code exists for two of them:
- **RSInfer** (arXiv 2612.05815) reloads logic units in 1.00–2.22 s while state units (weights, the KV pool) stay live in the same CUDA context. It restarts for microkernel edits and sticky CUDA errors, and every update except a live configuration toggle requires an idle engine. The paper states that its code is public; this proposal has not checked the repository.
- **Dynamo fast recovery** (arXiv 2609.25451) lets engine processes reattach allocations that survive an engine failure. Its GPU Memory Service, which owns the weights, is released open-source software in the ai-dynamo/dynamo repository on GitHub ([ai-dynamo/dynamo](https://github.com/ai-dynamo/dynamo)), so it is not only a preprint.
- **SwiftReboot** (arXiv 2612.16000) lets resources outlive engine processes and reuses, repairs or rebuilds them by their dependencies.

All three keep the NVIDIA driver and the CUDA context fixed, so they cannot change what lies below the driver (section 2.3). This proposal changes that code. By default it keeps less above the driver than RSInfer does: it drains requests and drops KV and prefix contents, where RSInfer keeps its state units. With the KV option of section 5 it keeps session KV as well, under an exact layout match. None of them replaces the driver, so they do not change the contribution described here.

### 8.4 This repository's own experiments

The 2026-11-01 kernel-replacement experiments (section 3.3) came closest. The resident run kept weights, code and KV in GPU memory across a kexec from Linux to ModelOS, with a median of 2.418 s from the kexec marker to the first new token and 3.715 s of full pause (`results/archive/experiments/gpu-kexec/runs/resident/README.md`). (Correction, 2026-12-18: an earlier version gave this run a 0.475 s pause; 0.475 s is the HANDOFF-to-first-new-token time of the separate TCP state-cost experiment, against 1.354 s on full Linux, `results/archive/experiments/gpu-kexec/runs/state-cost/README.md`.) It had no control plane, because constructing a fresh resource manager failed at the running-WPR2 guard, and its old allocations stayed quarantined until QEMU exited (`results/archive/experiments/gpu-kexec/runs/resident/README.md`). This proposal continues the GSP queue itself, so the new image can post controls, and it frees the old image's page-table pages once their stale entries are cleared.

### 8.5 Live update that keeps a device running, and other OSes that drive an NVIDIA GPU

These works keep device state alive across a replacement, or drive an NVIDIA GPU without NVIDIA's kernel driver. None replaces the OS that is the GPU's GSP-RM client while the firmware context, the channels and VRAM stay live. Status is given for each.
- **Orthus** (Zhang et al., ASPLOS 2019; published). It replaces KVM and QEMU underneath a running virtual machine and hands the VFIO file descriptors to the new QEMU. The IOMMU mappings stay valid, so passthrough GPU DMA "can continue execution without interruption". Downtime averages about 30 ms, plus about 30 ms for each additional GPU. The replaced layer sits under the guest; the guest's GPU driver is never replaced.
- **Windows WDDM driver hot update** (`DxgkDdiSaveMemoryForHotUpdate`; a released API, [Microsoft documentation](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/d3dkmddi/nc-d3dkmddi-dxgkddi_savememoryforhotupdate)). Before the GPU kernel driver unloads, it saves the information "required to continue running virtual GPUs after the driver is started again". This is the closest GPU case: the GPU kernel driver itself is replaced while virtual-GPU work survives. It is vendor-specific, covers virtual functions only, publishes no downtime, and does not replace a whole OS image.
- **llm.asm** (released, MIT licence, [GitHub](https://github.com/alesha-pro/llm.asm)). A bare-metal ring-0 OS that brings up GSP-RM and its own compute and DMA channels on an RTX 3090, and hot-reloads sandboxed bytecode apps that the model writes. It does not replace its own OS or driver image, and it does not re-bind the firmware queue. Because of it, this proposal does not claim that ModelOS is the first OS to drive an NVIDIA GPU through its own GSP-RM client.
- **Google IDPF live update** (talk at the Linux Plumbers Conference 2025, Live Update microconference; NIC only, no merged patches found). The next kernel's idpf driver skips the device reset and restores the HEAD/TAIL registers of the firmware mailbox instead of initialising them. It is the same idea as section 4.5's queue binding, at driver level, on a NIC; it carries no VRAM, compute channels or model weights.
- KUP (USENIX ATC 2016; published) and Linux VFIO live update (unmerged) are in section 8.2. Both reset the device before the new kernel starts.

### 8.6 Evidence that the stock NVIDIA stack cannot do this

- After a kexec, the GSP firmware and its WPR2 region survive into the next kernel, and the NVIDIA driver there fails with `NV_ERR_RESET_REQUIRED`; the workaround in that site-local patch is to unload the driver before kexec ([mxtools patch "mxgrub: unload NVIDIA driver before kexec reboot"](https://github.molgen.mpg.de/mariux64/mxtools/pull/559.patch)).
- nova-core, the Rust driver for NVIDIA GPUs, refuses to probe when WPR2 already exists: "WPR2 region already exists - GPU needs to be reset" ([nova-core unload patch series, v6](https://lore.gitlab.freedesktop.org/drm-ai-reviews/review-patch3-20260521-nova-unload-v6-3-65f581c812c9@nvidia.com/t/)).
- NVIDIA's driver documentation says that driver reload events "will result in reset of nonpersistent state" ([NVIDIA Driver Persistence](https://docs.nvidia.com/deploy/driver-persistence/latest/overview.html)).
- This repository's own K2 experiment stopped at the same WPR2 guard (section 3.3).

### 8.7 What is not new

- Hot replacement of OS code: Theseus, Proteos, Enoki, Ksplice.
- Device memory surviving a code change: Linux LUO, our own resident run, and the three engine-level systems above.
- GPU state surviving a replacement of the layer around it: Orthus (the hypervisor) and WDDM driver hot update (the host GPU driver, for virtual functions).
- An OS that drives an NVIDIA GPU through its own GSP-RM client and loads model-written code live: llm.asm.
- Re-attaching a live firmware message queue at saved positions instead of resetting the device: the IDPF talk, on a NIC.
- Evaluating agent-written candidates faster than a restart, and reusing weights already in VRAM: RSInfer, SwiftReboot and Dynamo's GPU Memory Service. In this proposal these are motivation, not the contribution.
- Rebuilding soft state instead of transferring it: Theseus permits soft state (section 4.3 of its paper).
- Waiting for submitted GPU work to finish instead of preempting it: NVIDIA's cuda-checkpoint does the same.
- Keeping GPU contexts alive because creating them is expensive: PhOS (SOSP 2025) measured context creation against data copying at "3.1 vs. 1.7 seconds".
- Updating weights inside a running engine: vLLM's level-2 sleep mode and SGLang's `update_weights` routes.
- Telling the caller, per change, whether it applies live or needs a restart and why: DeepSeek Harness (section 4.6).

### 8.8 What this proposal adds

The agent-candidate evaluation use case and weight reuse are motivation, not the contribution.

**Contribution.** The OS that is the GPU's only GSP-RM client replaces its whole image, including its own GPU driver, memory manager and page tables, while the firmware context, the channels and VRAM stay live, and the new image re-binds the GSP queue at recorded cursors.

**Insight.** With no host-side resource-manager object graph to rebuild, the device state after bootstrap reduces to a small record of device facts, so no per-version state-transfer code is needed. K2 and nova-core (section 8.6) show why Linux with the NVIDIA driver cannot do the same.

What follows from it:

- **What is replaced and what stays.** The whole operating system is replaced, including its GPU driver, memory manager and page-table code. The GPU firmware context, the channels and the VRAM contents stay live, with no device reset and no host-side resource-manager object graph to rebuild.
- **The only state passed between versions** is device positions, handles, physical ranges, and the disk origin of weight bytes. The new image reuses weights only when its own placement code asks for exactly those bytes.
- **Repeated replacements in one guest,** with the old image's memory reclaimed, so a chain of candidates can be measured without a GPU reset.
- **Evaluation.** Each agent-written candidate is replaced in place and measured against the incumbent in the bracket of section 6. The share of real commits that can take this path is reported.

### 8.9 Expected objections

- **Generality.** The design works only for an OS that is the GPU's sole GSP-RM client. A system that runs NVIDIA's kernel driver cannot use it.
- **Undocumented firmware behaviour.** It depends on GSP-RM accepting messages from a new host image at the carried sequence number, which NVIDIA does not document (section 11).
- **One GPU model on one host.** Every result would come from one RTX 5090 on one host.
- **Coverage is not a success rate.** The 94.9% coverage figure is a file-path rule applied to past commits (section 4.6), not a measured share of replacements that succeed.

Otherworld, ReHype and Microreboot, which reboot an operating system, a hypervisor or a component while keeping memory, have not yet been compared with this design. That comparison is needed before any of these points goes into a paper.

## 9. Staged plan

| Stage | What it proves | Size | Needs | Status |
|---|---|---|---|---|
| 0 | Split today's failing points by cause; measure teardown from existing launcher records; read the host's PCIe link state and ASPM policy | analysis only | no GPU | not started |
| 1 | `os/gpu` continues a booted GSP queue and its channels from recorded positions, and posts the full schedule again at the next sequence number | prod +199/−20; test +101/−3; doc +12 | host | done as draft #157, host-tested |
| 2 | The handoff record, including the guest tick rate, is reserved before the first allocation, and arena import takes over held ranges | prod about +230; test about +60 (estimate) | host | not started |
| 3 | Upload reuses VRAM weights only on an exact match, and counts misses | prod about +120; test about +50 (estimate) | host | not started |
| 4 | Drain, device resets, image staging, jump; 20 replacements in a CPU-only guest; `--warm` build; `eval/live.py` with the classification of section 4.6 | prod about +300 Rust, about +280 Python (estimate) | CPU-only QEMU | not started |
| 5 | Device claim without reset, clearing of stale page tables; then one 30-minute GPU slot | prod about +200 (estimate) | one existing GPU slot | not started |

**Relation to #151.** #151 (merged 2026-12-17) installs a policy object attached during a Step at the next Step boundary instead of refusing it. It stays the path for policy-only changes. After every in-place replacement the harness attaches the policy objects again, and with #151 that attach no longer has to find the Instance idle. No stage here depends on #151 being merged.

**Stage 1, #157 (draft, branch `feat/live-replace-gpu-resume`).** It adds `os/gpu/bootstrap/resume.rs`: a `#[repr(C)]` `GpuResume` with fixed-width fields, no engine types and no digest, `Booted::record`, and `unsafe Booted::resume`, which sets posting and cache to none so the resumed owner posts the full schedule again. `Mapped::resume_at(tx, rx)` binds the queue at recorded positions; the default stays (0, 0). `Context::inherit` takes a `Cursor`: `Cursor::FRESH` keeps today's rule that the producer position is 0, and a recorded cursor is accepted only when the producer position equals the recorded one and the completion word holds the recorded value. There is no production caller yet.

Its two tests are self-contained, because the fixtures they would naturally extend (`booted()` and the existing handoff test) need retained assets that hosts without them lack:
- `a_recorded_cursor_resumes_a_used_channel_once_its_last_release_completes` (`tests/gpu_native_handoff.rs`) failed first with `Busy` under the old rule. It passes, and the next copy-engine operation lands in ring entry 1 and rings the doorbell with token 29.
- `a_resumed_queue_posts_the_whole_schedule_at_the_next_sequence` (`os/gpu/bootstrap/execution_schedule_tests.rs`) failed first with `Unsupported`. It passes: the five controls go out in order at sequences 705–709, and `record` round-trips to next sequence 710.
- Binding at (0, 0) instead of the recorded positions fails the second test; removing the completion-word check fails the first.
- The library suite gives 661 passed and 12 failed against 660 and 12 on `main`; the 12 are the same tests on both sides and need retained assets. Warning counts are equal. `./modelos test unit` and the kernel (`no_std`) build were not run.

These tests show on a host that the step K2 could not take is a property of ModelOS's own driver, that the existing refusals stay, and that a resumed GPU runs under the new image's settings, not its predecessor's. They do not show that GSP-RM accepts the re-posted controls from a resumed owner, that the queue and channel positions survive an image jump, or that the completion word proves consumption on Blackwell copy and compute engines. Stage 5 does.

**Stage 4** also checks that the guest's `t=` against host time stays the same across the 20 replacements, which shows the tick rate is carried.

**Stage 5's GPU experiment:**
1. Cold-boot one commit with the 27B model and record the existing 128/1 request (token ID 17, text "2" in the cold receipt, `analysis/27b-cold-start-comparison-20261203.md:95-97`).
2. Replace the commit by itself 10 times. Nine of those replacements run as the verification chain of section 6.7: I0 C1 I1 C2 I2 C3 I3 C4 I4, every image being the same commit, with production segment lengths.
3. Replace it once with a commit that changes only a log string (weights reused), and once with a commit that changes `upload.rs` (weights read).
4. Finish with one cold boot.

Each step records its stage times, reused and read bytes, GSP positions and control replies, the first token and its agreement with the cold receipt, and `vendor_after`. Everything is recorded as numbers (`AGENTS.md:37`).

## 10. Decisions for the owner

1. **Test lines.** Stages 1–3 add tests for a capability that has none today, so net Rust test lines are positive. The template requires explicit approval for that (`.github/pull_request_template.md:11`, `:49`). #157 asks for +98 net Rust test lines.
2. **GPU cadence.** Stage 5 runs inside an existing hourly slot (`docs/design.md:331-333`). Whether to use in-place replacement to check more often is your decision; this proposal does not change the rule.
3. **One image.** The proposal reads "one image and one base" (`AGENTS.md:13`) and "Every product has one build output" (`AGENTS.md:10`) as allowing the incoming image to exist only in guest RAM during a replacement. Please confirm.
4. **No new gates.** The position and completion-word checks are device-safety refusals of the same kind as the existing ones (`gsp.rs:171-172`, `os/gpu/bootstrap.rs:137`). A refusal sends the candidate to a cold boot and is counted; it never decides whether a job passes (`AGENTS.md:37`).
5. **No hashing.** The design computes no digests. The classification of section 4.6 is a path rule on `git diff --name-only`, and the disk check compares sizes and modification times. Git commit IDs are used only as Git's names for the two sides of a diff, which `AGENTS.md:36` allows.
6. **Optional recovery stage.** Returning to the last good image when a candidate fails before it touches the GPU is a form of fault recovery. `docs/osdi/plan.md:147` (quote 185) defers fault recovery, so this stage is left out unless you lift that.
7. **KV across a replacement.** Section 5 adds an option to keep the KV pages of drained sessions under an exact layout-descriptor match. It relaxes "No engine-defined state crosses a replacement" for this one kind of state. Without it, a 48,064-token session pays a new prefill of about 8.5 s after every replacement, and the session-continuity demonstration is not possible.
8. **Paper.** Whether any of section 8 becomes a paper claim is the operator's decision (`AGENTS.md:18-19`). This proposal changes no paper text.

## 11. Risks, and what would send the work to the fallback

**GPU state the record does not cover.** The design assumes the device after bootstrap is fully described by the GSP positions, sequence number and handles, the channel positions, the bootstrap page tables and the boot arenas. Any of these would break that assumption:
- GSP-RM expecting host activity within a time limit;
- GSP-RM refusing messages from a new host image;
- device state the record omits.

The result would be a hang or wrong output, and a hang that needs a reset meets the reset defect in section 2.4. Two observations reduce this risk: no host image drains GSP replies during normal serving except while waiting for a control reply (`os/gpu/bootstrap/ports.rs:287-289` is the only caller), and the replacement gap is seconds long. Only stage 5 can rule it out.

**A bad candidate.** All candidates run in ring 0. A candidate that panics before it is ready costs one cold boot. A candidate that silently corrupts GPU memory shows up as wrong output in the next windows.

Any of these device outcomes in stage 5 would argue for the fallback in section 12:
- any replacement needs a GPU reset or reads 0xffff;
- GSP refuses the first control after a replacement;
- more than 10% of replacements fall back to a cold boot.

A first token after replacement that differs from the cold receipt is recorded as numbers (mismatches and first divergence), like every comparison with a reference (`AGENTS.md:37`). The coordinator weighs it with the rest of the record.

**Kernel entry.** The `head.S` load-address question, and DMA from emulated devices during the jump, are both settled in stage 4 without GPU time.

## 12. Alternatives considered

**Loadable engine on a fixed base.** Splitting the engine, server and models into a unit loaded at run time, on a fixed base that owns the devices, covers at most 2,126 of 4,551 commits; #151 made the case for it. It requires splitting `modelos-core`. It also needs either an in-guest linker or a host link against the running kernel's symbols. Both depend on symbol names to detect an incompatible base, and Rust symbol names do not change when a struct's layout changes.

This remains the fallback if stage 5 shows that GSP or channel continuity fails. It would then adopt this proposal's rule of reusing weights only on an exact placement match.

**A state arena with automatic migration of engine records.** This carries engine data across versions, which this proposal avoids entirely, and it carries the same linking problem.
