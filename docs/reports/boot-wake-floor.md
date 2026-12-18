# Boot and wake floors (cold start, QEMU memory, wake stages)

Observations only; no benchmark setting, no paper claim. Times are medians unless
stated. Host times come from `host_markers_after_resume_ns` and
`qemu_initialization` in `cold-start.json` / `guest/launcher.json`; guest `t=` comes
from the serial log (`os/log.rs` `stamp`, `os/platform/envelope.rs role_now_ns`).

## 1. Cold start, QEMU start to first token

`bench-cold-start-modelos-1795645466122989356` (Qwen3-0.6B, 5 fresh guests) and
`bench-cold-start-27b-modelos-1795645591936027780` (Qwen3.8-27B, 5 fresh guests).
Boundary: QEMU process start to the first exact HTTP token, guest RAM preallocated
32 GiB memfd, two VFIO devices, local NVMe.

| stage (host clock) | 0.6B | 27B | runs it (file:function) | floor / what it waits for | closing the gap |
|---|---|---|---|---|---|
| QEMU process start → QMP socket | 0.02 s | 0.02 s | `eval/guest.py` `Guest.start` (`subprocess.Popen`), `eval/guest.py:522` builds `memory-backend-memfd` | process exec + one memfd create | nothing to gain |
| socket → QMP greeting | 2.32 s | 2.42 s | QEMU device realize: memfd `prealloc=on,prealloc-threads=4` publishes 32 GiB, then 15 iothreads, nvme, virtio-net, 3 virtio-blk, 2 pflash, 2 `vfio-pci` | 8.39 M 4 KiB page faults (`minor_faults` 8,392,372; 34,394,992,640 B RSS) over 4 threads + 2 GiB QEMU overhead. Measured on this host: 32 GiB prealloc at 4 threads = **2.44 s** of the window; 1-8 GiB = 0.09-0.58 s; `prealloc=off` = 0.03 s | drop `prealloc` only if VFIO does not re-pin serially: see §2 |
| greeting → `qmp_capabilities` | 1.65 s | 1.69 s | same `start`: VFIO DMA-map of the whole RAM block, then `query-cpus-fast`/pin | **VFIO pins guest RAM**: 32 GiB at 4 KiB = 8.39 M pins. Measured at 32 GiB with the free USB VFIO group: prealloc on = 2.94 s total, prealloc off = **7.49 s** | 1 GiB hugetlbfs backing turns 8.39 M pins into 32 (unmeasured: no 34-page 1 GiB pool allocatable on this host while a guest ran) |
| capabilities → `ROLE_BOOT` (guest) | 0.87 s | 0.84 s | OVMF `BdsDxe` (`eval-boot.log`, firmware disk `/workspace/modelos/toolchain/../OVMF_CODE_4M.fd`), then `kernels/capture/image` entry | firmware fixed work: load the NVMe boot entry and hand off | QEMU `-kernel`-free boot; only a smaller firmware or a kernel-direct boot removes it |
| `ROLE_BOOT` → `image_metadata` | 0.17 s | 0.16 s | `os/platform/processor.rs` AP bring-up (`ROLE_AP parked`), `os/engine/boot.rs` `image_metadata` | 7 APs through the trampoline, PIT/TSC calibration | — |
| `image_metadata` → `phase=gpu_boot_restore` | 0.45 s | 0.44 s | `os/engine/boot.rs` (`ROLE_SYSTEM_IMAGE`, `ROLE_MODEL_SOURCE`, `ROLE_BOOT_PAYLOADS fenced_crc_complete`) | reads the Image header and the 1.38 GB model source at NVMe rate (`ROLE_MODEL_SOURCE bytes=0x52578000`) | — |
| `gpu_boot_restore` → `SERVE_READY` | 2.41 s | 2.16 s | `os/engine/boot.rs gpu_restore` (`ROLE_GPU_BOOTSTRAP fenced_complete`), `os/engine/image_activation/owner/mod.rs attach_gpu`, `os/server/text_binding.rs` (`ROLE_TEXT_INIT`), `os/server/stage.rs` prints `SERVE_READY` | GPU bootstrap restore fence + tokenizer build (guest-reported `ROLE_TEXT_INIT` 286 ms at 0.6B, 410 ms at 27B) + first Image admitted | the GPU restore fence is the 1.5 s item; it is the Image's own GPU state |
| `SERVE_READY` → first token | 1.05 s | 4.3 s | `os/image/activation/body.rs` (NVMe read, `ROLE_NATIVE_BODY disk_io_complete`), `os/image/activation/upload.rs` (`ROLE_NATIVE_UPLOAD dma_complete`), `acceptance.rs`, first decode round | 0.6B: 1.29 GiB read at 8.3 GB/s (166 ms) then 1.13 GiB to VRAM at 15.0 GB/s (81 ms). 27B: 21.5 GB read at 8.6 GB/s, 21.1 GB to VRAM at 8.9 GB/s | the two are serial; overlapping body read and upload is the 27B's item |
| **total** | **8.81 s** | **11.93 s** | | QEMU init 3.87 / 3.97 s, guest 4.95 / 7.96 s | |

Quote 475 asks for under 1 s from QEMU start to first token. QEMU init alone is
3.87 s and the guest reads and uploads 1.29 GiB + 1.13 GiB at 8-15 GB/s (247 ms)
inside a 4.95 s guest phase; the 1 s target is not reachable without both
(§2) and removing most of the 2.41 s GPU-restore-to-serve window.

Caveat, measured: the guest's own `t=` in these two jobs reads **1.36x (27B) to
1.83x (0.6B)** the host interval from `ROLE_BOOT` to `SERVE_READY`, while the RQ1
guests' `t=` agrees with host time to 0.3% over 12 min. The PIT calibration
(`os/platform/processor.rs calibrate_tsc`) is the same code in both kernels. Cause
unmeasured; every number above uses host markers, not guest `t=`.

## 2. Quote 478: guest RAM on demand

Launcher: `eval/guest.py:522`
`memory-backend-memfd,id=eval-ram,size={memory_mib}M,prealloc=on,prealloc-threads={len(HOST_CPUS)}`,
`memory_mib` = 32768 unless the build receipt asks otherwise
(`eval/guest.py:326`; `required_memory_mib` 32768 in both cold-start receipts).
`-S` until QMP `cont`, so all of it is inside the QEMU-init window.

Probes (`/tmp/probe_vfio.py`, `-S` to `qmp_capabilities`, pinned to 20-23, one
QEMU at a time, `vfio=1` = the free USB controller `0000:00:0d.0` in its own
IOMMU group, never the GPU; guest killed with `quit`):

| guest | backend | greeting | caps | system CPU | minor faults |
|---|---|---|---|---|---|
| 1 GiB | prealloc on, 4 thr | 0.089 | 0.118 | 0.37 | 266,905 |
| 2 GiB | prealloc on, 1/4/8/16 thr | 0.541/0.234/0.204/0.191 | 0.565/0.247/0.228/0.206 | | 529,070 |
| 4 GiB | prealloc on, 4/16 thr | 0.327/0.290 | 0.358/0.327 | | 1,053,418 |
| 8 GiB | prealloc on, 4/16 thr | 0.550/0.564 | 0.581/0.596 | | 2,102,096 |
| any | prealloc **off**, no VFIO | 0.013 | 0.025-0.047 | 0.01 | ~4,900 |
| 32 GiB | prealloc on, 4 thr, no VFIO | 2.436 | 2.449 | 8.73 | 8,394,273 |
| 32 GiB | prealloc off, VFIO | 0.014 | **7.488** | 10.18 | 8,394,355 |
| 32 GiB | prealloc on, VFIO | 2.164 | **2.942** | 12.09 | 8,394,354 |
| 8 GiB | prealloc off, VFIO | 0.014 | 1.887 | 2.48 | 2,102,313 |
| 8 GiB | prealloc on, VFIO | 0.563 | 0.931 | 3.33 | 2,102,308 |
| 4 GiB | prealloc off, VFIO | 0.014 | 1.086 | 1.44 | 1,053,642 |

What on-demand means with VFIO: a guest DMA writes physical addresses, so
`vfio-pci` maps the whole RAM block at realize (`vfio_container_dma_map`, visible
as the `-22` warning in every `eval-boot.log`) and KVM's memslots cover it; the
pin is not lazy per page touched by the guest. So `prealloc=off` moves the 32 GiB
of page work from 4 QEMU threads (2.44 s) into VFIO's own map loop, one page at a
time, and costs **7.49 s** — 4.5 s more, not less. Prealloc time is linear in guest
size (~76 ms/GiB at 4 threads) and thread count barely helps (one NUMA node).

Prealloc-off would also leave the guest faulting its own first workset: the 1.38 GB
model read and the 1.13 GiB upload touch fresh guest pages, so part of the saving
reappears after `cont`.

Launcher change and its expected saving:
1. Keep `prealloc=on` for a VFIO guest at 32 GiB (measured best), **or**
2. back the RAM with 1 GiB hugetlbfs pages: 32 pins instead of 8.39 M, and the
   memfd no longer has to publish 32 GiB through `MADV_POPULATE` at all — expected
   QEMU init ~0.1-0.3 s. Unmeasured: `hugepages-1048576kB` allocatable pool was
   0 on this host and 2 MiB pages could not be reserved (34 GiB requested, 349
   of 2600 granted) while the GPU queue held memory. This is the one change worth
   a GPU-queue slot: `-object memory-backend-memfd,...,hugetlb=on,hugetlbsize=1G,prealloc=on`
   plus a boot-time 1 GiB pool, or `memfd`+`hugetlb` with `reserve=on`.
3. Do not use `prealloc=off` with VFIO as the launcher builds it today.
4. `size`: the receipt already asks 32768 and both cold-start Images need it
   (0.6B guest `ram_total` 0x7fe0a7000 = 32 GiB); guest size is not the knob.

## 3. Quotes 475/478/479: wake stages without weights in VRAM

Receipts: `bench-rq1-count-6-modelos-1795846638875146452` and the other
`bench-rq1-count-*-modelos-*` jobs, `ROLE_IMAGE activation_stage` lines
(`os/image/activation/timing.rs`; written from `os/engine/image_activation/owner/mod.rs:196`
`activation_stage`, driven by `mark_stages` at :975; totals at
`ROLE_IMAGE activation_total` from the same function). Medians of wakes after each
instance's first activation, 0.6B instances 1/3/5/6, 8B instances 2/4.

These medians are from 2026-11-28 (a38b32dd0) and predate 01281747c (2026-12-03,
"Prepare activation modules beside tensor DMA": Code is prepared beside the
tensor upload, and a parked Code keeps its uploaded modules and only rebinds on
wake, `code.rs park`) and 7ddd3783a (2026-12-04, wake upload copies pipelined,
state save/restore in 1 GiB COPY chunks). The `activation_stage` lines they
read were removed in 95782bc2e (2026-12-01), so the table below cannot be
re-measured stage by stage on current code.

Current code, same kind of wake: `bench-rq1-count-2-modelos` instance 1
(Qwen3-0.6B re-woken while Qwen3-8B is present), `ROLE_LIFECYCLE park=0
initial=0`, wall = `end_ns - start_ns`, from `parts.RQ2.park_wake_samples` in
`results/bench/*.json`: median **317.2 ms**, n=14, 2026-12-05 to 2026-12-17
(12 jobs on modelos-g485, 2 on modelos-lab), range 295.9-650.8 ms. In every
sample `copy_ns` (summed copy occupancy, 375-1061 ms) exceeds the wall, so
the copies run concurrently. The 1.28 s total below used
`prepare_through_ready_owner_wall`; `ROLE_LIFECYCLE` runs from the owner's
`Timing::begin` to Ready. Both are owner-side wake walls, but they have not
been checked to be the same boundary.

| stage | 0.6B | 8B | moves / waits for (code) | floor, weights not in VRAM | what 100 ms needs |
|---|---|---|---|---|---|
| prepare | 10.0 ms | 71.8 ms | owner pass: channel, `ram_share`, body admission (`owner/mod.rs:2016` `native_upload_start`) | bookkeeping, ~0 | keep |
| upload | 394.7 ms | 618.2 ms | 1.21 GB (0.6B) / 16.40 GB (8B) from NVMe-backed body to VRAM (`upload.rs:1335 poll`, `ROLE_NATIVE_UPLOAD dma_complete` at `upload.rs:1408`); inside the stage: 67 ms admission before the first post, 83 ms copy, **244 ms after the fence** | 0.6B: 1.21 GB / 13.1 GB/s copy-engine probe = 92 ms; 8B: 16.4 GB / 8.9 GB/s measured = 1.84 s (13.1 GB/s → 1.25 s) | 0.6B: drop the 244 ms post-fence poll gap and 67 ms admission → ~100 ms, already at the copy floor. 8B: needs 164 GB/s, more than one PCIe 5.0 x16 (63 GB/s raw) |
| code | 449.4 ms | 1222.2 ms | module parse + driver load of 30 modules, 114 MB staging (0.6B; `ROLE_NATIVE_CODE ... staging_bytes=0x6cd83c0`), `code.rs:1058 poll`, `resume_native` :1000 | 114 MB at 0.25 GB/s: CPU-bound (cuModuleLoad per entry), not PCIe | must overlap upload, not follow it |
| state | 368.4 ms | 513.7 ms | KV reservation/restore 0.94 GB (0.6B) / 1.21 GB (8B) (`resources.rs:2583 poll`, `ROLE_NATIVE_RESOURCES entries_local_fenced`) | 0.94 GB at 13.1 GB/s = 72 ms; it is admission (VRAM share) plus copy | overlap with upload; or reserve in RAM (already does when over share) |
| acceptance | 10.4 ms | 9.8 ms | descriptor push 1.2 MiB (`acceptance.rs:359 poll`, `ROLE_NATIVE_ACCEPTANCE bound`) | ~1 ms at PCIe | keep |
| **wake total** | **1.28 s** (p50 1277.7) | **2.09 s** (p50 2086.9) | `ROLE_IMAGE activation_total ... prepare_through_ready_owner_wall` | 0.6B ≈ upload 92 + state 72 + code overlapped ≈ 165 ms; 8B ≈ 1.84 s | 0.6B: reachable with overlap; 8B: not without weights in VRAM or a delta |

Quote 479 (a parked model's weights do not stay in VRAM) is what makes the 8B's
floor 16.4 GB over PCIe: measured upload is 8.9 GB/s (1.84 s), the copy engine
does 13.1 GB/s RAM→RAM (`ROLE_COPY_PROBE link bytes=0x2000000`, 32 MiB in
2.1-2.6 ms), and the link is 32.0 GT/s x16. A 100 ms wake for the 8B therefore
needs 164 GB/s, or 260 ms if the copy ran at raw one-way PCIe rate; the 0.6B's
100 ms is a 1.21 GB stream at 13.1 GB/s (92 ms) with code and state overlapped and
the 244 ms post-fence poll gap removed. 8B p90/p99 (2.8 s / 4.9 s) are dominated
by admission waits (`ROLE_IMAGE wake_wait`, `ROLE_RAM_REFUSED`), not by bytes.

Unmeasured: 1 GiB hugetlbfs QEMU init (§2.2); a 32 GiB + GPU probe while the
GPU queue is idle (all VFIO numbers use the USB group); upload with state
overlapped. Code now overlaps the upload (01281747c); state is still started
after the tensor upload and Code rebind, on purpose (`code.rs bind_model`:
"Resources follows this tensor upload before initializing or restoring state"),
and its share of the current 317.2 ms is unmeasured.