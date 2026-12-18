# Design status: implementation, evidence and remaining gaps

Review date: 2026-11-29, after `542d8ac9b`; runtime evidence spans several
committed trees. This review replaces the obsolete 11-21/22 status, not
`docs/design.md`, the paper, benchmark settings or README. The active work
order and test checkpoints are in `docs/todo.md`.

Source-status update: 2026-12-02, `35aa8e6ea`. The conformance and serving
execution tables below use that source for row planning, Step sealing and
successor preparation. Historical observations keep their original versions
and conditions; this documentation update adds no device measurement.

The review uses source and existing receipts only. No new GPU scene or
measurement was run for it. The previously queued short-request run finished
before the review instruction: `bench-short-requests-modelos-1795965106505733299`.
Its result is included, not rerun. Old statements that composition only runs
in host tests, no MTP round exists, policies cannot load, or copy channels
have never carried a copy are no longer accurate. Conversely, host fixtures
and readable short outputs do not establish general design completion.

## 1. Conformance to every design section

| Design section | Current implementation and evidence | Remaining gap, why it remains, and general remedy / todo |
|---|---|---|
| §1 Goal and performance bar | All named model families have serving receipts. Some current results are worse than approved historical headline numbers. | A successful short request is not performance parity or full-context success. Earlier work followed individual failing scenes; source parity labels were mistaken for execution parity. Keep function, coverage and performance separate; items 18/19 after the design work. |
| §2 Workload semantics | Image, Instance, Request, Work, Step, Object, KV reservation and Version are real runtime objects in `os/engine/objects.rs`, `os/engine/step.rs`, `os/memory/state/`. | No new process abstraction is needed. Training has object/Step lifetimes (`os/engine/training.rs`) but no end-to-end forward/backward/optimizer serving workload; do not describe it as implemented training. |
| §3 No Linux, one Rust core | The guest uses the retained Linux early boot, Rust owner/runtime, polled NVMe/NIC, its own TCP, and original vendor CPU/GPU kernels. Python is build/evaluation code. | No contrary runtime Linux dependency was found in these paths. This does not mean no C/vendor ABI remains. Resource supervision outside the guest must still cover its real memory footprint. |
| §4 Activation is a Step | Body loads, DMA upload, Code and Resources use the activation Step and common owner, for native/graph and retained wakes. `os/engine/image_activation/owner/` retains deferred admissions instead of losing their tickets. | One activation Step still traverses costly serial CPU preparation and per-copy binding. Count-8 spends 42–43 s per Flash activation; nominal unification did not remove repeated work. Cache immutable layout/module facts, make retries idempotent, and pipeline dependencies within the same ownership model; items 4/18. |
| §5.1 Tokens catching up; capacity and row admission | `cabc564ee` removed `policy::step_plan` and the model `prefill_quantum` callback: the common `policy::batch::Planner` allocates useful and proposal rows once from `Runtime::program_facts`, `ReadyRequest`, `PassDemand` and `TokenBudget`. `2ad08cd72` moves candidate ordering and physical-pass admission into that planner. Capacity reservation remains separate. | Device checks 50 (`24a4a153c`) and 51 (`1286e62ab`) cover the earlier planner deletion in short-request and 27B scenes; the later `2ad08cd72` candidate-selection change is queued. Those receipts do not establish every mixed prefill/decode/MTP geometry or general schedule overlap. |
| §5.2 Two Program producers | `71a5acb94` reconnects the captured Flash producer under quote 137 ("两种路径应该都要支持"). Graph configuration defaults to `producer: "composition"`; `producer: "captured"` selects exact solo-window templates in bank zero. `ce7dd7f00` routes captured templates through `Sequence::import_captured`: the shared recorder owns rank ordering and declared worker waits, replacing the unused fixed-slot raw-PB encoder and Flash private replay loop. Both produce the same Recording/Storage and use the same Preparation, binding slot, Step and Join. Captured head IDs and the declared window residual feed the native readback/MTP frames; the shared GPU acceptance writes the original captured Commit input before its suffix. Image initialization supplies the common reset COPY path; the old table backup and reset controller are deleted. | Host recording, installation, submission construction and cached rebinding cover the retained 1/2/4/6-row capture templates. Prompt chunks, banked batches and unavailable capture shapes use composition. The requested single-client device comparison of both producers (fill, wait and time per token) is queued in `test-requests.md`; no new GPU result is claimed. |
| §5.3 Small Step descriptor, rows as data | `edbb35785` deleted the unused `Runtime::continue_round`, `RoundStage` and owner continuation scratch/callback; production builders already sealed their Steps. The owner uses `Runtime::seal_program_step`, then polls real GPU/COPY/worker tickets and calls `retire(CompletedStep)`. `63679c77a` connects `Instance::prepare_step` to production `prepare_program_step`, staging retained commands in the other charged slot while N runs. | Sealing one logical Step does not establish one compute submission for every shape. Check 50 covers the continuation deletion and Qwen serving; Flash failed during output/keep processing. Check 51 stops Flash before its first execution Step. The graph publication in `eec918865`, successor-preparation overlap and complete captured/composed A/B submission counts still need the queued device coverage; see the evidence boundary below. |
| §5.4 Image-declared Join | `os/model/join.rs` defines the Resident/Probe/Scan `Strategy` and borrowed `Table`/`Bank` policy views. Flash architecture/vocabulary and activation bind the keys, source assignments and Join bank; `runtime/prompt_body.rs` reads the published layer policy with `Composition::join_policy`. | Source acquisition and group work remain Flash-specific CPU peers declared in the sealed Step. A policy destination supplies no mapped/fenced source. Device coverage must include actual source and consumer drainage; items 5/9b. |
| §5.5 Versions and Commit(n_keep) | `os/memory/state/commit.rs`, `qwen3/execution/mtp.rs`, `qwen3_5/rounds.rs` and Flash Commit graphs implement target/draft/verify, accepted-prefix promotion and Version publication. The current model port seals these dependencies before execution and retires after drainage; earlier MTP receipts remain GPU/coherent-text evidence. | GDN still writes canonical state in place: an accepted failure retains the actual Program/writer/pins (`qwen3/execution/runtime.rs`, `in_place_failed`) rather than restoring the preceding Version. Full shadow/rollback semantics remain open. The current sealed paths need per-shape device submission and timing evidence; the older continuation description no longer applies. FP32 MTP beta versus ordinary BF16 decode remains a documented source difference. |
| §5.6 One object memory/tier service | Expert residency/cache geometry, copy and source slots are under `os/memory/tier/{resident,placement,migration,seed}.rs`; `prefix.rs` owns saved-state movement. The common object ledger charges VRAM and RAM. | Expert plan/fill and prefix transfer are still distinct controllers above the ledger. KV physical extents can split **within one tier**, but `state/kv.rs::reserve_from` tries whole VRAM then whole RAM. Cross-VRAM/RAM serving stalled in an earlier receipt and was withdrawn; unused VRAM beside RAM KV remains possible. Finish the general range/Mapping/attention contract before restoring mixed-tier placement; items 6/13. |
| §5.6 Prefix granularity | Hybrid state saves at proved consumed positions; final saves exclude an unconsumed sampled token. Dense append-only KV can project prompt_len−1 without forcing a one-row tail Step. Flash has conversation cut/running-state slots rather than one global checkpoint bank. | The 11-28 delta-growth fix already retains the held extents and reserves only added bytes when a whole replacement cannot fit (`KvBacking::reserve_extension`, `KvBacking::adopt`). A fixed snapshot's recurrent prefix can still be several GB; extent limits, same-tier restrictions and snapshot/activation costs remain. `Store` may hold shadows/copy loans through terminal publication. General projection/ownership is present but costs and fragmentation remain; items 10/13/18. |
| §5.7 Policies write tables | Placement/adaptation/draft, batching, VRAM/RAM budget, KV heat and runlist scheduling use policy tables. `Instance::policy_round` feeds the retained model's Join/source facts into a loaded policy. | Equal-share floors, in-share-first wake order, drain-worth decisions and `owner_loop` pacing are specific policies dispersed across budget/lifecycle/dispatch; not all are replaceable through one loaded table. They are not memory-safety invariants. A table-driven interface alone does not prove useful simultaneous scheduling. RQ3 receipts often have only one business Instance Ready. Preserve policy/mechanism separation and record actual runnable contenders at the batch checkpoint; items 1/2/3/7/14. |
| §5 Per-model code | Architecture graphs and a common walker exist. Each family still supplies graph construction, vocabulary/kernel ABI and model-specific state semantics. `models/src/activation/implementation.rs::FACTORY` dispatches native hybrid versus dense and explicitly treats a graph Image as Flash. | `tools/arch` already independently lowers library torch.export/FX graphs to MOSARC01 and builds CPU binding candidates; those generated descriptors are not the installed runtime graph. A new checkpoint of a supported family can be data; an unknown architecture still needs linked Rust Factory/vocabulary/runtime code. Phase orchestration is much larger than declarative architecture data. The missing work is real generated-operation binding, dtype/state/source ownership and runtime installation using the existing compiler/Trace-definition direction (quotes471–472), plus reducing family-specific orchestration; item 4. |
| §5 Runtime extension | `policy/loaded.rs` really loads ET_DYN through `elf_loader`; `/modelos/control/policy-object/<instance>` attaches it between Steps. It can write placement/Join, draft, plan and route tables. Image activation loads its supplied kernel modules. | The old “three compiled policies only” claim is false. Arbitrary new architecture/vocabulary code cannot be installed merely by uploading a model; the policy ABI has explicit bounded geometry and no arbitrary imports. General architecture/kernel registration and a compatibility contract remain item 4a/4. Do not confuse diagnostic profile reset with kernel installation. |
| §5 Original kernels | Composition binds original SGLang/vLLM/Strata/ggml kernels and their ABI variants; this review proposes no kernel or fusion. | Keep arithmetic and ABI variation separate from runtime lifecycle changes. A graph composer is not permission to write replacement GPU kernels. |
| §5 Hardware mechanisms | Current wiring and limits are in the hardware table below. | Several mechanisms exist but have narrower hardware evidence than their source interfaces suggest. Item 7 requires qualified evidence, not another wholesale implementation. |
| §6 Key models and global scope | Solo Flash, 27B full-context progression and mixed-model short coherent outputs exist. Dynamic versus fixed budgets and scheduling controls have raw results, including failures. | Long requests and model-copy activation still miss deadlines; large count-8 never leaves setup. These receipts do not prove the full multi-model SLO thesis. General activation, tier placement and execution fixes come before further workload-specific attainment tuning; items 18/19 and frozen RQ1. |
| §7 Engineering and order | One checkout/build, original raw receipts, per-increment commits. | Historical “all gaps closed” and per-change full-suite/GPU loops obscured the open execution gaps and repeatedly exercised the same failure. Quotes 508–510 replace that practice: review first, focused tests, then batch checkpoints. No new optimization patch accompanies this review. |

### Correspondence with the serving execution design

The serving migration in `docs/design.md` §5 retains the existing OS object,
activation, budget and device ownership contracts. The table lists what can
already be used and what the migration must still establish. R0–R4 are
implementation stages. The observations in the rest of this file retain
their original source and receipt boundaries.

| Design contract | Existing path and gap | Where to close it |
|---|---|---|
| §5.2 Prebuilt Program and one compute launch per serving Step | `71a5acb94` connects captured windows and composition to the same retained Program lifecycle, preserving the original captured state/Live aliases. The owner binds either producer before the first state COPY; head readback, GPU acceptance, the captured Commit suffix and native MTP stay in one recording. Default selection remains composition. `ce7dd7f00` unifies the captured producer at `Sequence::import_captured`, consuming parsed Image QMD templates through the retained recorder/relocation restored in `e96b0fc2e`. Dense native paths have a complete forward Program, and `e4048e537` extends drained encoding reuse. `edbb35785` removes the unused owner continuation protocol; current Flash and hybrid builders seal their Program and peer dependencies before launch. `63679c77a` connects successor command preparation, with shape-specific binding left at seal. | C1 architecture, C2 recording and C3 launch define a common retained artifact. Captured coverage currently selects solo bank-zero windows with an exact template; other rounds use composition. Host checks do not establish GPU latency or complete A/B coverage: record A (no owner rebuild, rerecord or resubmit) and B (one compute submission with declared dependencies) separately per shape, with actual owner round trips and compute submissions. |
| §5.3 Prepare N+1 during N | `63679c77a` wires production `Instance::prepare_step` to Qwen and Flash `Runtime::prepare_program_step`: it stages immutable retained command ranges into the idle charged slot while N keeps its Program, scratch and writer. Shape selection, relocation, tokens and state-writer binding stay in `seal_program_step` after predecessor Commit; a new shape records once at seal. | Host slot/relocation tests cover the wiring, including the single-slot case. Checks 50 and 51 include this commit but do not measure overlap; Flash does not complete in check 50 and stops before its first execution Step in check 51. Actual N/N+1 overlap and its per-token cost remain queued; no device overlap benefit is claimed. |
| §5.1 Shared token budget | `cabc564ee` deleted the separate `step_plan`/`prefill_quantum` allocation. `Runtime::program_facts` declares pass demand and limits; the common `policy::batch::Planner` produces the `BatchIntent` used by seal. `2ad08cd72` also gives it the full ready candidate set and row policy. | Short-request and 27B checks 50/51 cover the earlier deletion. The later candidate-selection change and complete mixed prefill/decode/MTP geometry remain in the existing device queue. |
| §5.5–6 State, KV pages and radix | Same-tier extents, delta growth, stable virtual ranges and prefix objects are present. Mixed-tier native serving and recovery from in-place hybrid writes remain open. | C5 delivers page, prefix and state writer contracts. C7 uses the resulting layout facts. R2 checks accepted-prefix Commit, real restoration or retained in-place-failure owners and actual tier occupancy. |
| §5.7 Load-sensitive speculation | Existing target/draft/verify and acceptance paths work. A full verifier already suppresses proposals without rows. Some promotion operands are chosen from host-read results. | C4 writes per-Request advice and row allocations. C8 binds original production operators. R2 checks current answer completion and future drafts on the sealed MTP path where the state contract permits. A declared worker-driven promotion Move can meet B within the same fence cycle. |
| §5.4–6 Expert tier, split and prefetch | Flash `prepare_prompt_program` records retained Programs and declared CPU/COPY peers before seal. `prompt_body.rs` reads route/Join data, fills sources and releases dependent work inside that Step, rather than asking the owner to append a newly rebuilt group. Captured windows enter the same recorder through `Sequence::import_captured`. | Existing captured Walk/tail-skip and older composed receipts retain their original scope. Current dynamic Probe, PCIe table, landed replacement and source/consumer drainage still need device coverage after the Flash startup repair. Record those mechanisms separately from A and B. |
| §4 Lifecycle and global budget | Room deferral, retained activation tickets, extent-aware placement and shared memory accounting remain. `f4d11f489` makes initial admission and suspended retry use the same C7 `resource_plan`, deleting the separate Admission and duplicate short-tier demand calculation. | The C7 change has host coverage and is queued for the original activation, reclaim/retain and park/wake device scenes; code consolidation supplies no new device result. |

The C6 audit distinguishes the composed function receipt
`bench-flash-sharegpt-1client-function-1795948944506396681`
(`0abf7b946`, 227 composed retirements) from the captured receipt
`bench-flash-sharegpt-1client-1795321136837267736`
(`df97fc5c`, 265 captured checks). The captured receipt exercises the
existing Walk and tail skip. The composed receipt records a PCIe placement
setting and still uses group staging. It does not establish use of the
captured second table or landed replacement on that path. Standard B remains
to be demonstrated for the complete composed Step.

The design's sequence governs consolidation. Remove duplicate frame, phase,
state and source handling only after each supported path uses an equivalent
shared mechanism. The current misses, setup failures and partial receipts
remain measured at their original source. The design revision supplies no
new measurements.

### Retained native hybrid shapes, 2026-11-30 (historical snapshot)

| Shape | A: owner replay | B: one compute submission | Evidence boundary |
|---|---|---|---|
| MTP decode with all 16 Request slots, one uncached input each | Implemented: the complete target is recorded once and later Steps only stage metadata and bind the retained template, including each Request temporal-history COPY destination. | Implemented: one target compute Program; full target occupancy has no proposal rows and the original policy runs no prime/draft passes. | Kernel library compilation only. GPU correctness and performance remain unverified. Attention uses the original valid-mask split launch at its declared capacity. Shared Channel views retain the original Context initialization commands. |
| MTP decode with spare proposal rows, cached accepted outputs, an incomplete target batch | Unmet: target/prime/second still use owner continuation. | Unmet: acceptance, promotion and draft metadata need the declared CPU peers and retained pass bindings. | C3 CPU peer support is available; model-side registration and data lifetime migration remain. |
| Hybrid chunked prefill | Unmet: physical prompt fragments still use owner continuation. | Unmet: target/prime dependencies are not yet one retained Program. | Existing prompt behavior is retained; no new acceptance evidence. |

### Hardware: implemented is different from exercised

| Mechanism | Source and actual status | Evidence limit / next general checkpoint |
|---|---|---|
| Direct channels, GPFIFO, semaphores | `os/gpu/channel.rs`, execution/device ports and Step tickets are in all successful model runs. | Current sealed Steps still need per-shape device submission counts; the historical staged counts are recorded below. A window's spin waits (Strata's `wait_flag_ge_kernel` on the Live `flag`, `flag_a`, `flag_b`) are device semaphore acquires (`Sequence::wait_external`) imported by `runtime/captured.rs::Model::record_captured` through `Sequence::import_captured`, using the captured launch declarations; the unused `gpu/waits.rs` cut-list patcher is deleted. Gaps: a window with a host rendezvous keeps its waits, and a prefill publication's own waits are still the captured ones. Device check requested in `test-requests.md`. |
| Multiple copy engines | `gpu/device/channels.rs::take_copy`, activation `owner/copies.rs`, prefix movement and Flash copy pool retain original COPY4/COPY5 contexts; `Pass::free_copy` now feeds `copy_table.preferred`. | A CPU worker holds a lent COPY context for its Step (`gpu::copy::Lease`: Qwen's MTP worker, Flash's prompt worker for its PCIe share) and posts beside compute; the Device's separate prepared-COPY slot and its `ROLE_COPY_OVERLAP` receipt are gone. Earlier receipts showed submission overlap only, not whole-round fill/compute overlap. |
| Runlist priority and CTA preemption | `policy/schedule.rs`, `owner_loop::schedule_plan`, bootstrap execution/preemption and acknowledged schedules are connected. Cargo ablations select their recorded tables. | RQ3 default/off receipts below do not establish two concurrent business contenders; no hardware scheduling gain can be attributed from those points. |
| Large pages, BAR and polled NVMe | Large-page leaves, PCI BAR CPU mappings and System NVMe are connected. Space now maps owner VRAM into free BAR1 intervals and code activation uses CPU stores instead of retained RAM DMA staging; the peer path still has host coverage only. Disposable device probe `4108898a6` read a temporary 2 MiB BAR1 alias successfully: `/workspaces/modelos/jobs/bench-short-requests-modelos-1796268163541735493`. | PCI-sized BAR1 is 32 GiB; the retained bootstrap declares 32 GiB physical VRAM. GSP VAS/FB allocation succeeded, but RPC 14 returned `0x2a`; the former linear full-VRAM layout conflicts with two retained 64 KiB translations. Full-window preflight job `/workspaces/modelos/jobs/bench-short-requests-modelos-1796268559175324789` wrote no PTEs. The new segmented layout and first GPU execution require the next unified device check; NVMe-domain peer routing and GPU cache visibility remain open; both boot logs record BAR DMA mapping `-22`. Raw logs and conditions: `results/bar1-device-probe-20261203.json`; details below. |
| Replayable GPU faults | `gpu/device/events.rs` drains the ring; `image/activation/resources.rs` lays out an optional declared tail; owner/lifecycle route and replay it on every run (the `demand-faults` feature is gone). | Hybrid recurrent-prefix layouts fall back to fully backed state (`Layout::within`); the existence of a tail test is not full-context hybrid first-touch qualification. |
| Access counters / KV heat | GPU event drain feeds `memory/access.rs` and `policy/kv.rs`; cold-idle park selection reads the heat table. | Heat currently ranks whole idle Instances rather than producing a per-KV-block tier migration table. No selected receipt here establishes a real nonzero notification-to-useful-eviction benefit. Do not label that absence “the ring is unwired”; item 7 needs a bounded batch checkpoint if still material. |
| CPU workers and waits | Implementation: bounded `UMONITOR`/`UMWAIT`, with a pause fallback when WAITPKG is absent. Production: `dispatch::poll` visits all shared AP registrations, then waits on a descriptor state word only when all rings are idle; unassigned APs wait on the cache/TLB request word. Shared AP registrations were fixed in `75186fe94`. | Host tests cover descriptor dispatch, idle/pending decisions, shared rings, stop acknowledgement and the wait's monitor/recheck race. Device coverage for this address-wait wiring is requested for 0.6B short requests and 27B; no hardware benefit is recorded yet. The prior count-4 bindings crossed the second-Instance State refusal, without proving all long-request deadlines. |

### NVMe peer DMA: platform evidence and missing handoff

The retained logs above live under `/workspaces/modelos/jobs/`. In each log,
line 1 records `vfio_container_dma_map` rejecting GPU BAR range
`0x380000000000` of length `0x800000000` with `-22`; line 2 identifies GPU
`0000:02:00.0` and says BAR peer transactions are unsupported. Their sibling
`guest/launcher.json`, field `command`, shows a file-backed
`nvme,drive=eval-disk,serial=modelos-image` and file-backed model virtio disks;
only GPU functions `02:00.0/02:00.1` are passed through. Current construction
is in `eval/guest.py`: `DEVICES`, the `if self.nvme and self.disk` branch, and
the `data_disks` loop. The host NVMe `01:00.0` remains bound to `nvme`
(`/sys/bus/pci/devices/0000:01:00.0/driver`, checked 2026-12-02);
`docs/history/todo-to-2026-11-22.md`, item 4 at line 943, records that it holds
host storage. No device was detached or new guest started for this check.

The follow-up read-only inventory at 2026-12-02 23:28 UTC enumerated every
`/sys/bus/pci/devices/*/class`: the only NVMe-class function visible from
this pod is `0000:01:00.0` (`0x010802`), bound to `nvme`, in IOMMU group 13.
`/sys/class/nvme/nvme0/model` identifies CT2000T710SSD8; its only visible
namespace is `nvme0n1`, NSID 1. `lsblk -o NAME,TYPE,SIZE,MOUNTPOINTS,MODEL`
reports 1.8 TiB and three partitions. Although their host mountpoints are
absent from the pod's `lsblk` view, `/sys/class/block/dm-0/slaves/nvme0n1p3`
and `dm-0/dm/name` tie partition 3 to `ubuntu--vg-ubuntu--lv`, which
`/proc/mounts` shows mounted at `/local-nvme`. That device is in use and is
not a passthrough candidate. No unused NVMe function or active namespace is
visible; this sysfs inventory does not enumerate inactive namespaces inside
the controller. `lspci` is not installed, so PCI class/driver/group data came
from sysfs. The read-only `ssh -o BatchMode=yes -o ConnectTimeout=5 lab
'hostname; lsblk -o NAME,TYPE,SIZE,MOUNTPOINTS,MODEL; lspci -Dnn | grep -i
non-volatile'` attempt exited 255 with `Permission denied (publickey,password)`;
lab's devices, including the protected `nvme1n1`, were not inspected. This is
an access limit, not evidence that lab has no spare NVMe. Raw command output
and the sysfs snapshot remain in
`/workspaces/.agent-state/coordinator/pod-agents/t-2259-bar1-pdb/evidence/`
(`platform.json`, `lsblk.log`, `lab.log`). No driver binding, namespace,
mount, guest configuration or Image was changed.

The lab follow-up at 2026-12-02 23:39 UTC ran directly inside its Workspace
pod, on CPUs 20–23, after the g485 inventory recorded in `d64cc1af3`.
It sees two live PCIe NVMe controllers, each with one active namespace:

| Controller / PCI ID | Namespace / capacity / IOMMU group | Observed use |
|---|---|---|
| `nvme0`, `0000:01:00.0`, `144d:a810`, Samsung SSD 9100 PRO 2TB | `nvme0n1`, NSID 1, 3,907,029,168 sectors of 512 bytes (1.8 TiB), group 14 | `nvme0n1p1` is ext4, label `workspace-data`. Pod `/etc/hostname` and `/etc/resolv.conf` are mounted from it; the hostname source is under `/.runtime/k3s-containerd/`. In use by the container runtime. |
| `nvme1`, `0000:03:00.0`, `144d:a80d`, Samsung SSD 990 EVO 1TB | `nvme1n1`, NSID 1, 1,953,525,168 sectors of 512 bytes (931.5 GiB), group 16 | `nvme1n1p1` is a 1 GiB FAT32 EFI System Partition. Ext4 `nvme1n1p2` backs `/workspaces`, `/local-nvme`, `/var/lib/docker` and kubelet files. Its UUID matches the host boot command line's root UUID. |

Both controllers remain bound to `nvme`; each IOMMU group contains only
its controller. That isolation does not make an occupied controller available
for VFIO. Neither disk is an unused passthrough candidate. No other NVMe-class
PCI function or active namespace is visible in this pod. The `vmd` and `ahci`
functions and the three `VIRTUAL-DISK` block devices below do not establish an
additional unused NVMe controller. Empty block `holders` directories do not
negate the recorded filesystem mounts. The pod's own `/` is an overlay, and
there is no `/host` mount; this view does not enumerate all host processes,
all host mounts, or inactive namespaces. The root disk identification uses
`/proc/cmdline` and read-only `blkid -p` UUID matching, not the pod overlay.
`lspci` is absent (exit 127); sysfs supplies the PCI IDs, binding and IOMMU
groups. No binding, namespace, mount, guest configuration or Image was changed.

Commands and output for this lab inventory follow (trailing spaces omitted).
The complete capture also
remains at
`/workspaces/.agent-state/coordinator/pod-agents/t-2337-lab-nvme/evidence/inventory.log`.

<details>
<summary>Lab read-only inventory, 2026-12-02 23:39 UTC</summary>

```text
$ date -u; hostname; cat /sys/class/dmi/id/product_name; cat /proc/self/status | rg Cpus_allowed_list
Wed Dec  2 23:39:44 UTC 2026
coder-0dd5b5d2-83bb-401e-a999-0b60c6f94188-7f84c5b776-4nlw2
Z890M Riptide WiFi
Cpus_allowed_list:	20-23
exit=0

$ lspci -Dnn
bash: line 1: lspci: command not found
exit=127

$ for d in /sys/bus/pci/devices/*; do
  case "$(cat "$d/class")" in 0x01*)
    printf '%s class=%s vendor=%s device=%s driver=%s group=%s members=' "${d##*/}" "$(cat "$d/class")" "$(cat "$d/vendor")" "$(cat "$d/device")" "$(basename "$(readlink -f "$d/driver")")" "$(basename "$(readlink -f "$d/iommu_group")")"
    ls "$d/iommu_group/devices" | tr '\n' ' '; printf '\n';;
  esac
done
0000:00:0e.0 class=0x010400 vendor=0x8086 device=0xad0b driver=vmd group=11 members=0000:00:0e.0
0000:01:00.0 class=0x010802 vendor=0x144d device=0xa810 driver=nvme group=14 members=0000:01:00.0
0000:03:00.0 class=0x010802 vendor=0x144d device=0xa80d driver=nvme group=16 members=0000:03:00.0
0000:80:17.0 class=0x010601 vendor=0x8086 device=0x7f62 driver=ahci group=22 members=0000:80:17.0
exit=0

$ for n in /sys/class/nvme/*; do
  printf '%s path=%s\n' "${n##*/}" "$(readlink -f "$n")"
  for k in model serial state transport address; do printf '  %s=%s\n' "$k" "$(cat "$n/$k")"; done
  for b in "$n"/nvme*n*; do
    test -f "$b/size" || continue
    printf '  %s nsid=%s sectors512=%s\n' "${b##*/}" "$(cat "$b/nsid")" "$(cat "$b/size")"
  done
done
nvme0 path=/sys/devices/pci0000:00/0000:00:01.0/0000:01:00.0/nvme/nvme0
  model=Samsung SSD 9100 PRO 2TB
  serial=S7YCNJ0L400590T
  state=live
  transport=pcie
  address=0000:01:00.0
  nvme0n1 nsid=1 sectors512=3907029168
nvme1 path=/sys/devices/pci0000:00/0000:00:06.1/0000:03:00.0/nvme/nvme1
  model=Samsung SSD 990 EVO 1TB
  serial=S7M3NL0XA09547E
  state=live
  transport=pcie
  address=0000:03:00.0
  nvme1n1 nsid=1 sectors512=1953525168
exit=0

$ lsblk -e7 -o NAME,KNAME,MAJ:MIN,SIZE,TYPE,FSTYPE,MOUNTPOINTS,MODEL,SERIAL
NAME        KNAME     MAJ:MIN   SIZE TYPE FSTYPE MOUNTPOINTS             MODEL                                    SERIAL
sda         sda         8:0     256G disk                                VIRTUAL-DISK                             beaf11
sdb         sdb         8:16    256G disk                                VIRTUAL-DISK                             beaf21
sdc         sdc         8:32    128G disk                                VIRTUAL-DISK                             beaf31
nvme0n1     nvme0n1   259:0     1.8T disk                                Samsung SSD 9100 PRO 2TB                 S7YCNJ0L400590T
└─nvme0n1p1 nvme0n1p1 259:1     1.8T part        /etc/resolv.conf
                                                 /etc/hostname
nvme1n1     nvme1n1   259:2   931.5G disk                                Samsung SSD 990 EVO 1TB                  S7M3NL0XA09547E
├─nvme1n1p1 nvme1n1p1 259:3       1G part
└─nvme1n1p2 nvme1n1p2 259:4   930.5G part        /var/lib/docker
                                                 /dev/termination-log
                                                 /etc/hosts
                                                 /run/coder-agent-config
                                                 /local-nvme
                                                 /workspaces
exit=0

$ findmnt -o TARGET,SOURCE,FSTYPE -T /workspaces; findmnt -o TARGET,SOURCE,FSTYPE -T /local-nvme; findmnt -o TARGET,SOURCE,FSTYPE -T /etc/hostname; findmnt -o TARGET,SOURCE,FSTYPE -T /etc/hosts; findmnt -o TARGET,SOURCE,FSTYPE -T /
TARGET      SOURCE                                                                                                             FSTYPE
/workspaces /dev/nvme1n1p2[/var/lib/rancher/k3s/storage/pvc-9b37a94a-d585-4b3b-8d85-11ade74aa560_coder_modelos-lab-workspaces] ext4
TARGET      SOURCE                                                                               FSTYPE
/local-nvme /dev/nvme1n1p2[/var/lib/coder-local-nvme/coder-0dd5b5d2-83bb-401e-a999-0b60c6f94188] ext4
TARGET        SOURCE                                                                                                                                                 FSTYPE
/etc/hostname /dev/nvme0n1p1[/.runtime/k3s-containerd/io.containerd.grpc.v1.cri/sandboxes/f918f468b4d224b4765b7c86e9897d05b59bf0f3c022f916fa9f79fb23fa4561/hostname] ext4
TARGET     SOURCE                                                                               FSTYPE
/etc/hosts /dev/nvme1n1p2[/var/lib/kubelet/pods/10a0b93c-c1b9-459e-ada0-82c562a5bdea/etc-hosts] ext4
TARGET SOURCE  FSTYPE
/      overlay overlay
exit=0

$ cat /proc/cmdline; blkid -p /dev/nvme0n1p1 /dev/nvme1n1p1 /dev/nvme1n1p2; cat /proc/swaps
BOOT_IMAGE=/boot/vmlinuz-7.3.0-070300rc3-generic root=UUID=85355174-a2ad-4e84-bf78-53fac30b89fb ro panic=10 lsm=landlock,lockdown,yama,integrity,apparmor,bpf splash quiet iommu=pt apparmor=0 vt.handoff=7
/dev/nvme0n1p1: LABEL="workspace-data" UUID="864c5664-999e-43c2-9967-4edaeee79d57" VERSION="1.0" FSBLOCKSIZE="4096" BLOCK_SIZE="4096" FSLASTBLOCK="488378385" FSSIZE="2000397864960" TYPE="ext4" USAGE="filesystem" PART_ENTRY_SCHEME="gpt" PART_ENTRY_NAME="workspace-data" PART_ENTRY_UUID="676a13b3-28e8-4f6d-957c-8d356a87bbce" PART_ENTRY_TYPE="0fc63daf-8483-4772-8e79-3d69d8477de4" PART_ENTRY_NUMBER="1" PART_ENTRY_OFFSET="2048" PART_ENTRY_SIZE="3907027087" PART_ENTRY_DISK="259:0"
/dev/nvme1n1p1: UUID="CB9C-7286" VERSION="FAT32" FSBLOCKSIZE="4096" BLOCK_SIZE="512" FSSIZE="1127219200" TYPE="vfat" USAGE="filesystem" PART_ENTRY_SCHEME="gpt" PART_ENTRY_UUID="53f4b359-12f3-4618-8505-3ad2717d5aba" PART_ENTRY_TYPE="c12a7328-f81f-11d2-ba4b-00a0c93ec93b" PART_ENTRY_NUMBER="1" PART_ENTRY_OFFSET="2048" PART_ENTRY_SIZE="2201600" PART_ENTRY_DISK="259:2"
/dev/nvme1n1p2: UUID="85355174-a2ad-4e84-bf78-53fac30b89fb" VERSION="1.0" FSBLOCKSIZE="4096" BLOCK_SIZE="4096" FSLASTBLOCK="243914752" FSSIZE="999074824192" TYPE="ext4" USAGE="filesystem" PART_ENTRY_SCHEME="gpt" PART_ENTRY_UUID="2f0971a9-a76a-4163-af46-e36cdb8ef4e8" PART_ENTRY_TYPE="0fc63daf-8483-4772-8e79-3d69d8477de4" PART_ENTRY_NUMBER="2" PART_ENTRY_OFFSET="2203648" PART_ENTRY_SIZE="1951318016" PART_ENTRY_DISK="259:2"
Filename				Type		Size		Used		Priority
/swap.img                               file		8388604		0		-1
exit=0

$ for b in /sys/class/block/nvme*; do printf '%s holders=' "${b##*/}"; ls "$b/holders" | tr '\n' ' '; printf '\n'; done
ls -ld /host /proc/1/root
nvme0n1 holders=
nvme0n1p1 holders=
nvme1n1 holders=
nvme1n1p1 holders=
nvme1n1p2 holders=
ls: cannot access '/host': No such file or directory
lrwxrwxrwx 1 root root 0 Dec  2 23:38 /proc/1/root -> /
exit=2
```

</details>

**Platform prerequisite, retained separately from the GPU CPU window.**
The g485 inventory in `d64cc1af3` found its only physical NVMe controller
backing the host root volume. The lab inventory in `5a0d8c3d4` found both
visible controllers occupied by the runtime and host filesystems (table and
raw command output above). Neither inventory supplies an unused NVMe for
passthrough. Together with the file-backed guest NVMe and BAR DMA-map `-22`
in `e3c92f1e7`, this records NVMe peer DMA as a missing platform facility.
The NVMe, `PeerDma` and GPU visibility mechanisms remain; no controller is
unbound and the RAM NVMe queue in `disk/nvme_device.rs::Startup::poll` remains
appropriate for this platform. Revisit peer wiring when a platform supplies
an available controller, qualified device-domain BAR route and GPU visibility
fence. The CPU BAR resource address is never substituted for that route.

**Segmented CPU BAR1 wiring, 2026-12-03.**
`gpu/device/space.rs::Space::prepare` observes the actual BAR1 bind and instance
PDB through the existing retained MMU owner. `page_tables::prepare_bar` walks
that separate VER3 root, excludes every inherited occupied 2 MiB slot (including
small-leaf directories), and lays out only the acknowledged owner VRAM extent
across the remaining intervals. It preflights capacity before PTE writes;
`bar_ready` maps with the same PageTables implementation and retains partial
work, table Objects, MMU fences and the uncached CPU aperture through reset.
All new PTEs must read back before the window is used.

`image/modules/upload.rs::Uploaded::load` relocates each distinct module in
one temporary CPU scratch, then `Space::write_code` writes fresh code Objects
through those BAR segments and drains posted stores before first GPU use.
Both Image formats use that path. The previous permanent RAM DMA source,
command buffer, two source/control mappings and module-upload Op are removed;
relocation scratch retires immediately after publication. Host coverage checks
reserved small/large mappings, nonlinear offsets, capacity refusal, MMU/PTE
readback, cross-segment stores, module relocation and peer visibility separation.
The next unified device batch must qualify this complete owner mapping and
first module execution. The earlier 2 MiB sample remains the only device
observation for this mapping mechanism; no hardware benefit is claimed here.

The following source investigation and probe records describe the earlier
exclusive/full-window approach and its measured conditions.

The earlier exclusive-takeover gap was independent of the absent NVMe route.
`gpu/bootstrap/domain.rs::Domain` imports nine private-VAS words;
`gpu/device/space.rs::Space::prepare` takes that root and the original MMU,
not a BAR1 owner. The retained NVIDIA source's
`src/nvidia/src/kernel/gpu/bus/arch/hopper/kern_bus_gh100.c::kbusBar1InstBlkBind_GH100`
binds a separate instance block through BAR0 registers `0xb80f60/0xb80f64`
(LOW first, HIGH triggers, then both pending/outstanding must clear).
`src/nvidia/src/kernel/gpu/bus/kern_bus.c::kbusPatchBar1Pdb_GSPCLIENT`
uses GSP's `bar1PdeBase` and the BAR VAS's root format. Reading those
registers identifies an instance block; it does not transfer GSP's BAR VAS
ownership or establish the 57-bit walk assumed by `page_tables.rs::slot`.
The current bootstrap handoff has no BAR1 ownership/format record or
acknowledged relinquishment of its existing mappings. That remains a
prerequisite of the current **exclusive** `bar.rs::Resource::inherit` /
`PageTables::map_bar` path. Retaining GSP and obtaining a coordinated mapping
is a separate route; it does not inherently require GSP to relinquish BAR1.

**Retained-GSP route, 2026-12-03 (`e53ffac9a`).** Examined and downloaded
[NVIDIA 615.78.08](https://github.com/NVIDIA/open-gpu-kernel-modules/tree/615.78.08).
Its actual static-window sequence is `kbusInitBar1_GM107` (console/mailbox
reservations and offset selection, `kern_bus_gm107.c:1099–1198`),
`kbusEnableStaticBar1Mapping_TU102` (describe client-visible FB from zero,
map at the selected offset, `kern_bus_tu102.c:550–585`), then
`_kbusMapAperture_GM107` → `dmaAllocMapping_GM107` → CPU MMU walk and
TLB invalidate (`kern_bus_gm107.c:3432–3436`,
`virt_mem_allocator_gm107.c:2540–2577`). This is CPU-RM mapping, not a
whole-VRAM mapping RPC. Static coverage is client-visible FB rounded down
to 2 MiB, not all installed/reserved VRAM. The query
`FB_GET_STATIC_BAR1_INFO` (`0x20801354`) reads CPU-RM's `KernelBus`
(`kern_mem_sys_ctrl.c:1224–1241`); it does not ask firmware to create a window.

There is a generic RPC candidate, so absence of a dedicated BAR1-map command
alone is not a blocker: `GSP_RM_ALLOC` (103) can acquire `FERMI_VASPACE_A`
with `index=GPU_HOST` (`nvos.h:3179`, `vaspace_api.c:265–322`), and allocate
an `NV01_MEMORY_VIRTUAL` range naming that VAS (`virt_mem_range.c:101–143`).
`memRegisterWithGsp` registers FB descriptors with `ALLOC_MEMORY` (4),
class `NV01_MEMORY_LIST_FBMEM` (`mem.c:551–575`, `rpc.c:3498–3526`).
`MAP_MEMORY_DMA` (14) takes the virtual and physical memory handles and
returns `dmaOffset` (`virtual_mem.c:1518–1541`, `rpc.c:4350–4376`).
These interfaces do not by themselves synchronize the two BAR1 allocators.

The specific missing input is a BAR1 range reservation/accounting contract
covering the producer's retained CPU-RM allocations before asking GSP to
allocate/map the full VRAM range. `kbusPatchBar1Pdb_GSPCLIENT`
(`kern_bus.c:797–814`) replaces root backing; it does not copy the VA heap or
mapping records. CPU-RM uses its own BAR1 VAS heap and mapping database
(`kern_bus_gm107.c:1033–1058,3055–3056,3131–3138`), while generic
`gvaspaceMap` expects a block in its own heap (`gpu_vaspace.c:2024–2047`).
No synchronization/retained-range import was found in these paths, and the
ModelOS producer emits only the private VAS domain (`replay.py:480–482`).
A successful generic reply cannot be treated as proof that existing
CPU-created doorbell/USERD/console/mailbox translations were preserved.
This is a source/producer gap, not evidence that firmware has no other
facility. A producer-supplied existing static window or a documented shared
range reservation would resolve this particular gap without suspending GSP;
the current exclusive mapper would then need to use that established mapping
contract. Full-VRAM production wiring remains unimplemented. A 27B observation
request records the missing inputs; no new device result or hardware benefit
is claimed. NVMe routing and cache visibility remain separate prerequisites.

### Device BAR1 probes, 2026-12-03

Two disposable guests ran on g485's GPU `0000:02:00.0`, from `4108898a6`
plus a recorded, unpublished probe patch, using the retained 615.78.08 GSP
and unchanged `short-requests-modelos` boot configuration. They started at
03:22:43 and 03:29:18 UTC, outside the hourly reserved interval, with no
`device-quiet` marker. Both stopped after `BAR1_PROBE_END`, before serving.
Their receipts retain signal-15 errors and no finished serving segment;
these are device observations, with no performance or hardware-benefit number.

- RPC/readback job: `/workspaces/modelos/jobs/bench-short-requests-modelos-1796268163541735493`.
  PCI-sized BAR1 is `[0x380000000000, +0x800000000)` (32 GiB); the
  retained bootstrap declares the same physical VRAM capacity. No new memory-
  controller capacity query was made. The owner has `[0xa00000, 0x7dca00000)`.
  BAR1 bind registers were `0xe9bc0200`/`0x7`; the instance's actual PDB was
  `0x7e99b2000`, distinct from the private compute PDB.
- FB registration (RPC 4), `FERMI_VASPACE_A(index=GPU_HOST)` and
  `NV01_MEMORY_VIRTUAL` returned success. `MAP_MEMORY_DMA` (RPC 14) returned
  `rpc_result=0x2a` (`NV_ERR_INVALID_FUNCTION`), private result `0xffffffff`,
  for automatic 2 MiB/owner-size, shared-management fixed 2 MiB, and
  expanded-allocation-length requests. Its separate body-status word stayed
  zero. The control `0x20801354` returned success with enabled/offset/size
  all zero; this GSP reply does not import CPU-RM's allocation ledger.
- Six retained VER3 table records covered 128 KiB of valid mappings and
  matched word for word after the RPCs. Adding a temporary 2 MiB leaf at BAR1
  offset `0x7ffc00000` to owner VRAM `0xa00000` gave an exact 32-byte sample
  readback. Other words in the visited tables matched; restoration left
  the original visited table bytes unchanged. This tests the shared-root
  small mapping, not the production `map_bar`/`PeerDma` or a whole-VRAM window.
- Full-window preflight job: `/workspaces/modelos/jobs/bench-short-requests-modelos-1796268559175324789`.
  The existing 64 KiB leaves were `VA 0x80000 -> PA 0x7dca50000`
  (`PTE 0x7dca50681`) and `VA 0x90000 -> PA 0x7e6710000`
  (`PTE 0x7e6710681`). A single linear physical `[0,32 GiB)` mapping in
  this equal-size BAR1 aperture has only offset zero, which conflicts with
  these preserved translations. The probe refused that layout before PTE
  writes. This is its preflight result, not a firmware refusal of every
  possible BAR1 layout. A complete owner-only or nonlinear mapping was not
  attempted; the smaller owner extent is not all installed VRAM.

Both boot logs record `vfio_container_dma_map(... BAR1 ...) = -22` and
`PCI peer-to-peer transactions on BARs are not supported`; the NVMe remains
file-backed. These runs supply no qualified physical NVMe-domain peer route
or GPU-consumer cache-visibility fence. Full production wiring remains open:
the earlier `bar.rs::Resource`/`Window` assumed a linear physical offset, and
`nvme_device.rs::Startup::poll` constructed the RAM DMA queue. The segmented
CPU wiring above replaces that mapper; NVMe remains RAM-backed on this platform.
That probe commit published no probe source or replacement mapper and deleted
no hardware mechanism. Complete conditions, per-step returns and losslessly
compressed original serial logs are in `results/bar1-device-probe-20261203.json`.

## 2. Execution structure and avoidable complexity

**Current Flash execution structure (2026-12-02).**
`Runtime::seal_program_step` calls `prepare_round` and `prepare_prompt_program`
to retain the Program, row bindings and declared GPU/COPY/CPU peers before
launch. Routing-dependent source work runs in `prompt_body.rs`; the owner
polls tickets and retires the sealed Step. `edbb35785` removed the unused
continuation API and poll scratch. Composition and capture remain two
producers of the shared recorder and binding lifecycle, with capture entering
through `Model::record_captured` and `Sequence::import_captured`.

**Historical stage counts (2026-11-29).** The AgentX sample receipt
`bench-agentx-flash-modelos-sample20-1795940600804716210` records **249–371**
staged submissions for composed decode rounds with **1–2 rows**, `decode=1`,
48 layers and top-k 10; its large prefill/MTP rounds (`decode=0`) record
**752–783**. `results/index.jsonl` and the original job's `done.json` name
framework commit `f79a18edc` and guest/runtime build commit `d4625d15e`.
These counts describe that build and those conditions. They are preserved
here rather than attributed to the source after the continuation deletion.

**Current device boundary.** Checks 50 (`24a4a153c`) and 51 (`1286e62ab`)
include `edbb35785` and `cabc564ee`: short-request and 27B scenes complete.
Check 50's Flash scene reaches later keep/output processing but does not
complete the request. Both checks include `63679c77a`; in check 51 Flash
stops at Image graph-body parsing with zero execution Steps posted. `eec918865`
updates the connected graph catalogue in the same Flash parts disk and
passes host activation checks; its device follow-up is queued, as recorded
in `results/flash-check50-indexed-copy-20261202.json`,
`results/flash-check51-graph-publication-20261202.json` and the existing
device queue in `/workspaces/.agent-state/lanes/design-1129/test-requests.md`. The existing receipts do not count all compute submissions
or measure successor-preparation overlap for the current shapes. No new GPU
run accompanies this update.

**Historical hybrid analysis (2026-11-29).** The following MTP observations
refer to the pre-sealed-path implementation; the conformance table above
records the current port and remaining in-place-state limitation.

**Hybrid MTP is not absent.** A logical round includes target, optional prime
and draft passes, accepted-state promotion and cached answers. `drafts_read`
now skips unused prime/draft work when all 16 physical rows are occupied and
no promotion is required. That is a general capacity rule, not “special-case
B16 to win a benchmark.” It fixed the documented 33-pass wasted-work case,
but further policy decisions need accepted tokens per real target cost,
including draft and host time. `finish_target → Prime → Second → Done →
retire_mtp` also delays this round's answer behind work for future proposals;
without per-pass timing it is wrong to assign the entire TTFT gap to that work. An unconditional draft at every shape is not
parity with a capacity-aware engine. Keep Commit, canonical/history promotion
and mixed-request cancellation correct while reducing submission boundaries.
That hybrid failure branch explicitly said its GDN canonical row was
modified in place and an append-only abort cannot roll it back. Quarantine
retains Program/writer/pins and prevents a false old-Version publication; a
shadow or recoverable recurrent-state group is still a genuine §5.5 gap.

**27B MTP draft chain on the GPU: no production kernel found (gap, 2026-12-01).**
The rule is that no kernel is written by us, so the Prime/Second passes can
leave the host only through registered production kernels. Searched Strata
(`src/spec/`, `src/core/mtp.cpp`, `src/qwen35/q36_engine.cu`,
`kernels/cuda/verify_kernels.cu`):
- Strata's own Qwen3.5 MTP (`spec_step`) is host driven. Between every draft it
  synchronises, reads `pick_m` back, writes the next token and position with
  `cudaMemcpyAsync`, and decides the accepted count and GDN `commit(a + 1)` on
  the host. It has no device-side token write-back for this model.
- `mtp_select_kernel` (already registered for Flash as `mtp_select`) does write
  `ids[*row_dev]` into the next input token and copies one row into the next
  seed, and `embedding_gather_dev` reads token ids from device memory. These
  cover only the token and seed hand-off.
- Still absent in every production source searched: the next pass's position and
  step ports, the accepted count decided on the device, and a COPY that selects
  the GDN state column by that count (`Speculation.previous/kept`,
  `promote_mtp`). Flash avoids the last one because its rollback marks KV cells.
  Without these the CPU peer must still build the second pass and pick the
  column, so replacing Prime/Second would leave both paths in place.
Missing: a registered production kernel for count-driven GDN column selection and
for device-side position and step advance of the draft chain. Until one exists
the host-built Prime/Second passes (`qwen3/execution/mtp.rs`,
`qwen3_5/rounds.rs::prepare_draft`) stay.

**Memory unification is partial.** Common Objects and Moves do not imply one
shared source/eviction planner. Flash owns additional FillState/Filler/source
assignments, while prefix Store owns shadows, loans, maps and a radix index.
Mixed-tier KV was disabled after a served-kernel stall; restoring it requires
correct operand ranges and tier-aware attention access, not simply selecting
`reserve_split`. The 11-28 extension/adopt path already keeps held extents
and reserves just the added bytes, crossing the fixed-GDN-prefix duplication
refusal. It is restricted to same-tier aligned extents and drained growth;
that repair is not proof of mixed-tier serving or live recurrent-state migration. Prefix granularities should express model validity, not
force a dense prompt into an extra GPU Step merely to save prompt_len−1.

**The generated-graph work is real but not deployed.** The existing
exports original Transformers modules, functionalizes their FX graphs,
canonicalizes source regions against original Trace Definitions, and writes
MOSARC01 consumed by the production host parser/composer. Current Q27
B1/T128 generation-demand inventory covers **4,486 source operations**:
2 standalone candidates, 4,226 operations in 257 native compound recipes,
and 258 host metadata bindings. “Zero unbound” is a CPU binding inventory,
not numerical equality, real Request/Mapping readiness or a runtime replacement.
Flash retains open BF16/FP32/quantized Expert/host ownership interfaces;
longer pooled-QSA export is blocked by a real data-dependent visibility count.
Exact GDN, HC, PLE, grouped normalization and packed Expert schemas are not
all original Trace Definitions. Keeping source ATen operations unbound was
correct; inventing a fused/native equivalent was not justified. This is why
an exporter and a graph parser have not replaced the family-specific runtime.
The next work must connect these existing artifacts to the original kernel,
metadata, state and source lifetime contract, in the approved export/canonical
op direction, rather than count more names as runtime parity.

### Scene-specific patches, structural divergence, and consolidation candidates

| Category | Concrete code/evidence | Judgment and general direction |
|---|---|---|
| Workload configuration patch | `eval/cold.py` now passes `cfg.http_endpoint`; Flash cold scene uses `/generate/2`. | Corrected a real wrong-model measurement, but a fixed numeric ordinal is brittle. Resolve the requested model/copy's returned registry identity through the common lifecycle adapter. Preserve the frozen request and deadline. Old 4.39 s receipt is 0.6B, not Flash. |
| Harness assumption tied to source count | Previous control-stats scratch assumed eight rows; count-16 exposed it. `serve.rs::CONTROL_JSON_BYTES` now uses the transport output capacity. | Repair is general but still bounded by the actual output buffer. A registry API should stream/paginate or size from registry facts, and preserve partial writes; do not keep adding one capacity per scene. |
| Per-scenario optimization process | Repeated short-request changes, per-change full suites and GPU runs; fixed-share/RQ1 attainment attempts before broad diagnosis. | Actual changes such as FIFO credit, immutable encoding reuse and deferred admission are general mechanisms, not branches matching a prompt or job ID. Their development loop was nevertheless ad hoc. Stop the loop and batch changes by the design contract and bottleneck. |
| Structural divergence | Flash phase-by-phase compile/CPU continuation; family-specific Factory and state machines. | One logical Step with hundreds of submissions falls short of the intended descriptor/Program execution form. Graph regions, source lifecycle and state promotion should determine generic boundaries. |
| Duplication candidates | `flash/{prelude,qsa,expert,mmq}.rs` standalone `compile_*` entry points beside `arch`/`vocabulary`/native lowerers; several are referenced by primitive host fixtures rather than the serving caller. | Consolidate recording/ABI lowering behind one implementation after mapping all call sites. A primitive used only by a fixture is not automatically dead; retain independent reference checks and both Program producers. No deletion is claimed by this review. |
| Measurement-only paths | `ROLE_TEXT_INPUT` attribution is now under the existing default-off `trace`; per-round logs, owner interval records and separate trace formats still coexist. | Keep essential admission/fence/retirement/error evidence; consolidate detailed timing in the one trace facility, with explicit interval definitions. Do not repeatedly change normal logging to explain normal logging's own overhead. |
| Parallel harness paths | closed-loop client, recorded-session adapter, cold runner, lifecycle adapter and their setup/ready/model-routing logic. | Share routing, identity, lifecycle and timing-boundary code, not frozen workload semantics. Source-specific arrival/corpus adapters remain data producers. |
| Unfinished code with a valid scope | `os/engine/training.rs`, not wired to an actual training owner workload. | Label as object/lifetime support, not implemented training. Do not invent a training workload or remove it merely to improve an inference number. |

Targeted searches of the reviewed runtime paths found job/scene names in
explanatory comments, not a runtime dispatch on `short-requests` or `count-8`.
This is not an exhaustive proof that no workload-specific assumption exists.
The actual assumptions above are sufficient reason to prefer general graph,
identity, capacity and source-lifetime contracts over another scene patch.

## 11. Key scenes: measured results and hardware bounds

Hardware estimates below are retained from the pre-review status/todo
receipts; this review did not remeasure them. Use existing measured device read bandwidth **1,704.9 GB/s**, measured host
NVMe **9.3 GB/s** (guest about **8.9 GB/s**), observed GPU PCIe reads about
**19 GB/s** and CPU expert reads about **53 GB/s** from the earlier hardware
receipts recorded in this file/todo. PCIe Gen5 x16's approximately 63 GB/s
one-direction link rate and DDR5's 96 GB/s are nominal ceilings, not measured
payload throughput. Do not divide a runtime transfer by the nominal link
rate and call it an observed bottleneck.

For approximate parameter bytes W and useful tokens T, the optimistic
weight-read lower bound is W/1,704.9 GB/s; linear-layer work is approximately
2NT FLOPs, plus attention and other work. BF16 dense 0.6B is about 1.2 GB
(0.70 ms read floor), 8B about 16 GB (9.39 ms); 27B's measured approximately
21 GB working weights give 12.32 ms **per target pass**, before KV traffic.
With k accepted tokens an MTP pass can amortize that cost, but draft/verify
and state work still count. For Flash, active Expert bytes, routing and
placement matter: total model size is not bytes read each token.

There is no current sustained tensor-compute roof measurement for these
exact kernels/shapes in the selected receipts. Rather than invent a TFLOP/s
ceiling, the table gives FLOP demand where useful; a compute floor is that
demand divided by the device's sustainable rate. Weight-only floors are
optimistic bounds, **not additive wall-time partitions** or achievable SLOs.

### Current measurements, including missing and censored cases

All receipt IDs below are keys in `results/index.jsonl` and raw directories
under `/workspaces/modelos/jobs/`. Closed-loop medians include all five
configured samples, including their cold first samples. TPOT below is the median
of each sample's (complete latency − first-token latency)/(outputs−1),
not total latency divided by the token budget.

| Scene | Existing measured result | Ceiling/gap and time attribution | Receipt |
|---|---|---|---|
| 0.6B short, B1, 64/512/1024 inputs and one output | Latest medians **3.825/7.494/12.123 ms**; 15/15 complete, original IDs/text unchanged. First 64-input sample is **3.419 s**. Existing SGLang medians **5.48/9.51/13.70 ms**; historical approved 2.28 ms is a different older receipt, not current-tree performance. | About 5.5/10.7/17.3 times the optimistic 0.70 ms weight-read bound, with increasing prefill compute (76.8 GF/0.614 TF/1.229 TF). One native Program, not the older 63+1 tail. Prior run preparation medians 0.275/0.300/0.288 ms; GPU work and HTTP/owner cost remain. The immediately preceding 6.277/9.043/13.339 ms run synchronously printed admission before post; the new receipt retains all 15 admitted/prepared/fenced/retired records in the normal ring. No exclusive causal claim across evolving trees. | `bench-short-requests-modelos-1795965106505733299`; previous `...1795963456860677572`; SGLang `...1794509894231398105` |
| 0.6B B128, 128/128 | Last usable five-repeat record: TTFT **1.154 s**, total **2.392 s**, output **6,848 tok/s**, tail TPOT **9.413 ms**; 640/640 streams. Latest attempted ModelOS point has **no measurement**, blocked by a GPU recovery marker. Existing llama.cpp B128: TTFT **574 ms**, TPOT **41.305 ms**, not a comparable win on every metric. | Ideal shared weight read per batch is 0.70 ms, not 128 times that. Prefill demands about **19.7 TFLOP** across 16,384 inputs. The raw native log starts with a **32-request** prefill cohort, so HTTP B128 is not one B128 GPU Program. Queue admission, snapshot boundaries and row capacity require attention before kernel bandwidth tuning. Logs do not support a complete per-round CPU/fence partition here. | `bench-qwen3-06b-b128-modelos-1795808782742868044`; blocked `...1795891445440480873`; llama.cpp `...1795902646967087407` |
| 8B B1, 128/128; 2048/128 | TTFT **32.915/235.133 ms**, total **1.471/1.873 s**, tail TPOT **11.309/12.889 ms**. SGLang: TTFT **17.689/153.950 ms**, TPOT **9.832/10.116 ms**. | Short-context decode about 1.20 times the 9.39 ms weight-read floor; longer KV reads increase the floor. One dense Program per round, with metadata/descriptor upload and owner gaps; no hundreds-stage Flash problem. Prefill linear work about 2.05/32.8 TFLOP. Current receipts do not partition the entire 1.9–2.8 ms residual into CPU, transport and GPU overhead. | `bench-qwen3-8b-modelos-1795809854682218617`; SGLang `...1794506030143002959` |
| 8B B16, 128/128 | TTFT **249.474 ms**, total **1.832 s**, **1,118 tok/s**, tail TPOT **12.455 ms**. SGLang: **148.943 ms**, **1,317 tok/s**, **11.063 ms**. | About 1.33 times the shared 9.39 ms read floor before KV/compute; prefill about **32.8 TFLOP**. Continuous batching exists; available samples do not establish CPU/GPU schedule overlap equivalent to the baseline. | same two 8B receipts |
| 27B B1, 128/128; 2048/128 | Latest floor TTFT **60.999/195.184 ms**, total **1.773/1.959 s**, tail TPOT **13.477/13.887 ms**; the previous 2026-11-29 receipt had **78.771/210.211 ms**, **1.920/2.122 s**, **14.504/15.056 ms**. Existing vLLM MTP: **101.200/184.433 ms**, **7.441/8.068 ms**. | About 1.09 times the weight-read bound **if only one token is kept**; with accepted speculation the relevant bound per useful token is lower. MTP exists but serialized target/prime/draft/state passes and owner gaps diminish its benefit. The previous receipt's approximately 6.8 s first cold response is retained in its five samples; the latest receipt's first 128-input sample is **1.866 s** total. | `bench-qwen38-27b-nvfp4-modelos-1796252703123975764`; previous `...1795932665905295149`; `bench-qwen38-27b-nvfp4-vllm-mtp-standard-r1` |
| 27B B16, 128/128 | Latest TTFT **581.586 ms**, total **3.316 s**, **617.6 tok/s**, tail TPOT **21.553 ms**; the previous receipt had **692.811 ms**, **3.860 s**, **530.5 tok/s**, **24.941 ms**. SGLang's single B16 capacity receipt: TTFT **152.166 ms**, TPOT **16.382 ms**; vLLM MTP B16 has **3.841 s** TTFT and **8.149 ms** TPOT, so its throughput mode has a different startup tradeoff. | About 1.75 times the 12.32 ms shared read floor before KV and compute. The wasted draft passes with no verification rows were removed (`56f4babfc`); this does not remove all host/pass boundaries. Use batch capacity/acceptance/cost policy, not unconditional speculation or a new B16-only mode. | same ModelOS floor; `bench-qwen38-27b-nvfp4-sglang-b16-capacity-r1` (one sample); vLLM standard receipt above |
| 27B long-context agent requests | On the earlier strong receipt, 448/27,648/48,064/75,520 inputs complete with TTFT **0.218/5.104/8.484/15.459 s**, TPOT **14.14/16.48/14.94/16.02 ms**; **156,224 inputs time out with zero output**. A later diagnostic receipt is slower and also misses that longest request. Full configured context 262,144 is capacity, not proof of full-context attainment. | KV can fall wholly into RAM. About 17 GB read at 19 GB/s is already **0.89 s per full sweep**, and attention may reread it across waves; this is not the 12.32 ms weight-only case. Later prompt records prove progress past 8192 (8192→16384→24576→32768) with **26–60 s** prepared-to-retired intervals that include owner/device time. The gap is placement/access pattern, repeated waves and admission/activation, not evidence of total deadlock. | `bench-agentx-27b-modelos-sample20-1795929554159638903`; later `...1795932781382641811` |
| Flash decode, composed | Passing function receipt completes **5×128 outputs**, coherent text. Decode round aggregates: **355 stages** median, GPU-wait **274.5 ms**, plan **119.6 ms**, fill **93.2 ms**, CPU compute **82.4 ms**, first **14.7 ms**. Stage-sum/wall median **0.99** across 211 consecutive rounds. | About **0.77 ms per fenced stage**; no substantial round-level overlap is demonstrated. Earlier captured receipts have GPU about **24.6 ms**, plan **1.5 ms**; these are different trees/workloads, not a controlled speedup. Ideal resident dense read about **2.45 ms/window**, plus routed Expert reads (earlier estimate up to **0.57 ms/row**). Strata historical **13.2 ms/6-token window** is a different useful-token denominator. Do not label host-inclusive `gpu` as isolated device kernel time. | `bench-flash-sharegpt-1client-function-1795948944506396681`; existing item-18 cross-receipt analysis |
| Flash prefill | Same function run: 15 prefill rounds, round-sum medians plan **88.3**, fill **173.5**, CPU compute **95.9**, GPU-wait **383.1**, first **36.6 ms**, about **333 stages**. Large-chunk AgentX receipt has **752–783 stages**, **5.5–6.0 s** GPU-wait, first **1.4–1.9 s**. A solo 448-input request completes at TTFT **21.9 s**, TPOT about **320 ms** in the other solo receipt. | No defensible whole-prefill hardware floor without active bytes/precision/routed rows. One 2 MB miss's earlier estimates: CPU **38 µs**, PCIe **105 µs**, disk **215 µs**, before queue/format work. `first` spans round open to layer-0 routing and overlaps those costs; it is not a fixed PLE cost or an independent amount to add. General bottleneck is stage granularity, then source/compute overlap. | function receipt above; `bench-agentx-flash-modelos-sample20-1795940600804716210`; completed short request `...1795939162392934586` |
| Cold start and wake | 0.6B five-sample QEMU→first **8.814 s**, guest-resume→first **4.951 s**. 27B corresponding **11.474/8.016 s**. Corrected Flash cold has **one completed sample**, **66.846/63.281 s**, versus llama.cpp's **50.714/46.646 s** single sample. 0.6B retained activation Ready median **1.185 s** (five), not all models' wake time. | QEMU RAM initialization, boot/GPU replay, activation/code preparation and first inference are different intervals. 21 GB upload is at least **0.33 s** at nominal PCIe or **1.11 s** at 19 GB/s; neither explains tens of seconds of CPU binding. The corrected Flash result is slower and censored at sample 2; old 4.39 s “Flash” was default 0.6B. | cold IDs in section 14; activation `bench-activation-modelos-qwen-1795892341137307534` |
| Multi-model RQ1 | Existing six-model small-model run: **1,346/1,800** complete versus fixed **1,169/1,800**, same frozen model/corpus series. Large count-2 after first-Step fix: **2/9 observed** (10 planned); count-4 **2/16 observed** (20 planned); last count-6 **3/23 observed** (30 planned), **75 output tokens** including three partial; count-8 ends in setup before requests. | The small-model pair is not evidence for the large-model population. Large runs are activation/room/serial-execution limited with 20-min censoring, not near an aggregate FLOP roof. Activation creates head-of-line waits and RAM-fragmentation pressure. Model count, readiness, offered/observed/completed requests and SLO goodput must be reported separately. | small `bench-rq1-count-6-modelos-1795846638875146452` / fixed `...1795854081280648697`; large `...1795938009556582055`, `...1795946569176286514`, `...1795955236818548537`, `...1795956773641535970` |

The raw logs also bound what can be attributed. In the 8B receipt, matched
visible decode records give GPU-clock medians 12.030 ms for B1 (short and
long prompts combined, 335 pairs) and 11.220 ms for B16 (105 pairs). There
are 21 ring-drop reports, so these are not a complete all-round partition;
subtracting the combined B1 GPU median from the short-prompt client median
would be invalid. In the 0.6B B128 receipt the visible GPU cohorts vary from
one to 99 Requests, with many two-Request rounds; 97 drop reports prevent a
whole-run dispatch census. This strengthens the batching/observability
question but does not establish a particular scheduler defect.

The table deliberately uses older valid floor receipts where the newest
attempt has no measurements. Latest B128 SGLang/ModelOS setup failures and
vLLM's interrupted 27B rerun are not zero throughput. The full latest tree has
not run every floor; no current all-model superiority claim follows.

### Mechanisms present in the comparison engines

This is a comparison to the source already installed in the Workspace and
its recorded versions, not a claim to rank every newly released engine.
Primary source locations: SGLang `srt/model_executor/runner/` graph runners,
`srt/managers/scheduler.py::event_loop_overlap`, `srt/mem_cache/radix_cache.py`;
vLLM `compilation/cuda_graph.py`, `v1/core/sched/scheduler.py`, and
`config/speculative.py::num_speculative_tokens_per_batch_size`. Baseline
performance belongs to the exact version/configuration in each receipt.

| Mechanism | Comparison engine behavior | Actual ModelOS difference and remedy |
|---|---|---|
| One graph replay per decode forward | Original kernels for the supported shape execute through a retained CUDA graph; eager/segmented fallbacks and multi-pass speculation still exist. | Dense native already retains one full Program, and now reuses exact automatic prefill encodings too. Flash recomposes many segments. Bring the latter to the same complete-region Program contract instead of treating removal of CUDA as sufficient. |
| CPU scheduling overlaps GPU execution | SGLang's overlap loop prepares the next batch while work is pending, with explicit non-overlap cases. | ModelOS has copy/worker overlap but generally waits for current segment drainage before discovering/preparing the next. Precompute shape-stable descriptors and next-row tables in independent retained storage; preserve current operand readers until their fences. |
| Continuous batching and chunked prefill | Baseline schedulers manage token budgets, decode-first work and chunking; mixed prefill/decode depends on engine options. | Row admission and 8192 logical chunks are present. Physical waves, cacheable recurrent boundaries, RAM placement and repeated prime passes still dominate some prompts. Compare capacity and lifecycle, not just the configured chunk number. |
| Paged/radix KV and prefixes | Original engines reserve blocks, share valid prefixes, and evict by policy; hybrid recurrent state has stricter checkpoint boundaries than append-only attention KV. | Object-backed extents, a radix prefix index and Version-proved snapshots exist. Same-tier fallback and remaining snapshot/activation duplication can defeat VRAM use; same-tier delta growth is already implemented. Do not call a single VA range “mixed-tier working” without a served-kernel proof. |
| Capacity/cost-aware speculation | Available rows, load and acceptance can change whether speculation is profitable; vLLM exposes per-batch-size speculative-token schedules. | The 16-row no-spare rule is repaired, but a general cost/acceptance table for target/prime/draft remains incomplete. First preserve the committed-state contract, then use batch checkpoints to evaluate the policy. |

## 12. Unnecessary failures: cause, status and general repair

| Incident | Established cause and present status | General repair, without changing a scene to pass |
|---|---|---|
| 11-28 22:58 OOM during Flash llama.cpp sessions | The coordinator records a pod OOM/restart and stopped this session scene. The selected evidence does not include a complete contemporaneous node/process breakdown. It does not establish a model memory leak or the same cause as 10:30. | Apply the existing host-memory reservation/supervision to the full lifetime: guest RAM, generic-loader ROMs, parent/client RSS, page/cache pressure and simultaneous builders. Record effective enclosing cgroup limits and watchdog failures. No automatic larger guest or repeat of this opponent. |
| 11-29 10:30 OOM during large count-6 setup | Kernel evidence explicitly says **global_oom**, then the Workspace cgroup is killed with `memory.oom.group`. Last job RSS **32.10 GiB**, recorded peak **32.15 GiB**; no proof that this job exceeded its own budget. No final/request receipt exists. | Per-job RSS does not bound the node's aggregate memory. `eval/memory.py` already has a shared ledger and enclosing-cgroup accounting; verify all build/guest paths use it and include latent RAM/loader growth. Treat this run as unscored, never as a serving failure or zero-completion point. |
| Flash copies activate every 42–43 s | Count-8 binds Instances 1–6 at **9.105/52.520/95.826/138.205/180.596/223.405 s**. Residency→Code takes **20.6–21.6 s**, Code→Acceptance **12.4–12.8 s**. This is serial setup, not evidence that disk bandwidth alone is slow. | Separate immutable inspection/relocation from per-Instance allocation and state. Retain actual uploaded-module geometry (the earlier `3758dae50` removed repeated CUBIN inspection on room retries); pipeline independent disk/map/copy work. Keep code/weights shared only with their ownership/Version proofs. Missing substage attribution is recorded as unknown, not measured away in a new scene. |
| Count-8 setup exceeds 240 s | Copy5/Instance7 is still loading near 232.7 s; another copy remains accepted/queued with no Instance yet. No request is offered. No bind/Instance error is logged. | Fix general activation cost and fitting-room scheduling. Do not increase the frozen readiness deadline or label setup failure an SLO completion number. Queue admission, registration, loading and Ready need distinct observable states. |
| Failed graph arena retries | Count-6 needed **5.15 GiB** contiguous arena with only **3.5–5 GiB** largest gaps despite sufficient total free RAM. Repeated Body preparation replayed cache declarations, then a pre-I/O wait consumed the device watchdog. Idempotent cache admission and suspended pre-residency room retention were fixed. | Plan from actual aligned extents; make every pre-I/O retry side-effect-free/idempotent, preserving original source/ticket. Start I/O deadlines at actual admission, not while waiting for memory. General split-capable object arenas require valid Mapping/range semantics before use. |
| Second Flash copy cannot bind CPU workers | Original AP dispatcher admitted one registration per core, then rejected another live Instance. `75186fe94` keeps disjoint SPSC registrations and independent stopped acknowledgements; subsequent count-4 copies bind. | A core services multiple retained Op sources, not one global model slot. Preserve pin/unlink/STOPPED lifetimes. This repair does not change row budgets or make count-4's long requests complete. |
| Cold request routes to the wrong model | `POST /generate` selected instance0/0.6B; Flash registered later as instance2. The measured 4.39 s receipt was mislabeled. `cold.py` now propagates the common endpoint override. | Resolve model identity after registration; retain requested and observed instance/model identity in the receipt. Distinguish QEMU start, guest resume, Ready and first token. The corrected single Flash sample cannot replace a five-sample headline median. |
| Control stats stops count-16 setup | Eight-row scratch did not hold all registry rows. `44afd6e4c` sized it to the existing transport buffer; tests include the wider registry. | Size/stream from registry data and honor partial writes. Test around buffer boundaries once with focused fixtures, not by rerunning every count point. |
| Bootstrap GSP refusal | A dirty-tree function failure was later followed by a clean five-request success; separately a clean budget-off bootstrap refused at tape **0x743a8ca**, op5, expected kind0x25/33 bytes. The original receive diagnostic `a4f5754cb` retained cursors/headers; a later budget-off run did not reproduce it. The newest clean preemption-off boot reproduces refusal with receive head **0xbadf2100**, tail **4**, header-observation flag **0**: rejection is at counter validation **before DMA header access**. | Keep the original framing/credits/reset and first refusal evidence. A later successful boot is not proof that a diagnostic fixed the refusal, and “dirty tree” does not explain the separate clean failure or this new counter refusal. The zero header-observation flag is not measured zero payload data. No speculative protocol relaxation or repeated full scenes during review. |
| Shared-tree/driver failures | Earlier failed checks left an uncommitted five-file increment while another run owned the tree; this was corrected. A later private wrapper closed FD8 before its child tried to unlock it; source was already checked/committed, and only the data step was recovered. | Same-held-lock edit/test/commit transaction, withdraw only its own uncommitted edits on failure, propagate required descriptors, dry-run queued work, and retain raw logs. These are orchestration failures, not model/kernel failures; they need no new GPU experiment to diagnose. |

The OOM evidence for 10:30 is retained in the Workspace's existing incident
receipt `large-count6-interruption-workspace-oom-r1.log`; public conclusions
need no node inventory or other Workspace data. Root storage eviction on
11-27 was a separate incident and is not relabeled as either of these OOMs.

## 13. Work order and test checkpoints

The active order in todo is **design gaps → general bottleneck repairs → one
batched validation checkpoint → frozen result collection**. Historical
“done on host evidence” rows below that queue are receipts, not a renewed
claim that every design requirement is met.

1. Reconcile the common Program/graph-region/Join contract and model-specific
   state/operand lifetimes (4/4c/5/9b). Keep both producers; reduce artificial
   submission boundaries without changing original kernels.
2. Resolve general memory/source contracts: tier-aware KV ranges, the existing same-tier delta-growth contract,
   recurrent snapshot ownership, idempotent activation retries and total lifecycle memory
   accounting (6/10/13). This includes correctness and OOM diagnosis, not a
   new memory gate or a per-scene larger allowance.
3. Finish known-family versus arbitrary-architecture extension contracts and
   qualify wired hardware mechanisms from existing evidence (4a/7). State
   what remains unsupported rather than counting a host test as deployment.
4. Then prioritize measured general costs: Flash staged execution; repeated
   activation CPU work; RAM-backed long prefill; CPU/descriptor/logging work
   on otherwise bandwidth-near dense models (18). RQ1 attainment follows
   these mechanisms, not another count-specific tuning loop (19).

Focused tests after each actual change cover only that contract (for
example graph-region command/operand equivalence; Commit/cancel/release;
room retry with no I/O; full/partial diagnostic buffers). Add the affected
compile check when needed. **Do not run OS variants, all model suites,
freestanding or a GPU scene after every increment.**

Batch checkpoints, selected after this review:

- **C1, contract/function checkpoint:** after the related graph/state/tier
  changes form a reviewable batch, run the full required host confirmation
  and freestanding once on a committed clean tree. One bounded existing GPU
  function scene then checks the changed end-to-end mechanism, only if the
  host evidence cannot establish it. Preserve coherent text, Commit and
  cancellation/ownership results; no all-complete attainment gate is added.
- **C2, bottleneck checkpoint:** after the general cost fixes for one
  mechanism are batched, choose the smallest existing floor or recorded
  session that distinguishes the claimed improvement. Reuse existing
  opponent receipts, retain misses and slow samples, and cap each performance job at
  20 minutes using the existing runner. No new scene/settings or per-patch
  full run.
- **C3, frozen collection:** only when the relevant design/function gaps are
  addressed, collect remaining unrun frozen points. Keep setup failures,
  unobserved requests and SLO misses explicit; never rerun a completed
  opponent. A regression discovered at a checkpoint returns to its focused
  contract tests, not a cascade of full suites.

No new checkpoint run is queued by this document. No new measurement was
needed to establish the structural findings; missing CPU/device partitions,
compute roof and hardware scheduling engagement stay explicitly unknown.

## 14. Receipt lookup and limits

`results/index.jsonl` preserves metadata; raw `done.json`, client results,
request rows and guest logs in the corresponding job directory are the
source for each number. Parent `pass_`/“no segment finished” alone is not an
interpretation of closed-loop samples or censored recorded sessions.

- Short requests: `bench-short-requests-modelos-1795965106505733299` (source
  `15098d8f4`, result `542d8ac9b`; includes `f204a1c45`); previous preparation
  evidence `bench-short-requests-modelos-1795963456860677572`.
- Cold 0.6B/27B: `bench-cold-start-modelos-1795645466122989356`,
  `bench-cold-start-27b-modelos-sample20-1795867403324364067`.
- Correct Flash cold: `bench-cold-start-flash-modelos-sample20-1795940616315131046`
  (`cold-0` is the completed sample; parent interrupted); existing comparison
  `bench-cold-start-flash-llamacpp-sample20-1795904296590405891` (one sample).
- Flash function: `bench-flash-sharegpt-1client-function-1795948944506396681`
  on `0abf7b946`. The item-18 stage analysis spans different trees and counts
  first-touch per request; it is not a same-binary capture/composition ablation.
- Large budget off/on: `bench-rq3-budget-large-off-sample20-1795959263793482725`
  and `bench-rq3-budget-large-on-sample20-1795961077986436151` are
  the budget pair: observed **1/9** versus
  **2/9**, each 10 planned, with source/logging differences and censoring;
  no whole-run win is inferred from that pair.
- Scheduling default `bench-rq3-chat-27b-on-sample20-1795963523609449057`
  and priority-off suffix `1795962288975530965`: each **3/10**, **280 outputs**.
  Default chat first tokens **51.622/175.251 s**, off **49.753/163.017 s**;
  scheduling records select bootstrap Instance2 with one contender, not both
  business Instances3/4. Profile and
  source-provenance limits are retained in todo. The later preemption-off
  `bench-rq3-chat-27b-no-preemption-sample20-1795964759317570813`
  fails scene-owner readiness with no request rows. Its raw boot log
  reproduces the receive-counter refusal (head0xbadf2100/tail4/header0)
  before reading a DMA header; it supplies no completion/latency comparison. Neither failure nor missing concurrent
  readiness justifies rerunning the default during this review.
