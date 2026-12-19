# Disk object moves

`Reader` lends read-only ports over one already admitted BlockQueue. The
posting port keeps ownership until all accepted commands drain; another port
receives Busy and cannot poll those completions. An uncertain queue error
keeps its owners and refuses new readers. Source extent records are bounded
against the selected device once at external admission; queue lanes borrow the
same immutable table. The System disk reuses its GPT-admitted partition.
ExtentQueue and DiskDevice keep their original namespace and Move logic. Ports never reopen a ModelDisk,
duplicate its rings, or inherit write/flush authority. Host fixtures check
the actual copied bytes, completion ownership and uncertain-error retention;
physical runtime copies still need their first guest qualification.

The [tuning endpoint](../server/README.md#joint-runtime-tuning) caps new
logical reads per `ReadLanes`. A lower limit counts outstanding tags on all
lanes until collection. The physical queues and DMA buffers stay in place.

DiskDevice executes the existing Step Move through one Rust BlockQueue.
Each owner pass posts and drains only the transport's declared command
capacity, without waiting for DMA. Virtio binds every queue advertised by the negotiated MQ feature. Each
negotiates up to 128 descriptors (42 three-descriptor reads), with physical
slices capped at 4 MiB. Queue records, rings and header/status slots occupy
three charged Objects per disk; payload DMA goes directly to final pinned RAM.
The unused generic scratch adapter retains depth one; it is not the Native
activation data path. All accepted reads drain before
one Move completion, including when an earlier command failed. Writes retain
their ordered data-then-flush path, filling the same admitted command capacity
before waiting for all data and then the queued durability fence.

The same virtio initializer exposes explicit writable cache access only with
write/FLUSH authority. Its data descriptors use original pinned RAM, distribute
writes over every negotiated queue and send a payload-free FLUSH only after all
rings drain. A read-only Image cannot acquire write authority through this API.
These wire cases are CPU-tested; real writable cache serving remains unwired.

ObjectMove::begin atomically exchanges the frame's sole pin for a
namespace-confined plan in that same table. Busy/NoSpace preserve the original
pin; a refused transport rolls its unposted reservation back before returning
the source pin. Accepted or uncertain work never reconstructs a CPU alias.
CPU fixtures cover delayed flush, exact bytes on readback at a different RAM
address, pin refusal and unknown completion; these are not guest disk results.
The stationary Migration and ObjectMove reuse their original transport after
a terminal fenced operation. Rearming cannot reset uncertain ownership or
discard a live plan. The round-trip fixture uses the same queue for both
directions; boxed device ownership forwards every transport capability.

ObjectMove retains the non-Copy ObjectMemory plan; data and queued flush must
finish before it publishes the destination. Unknown completion retains all
backings and DMA metadata. ExtentQueue remains the read-only source projection;
The cache disk's base offset is applied by the device that posts to the queue.
A transport
refuses an out-of-range or unwritable slice when it is posted; there is no
separate validate pass over the whole Move. NvmeBlockQueue exposes the
admitted SQ depth minus its required empty entry, with the same retained PRP
and command records; it no longer inherits the single-buffer trait default.

`nvme.rs` owns each controller queue's SQ/CQ, phase, CID and PRP-list geometry.
Queues borrow charged Object-backed DMA storage with independent CPU and bus
addresses. Their depth comes from that storage; no model or fixed request table
is compiled into the transport. Doorbell failures or foreign completions retain
ownership. Namespace data comes from Identify and an explicit selected NSID;
write permission is never inferred from unused sectors.

`NvmeBlockQueue` binds this queue into the same DiskDevice and ObjectMove path.
It supports aligned read, write and ordered queued flush. Image readers issue
sector-enclosing reads directly into their retained destination RAM and keep
logical byte ranges separate from sector padding. The unused depth-one scratch
adapter has been removed. Writes stay within the admitted cache extent and do
not read-modify-write neighbouring sectors. Peer bus addresses come from a
proved BAR mapping, never from a GPU physical offset.

`nvme/controller.rs` owns bounded asynchronous disable/drain, Identify for the
explicit NSID, and admin Create CQ/SQ completion. It checks CAP queue/page
geometry and the namespace's LBA format/MDTS before exposing an I/O queue.
Stop disables the controller and PCI bus mastering, then waits for the
platform's actual DMA-drain proof. A timeout or unknown completion never grants
permission to free DMA Objects. Failed block-adapter admission returns the
controller and its other owners so recovery remains reachable.

Platform PCI takeover/drain wiring and actual NVMe/BAR first use remain unfinished. CPU queue fixtures cannot establish physical DMA or serving output.

Memory-side addresses carry `Location` through DiskDevice, ExtentQueue and
NvmeBlockQueue, which holds PeerDma directly. The boot queue starts with the
x86 identity RAM DMA mapping.
For QEMU's emulated NVMe (1b36:0010) without a guest IOMMU, `pci_dma_*`
uses the guest PCI address space. Space::new connects that same queue's mapper
to the retained Restore's actual claimed PCI BAR1 bus address in that domain. Space binds `PeerDma`
only after the existing BAR Window has completed MMU mapping and readback. Contiguous slices end at BAR
segment boundaries, so PRP construction never spans an inherited BAR gap.
The same shared `PeerDma` holds the optional route from boot onward; no outer
DMA adapter forwards the same calls. Queue, PRPs, depth and Move completion stay shared.

`PeerDma` directly uses the original retained GSP owner and acknowledged client
and subdevice handles. Before NVMe publication and after CQ, it issues
`NV2080_CTRL_CMD_FB_FLUSH_GPU_CACHE`: VIDEO_MEMORY, full-cache writeback and
invalidation, then FB flush. The successful matching firmware reply is the
visibility fence; CPU fences, MMU invalidation and CQ alone cannot release the
Move. Busy and failure retain its exact data/phase key and original owners.
Schedule replacement cannot consume a peer request's reply. Completed NVMe
records are visited without blocking a different record's pending fence.
The control ABI is NVIDIA's `ctrl2080fb.h` and
[`kmemsysFlushGpuCache_IMPL`](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/main/src/nvidia/src/kernel/gpu/mem_sys/kern_mem_sys_ctrl.c).

Physical NVMe uses the same mapper after the platform supplies its installed
requester-domain route in a checksum-checked ACPI `NVDM` table. The payload is
56 little-endian bytes: `u32 version=1`, `u32 flags=1`, NVMe `u32 bdf, identity`,
GPU `u32 bdf, identity`, then `u64 cpu_bar1, bar1_bytes, dma_bar1, dma_limit`.
BDF is segment-zero `bus<<8 | device<<3 | function`; identity is PCI config word
0 (`device<<16 | vendor`); `dma_limit` is the exclusive IOMMU aperture end.
Flags=1 transfers an already active identity RAM DMA domain and a retained
BAR1 peer mapping, including every intervening guest/host IOMMU. The platform
keeps those translations and the PCI topology alive through all accepted DMA
and GPU visibility fences, until actual reset/drain. The table is a firmware
handoff of that ownership; it does not program or prove the mapping itself.

The parser checks the exact current requester and GPU identities, claimed CPU
BAR1 resource and full DMA range against the supplied aperture before binding.
An absent/mismatched physical route leaves peer DMA unavailable. NVMe discovery
uses the existing PCI bridge/multifunction walk, including passed-through
controllers behind bridges. The QEMU emulated controller without a guest IOMMU
keeps its existing guest PCI address-domain binding. CPU UC mapping and
`ROLE_NVME_PEER_BOUND` report software binding, not a physical routing result.

For a platform with an available controller, `eval.guest.launch(...,
nvme="0000:bb:dd.f")` assigns the already VFIO-bound controller in place of the
emulated System disk, before the existing GPU functions. Namespace 1 must hold
the System Image; file-backed `timing_disk`/`firmware_disk` controllers are
replaced by that assignment. Model-disk
virtio devices and the existing NVMe/Move entry remain unchanged. The launch
command accepts the platform's payload as `-acpitable
sig=NVDM,rev=1,data=/path/to/qualified-domain.bin` through its existing boot
payload handling. Generate those 56 payload bytes with Python's
`struct.pack("<6I4Q", 1, 1, nvme_bdf, nvme_identity, gpu_bdf, gpu_identity,
cpu_bar1, bar1_bytes, dma_bar1, dma_limit)` from the actual assigned domain.
This is an explicit platform handoff, never an inferred CPU BAR alias.

Required deployment work on g485/lab: provide a separate guest-assignable
controller containing the System Image, assign its complete IOMMU group, and
install/retain identity RAM plus GPU BAR1 mappings in that requester's domain.
If VFIO uses guest addresses as IOVAs, place BAR1 inside the host aperture and
regenerate the single bootstrap Image's matching BAR facts before publishing
that route. Do not publish a record for the currently rejected high BAR range.
Guest firmware must preserve those exact BDFs/BAR assignments and expose NVDM
only for that installed mapping. No running host storage is detached here.
The pod's 2026-12-03 inventory still has only `0000:01:00.0`, driven by `nvme`;
its `nvme0n1p3` backs `/local-nvme`. The retained lab inventory likewise has no
available controller. Physical first use therefore needs that platform/device
provisioning; check GPU consumer bytes, BAR gaps, before/CQ/after ordering,
Busy/error ownership and Move-fence drainage in the unified device batch.
Existing g485 scenes pass GPU functions with file-backed emulated
NVMe/virtio disks; none currently selects a physical NVMe. The original VFIO logs also record
BAR DMA map errors (`-22`): `gpu-bootstrap-r1/guest/eval-boot.log` and
`native-channels-r1/guest/eval-boot.log` under `/workspaces/modelos/jobs/`.
The emulated controller's guest-domain mechanism follows
[QEMU's `nvme_addr_write`](https://github.com/qemu/qemu/blob/v10.0.0/hw/nvme/ctrl.c).
Host queue and firmware substitutes test address translation, bounded slices,
phase ownership and retained errors; device first use remains requested.

The current host's IOMMU address width explains a concrete address mismatch in
those logs. On 2026-12-02, the GPU is attached to `dmar1`; both
`/sys/class/iommu/dmar*/intel-iommu/cap` read `e9de008cee690462` (MGAW 42,
SAGAW 0x4). The rejected guest BAR range
`0x380000000000..0x380800000000` exceeds the 42-bit DMA aperture
`0..0x40000000000`; the host BAR1 itself is at `0xc000000000` and fits.
QEMU 10.0.13's type1 backend passes the guest address to
`VFIO_IOMMU_MAP_DMA`; its BAR warning is emitted after that ioctl fails,
not by a guest page-table check. The retained Linux source's
`drivers/vfio/vfio_iommu_type1.c::vaddr_get_pfns` does handle VM_PFNMAP,
while `vfio_dma_do_map` rejects ranges outside the IOMMU aperture with EINVAL.
This identifies an address-width mismatch; the retained log alone does not
identify the precise running-kernel return site or establish that every
lower-address BAR mapping would succeed. [QEMU's mapping path](https://github.com/qemu/qemu/blob/v10.0.0/hw/vfio/container.c#L164)
and [BAR warning](https://github.com/qemu/qemu/blob/v10.0.0/hw/vfio/common.c#L517)
are upstream references.

The checked host runs `7.3.0-070300rc3-generic`, with command line
`BOOT_IMAGE=/vmlinuz-7.3.0-070300rc3-generic root=/dev/mapper/ubuntu--vg-ubuntu--lv ro apparmor=0 crashkernel=2G-4G:320M,4G-32G:512M,32G-64G:1024M,64G-128G:2048M,128G-:4096M`.
The type1 parameters are `allow_unsafe_interrupts=N`,
`disable_hugepages=N`, `dma_entry_limit=65535`. No host kernel or firmware
setting was changed. The local Linux source is not this running host kernel.
The read-only host snapshot and original two-line BAR errors are retained at
`/workspaces/.agent-state/coordinator/pod-agents/t-2129-bar1-route/evidence/`.

Lowering the guest CPU's physical-address limit to 42 bits must be paired
with rebuilding the named bootstrap's `bar2` parameter and publishing its
single replacement Image. `eval/guest.py` currently exposes the host's
46 physical bits; `kernels/capture/program.py::DEFAULTS` and the retained
named bundle record `bar2=0x380000000000`. Changing only the launcher would
violate `gpu/bootstrap/hardware.rs::Plan`'s actual-BAR/facts match. No BAR placement or
Image address change is included here. Without a qualified peer binding,
the production mapper accepts only RAM; VRAM and disk offsets are never
posted as RAM bus addresses.

The live BAR1 instance block is
named by `NV_VIRTUAL_FUNCTION_PRIV_FUNC_BAR1_BLOCK_LOW_ADDR/HIGH_ADDR`
(`0xb80f60/0xb80f64`, Hopper `dev_vm.h`, inherited on Blackwell), not by the
model's private channel PDB. NVIDIA's `kbusBar1InstBlkBind_GH100` binds those
registers and waits for pending/outstanding to clear; `kbusPatchBar1Pdb_GSPCLIENT`
uses GSP's `bar1PdeBase`. The retained domain metadata only carries the private
VAS root. Space now observes the separate BAR1 instance/PDB and preserves
retained mappings when adding owner-only intervals; the private compute root
cannot stand in for that observed BAR1 root.
`PrpLists::storage_bytes(page, slots)` is the allocation/admission geometry:
one controller page per live slot, not one page per queue. The platform reads
CAP.MPSMIN for both queue alignment and this exact allocation. The last-slot
PRP CPU fixture checks that a one-page/four-slot region is refused and that
writing its full list preserves all other slots. Device DMA still needs the
actual boot's NVMe completion; CPU list construction is not that completion.

Physical adapters live here: `nvme_device::Disk::begin` creates the System
NVMe startup owner for existing engine passes; `virtio_blk::ModelDisk` supplies
external catalogue disks over `virtio`. Source admission retains one Reader per
device: zero forks the already admitted NVMe queue, with its GPT partition
offset and shared PeerDma; higher ordinals open virtio once. Activation, weights
and missed Experts project their extents through that same SourceDisk/Move.
BAR routing and pre/post GPU visibility fences remain on the original NVMe
queue. The old platform entries are deleted,
without aliases or a second controller. These adapters depend on PCI and the
shared RAM/MMIO ports. NVMe still uses the same Controller/NvmeBlockQueue.
Test the disk lib subset and virtio fixtures via `os/Cargo.toml` and the canonical
Cargo target; physical boot and DMA use the unified `modelos test boot`.

The model-disk virtio block adapter borrows the shared `pci::virtio` transport;
its per-queue descriptor budget stays local to the block adapter. Feature,
ring and notification mechanism is not duplicated under Disk.

Model-disk admission finds the selected PCI ordinal and stops at that actual
function. It keeps enumeration order and multifunction/class checks, without
scanning later unrelated buses or retaining a fixed eight-function table.
A missing ordinal still requires a complete walk and is reported as missing.
`virtio_blk/discovery.rs` contains this same configuration-read walk and its two CPU
cases. Run them directly with `rustc --test` into the canonical build; they
need no privileged PCI access. Full transport tests run through Cargo.

Controller, virtio discovery and their tests are ordinary Rust submodules
under `nvme/` and `virtio_blk/`. Module ownership and Cargo discovery follow
the source layout; no path aliases or compatibility source copies remain.

The optional shipped-weight-table CPU fixture reads `MODELOS_GRAPH_PARTS`.
Set it to the `path` declared by the selected Image's parts manifest before
running `disk::extents::tests::the_shipped_weight_table_posts_only_sector_aligned_sources`.
Without that configured artifact it remains an optional fixture; no
Workspace-specific artifact path is compiled into the disk transport.

Read-only source ports retain one canonical device and its original rings.
A whole-source port owns the untagged completion group exclusively. A lane
port lends exactly one negotiated physical queue: independent queues may run
concurrently, while two ports on the same queue cannot consume each other's
completions. Whole-source traffic waits until every lane drained, and lanes
wait while a whole-source command is accepted. An uncertain completion keeps
all accepted destinations and the shared source owned until the Instance resets. No FIFO
ordering across physical queues, reopen/reset, or write authority is inferred.

WeightReader, Body loads and activation cache fills append source reads through
the same ReadLanes Step interface, borrowing the source owner's existing pin.
Body metadata and native pieces use every Image lane; weight loads and cache
fill follow those lanes, and COPY follows both complete disk ranges in the
original activation Step. Runtime lanes share one open StepTicket, so a completed lane
can accept another read while its peers run. Callers lend the retained target
Object and payload offset, and disk DMA writes it directly. The common completion
record saves sector neighbours and restores only those edges after the original
node fences, before returning the tag. Overlapping rounded target spans are
submitted serially so each snapshot includes earlier landed payloads. Read
admission selects its lane once; fills retry from `read` returning false. Expert
slots reserve padding separately from neighbouring slots; PLE has small retained
row destinations. Once every tag is collected, the reader seals the Step and
keeps its node/state storage for the next reads. ReadTiming retains summed device
busy time, edge-restoration time and logical bytes. Private Body backings use
the same completion with their whole transfer as payload, requiring no snapshot.

System GPT and catalogue reads also use DiskDevice and StepTicket, advanced
once per startup owner pass. DMA writes the retained metadata allocations
directly; the two small prefix reads reuse one block beside the stable Move
cell. Timeouts and uncertain completions keep the original namespace pin,
queue, Step and destination buffers. Payload handoff uses that same queue.
Each ReadLanes lane retains only a stable Move cell and its completion;
there is no per-lane payload allocation or CPU payload copy.

Linux Flash uses `SourceDisk::from_queue` at the same BlockQueue seam. Its
file callback sits below ExtentQueue and DiskDevice; WeightReader, RAM seeding,
PLE and missed-Expert fills retain their original Move and ReadLanes owners.

ModelDisk directly owns every negotiated virtio queue, its round-robin indices
and the three original DMA allocations. Namespace capacity is stored once for
the disk, while each queue retains one ownership bit per request slot. The
host ring fixtures exercise this same ModelDisk, including independent reader
ports and the ordered write/flush path.

NVMe initialization advances its four admin commands through one post/poll
sequence, preserving the existing phase names and retained error. Block I/O
uses the original command-record index as its queue cookie; the device CID is
still validated by Queue before completion, and that record remains occupied
until the peer visibility fence completes. ReadLanes allocates just its live
lanes; construction is infallible and drained lane storage retires with its
owner, without a separate per-lane retirement state machine.

Image and weight sources use the same physical-lane projection; each native
piece can fill its queue while other pieces read and already fenced pieces
upload. The original Reader still owns each queue through its own completions.
The System NVMe I/O SQ uses one controller page, bounded by CAP.MQES (64
entries at 4 KiB, retaining one empty entry); admin commands keep their small
serial queue. Each I/O slot retains its own PRP page and DmaTransfer record.

SourceDisk stores only its live lane devices in one vector; readers, Body loads
and GPU device numbering use that vector's length. There is no separate lane
count or empty-device state. Drained reader retirement has no pending outcome;
Body retirement still drains model work and retires its retained backings. ReadLanes itself saves
and restores sector neighbours at its original node's completion, before tag
delivery. ModelDisk uses the shared per-request byte limit directly instead of
asking every identical ring for it. External extent bounds and device completion
checks, including NVMe peer visibility, keep their existing admission paths.

ObjectMove appends its single Move to the owner-built Step directly;
the reserved plan remains pinned until that Step and any queued flush drain.

NVMe uses the selected free metadata-slot ordinal as its hardware CID. Completion
checks the device record and directly selects that active slot; command records
and PRP ownership remain held until their original DMA completion is visible.
