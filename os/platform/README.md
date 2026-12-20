# Platform envelope

## What it does

CPU boot glue, firmware discovery, processor startup, serial output, clock,
RAM-object access, TLS and the shared CPU MMIO service. Startup and serving
advance through the existing engine owner loop; each stage retains its disk,
System or Image owners for their whole lifetime. Device implementations
live in `os/disk`, `os/gpu`, `os/nic` and `os/pci`; no device compatibility entry
remains in this module.

## Public interface

`entry::start_kernel` is the assembly handoff. It initializes the CPU envelope
and runs the existing engine boot and serving owners. The activation owner
keeps its serving and failure flags directly; `system::System::poll` advances metadata reads through the same
DiskDevice and Step completion path as payload initialization.
`objects::with_memory` borrows the one ObjectMemory table for allocation,
release, RAM admission, accounting and Instance ownership. `ram_cpu_address`
returns the current RAM Object's CPU alias; physical addresses stay in its metadata.
The other platform ports supply serial/clock, core rendezvous, RAM Objects,
firmware tables and MMIO mappings to those owners. `acpi::nvme_bar` parses the
platform's installed `NVDM` requester-domain handoff for the original NVMe
queue and retained GPU BAR1 owner; the wire contract and physical deployment
conditions are in `os/disk/README.md`. The platform retains the actual IOMMU
mappings; a firmware record never installs them.
`processor::owner_cycles` reads architectural fixed counter 1 on the owner
core when CPUID exposes it; it never substitutes the elapsed TSC. The fixed
counter counts OS/user unhalted cycles, without overflow interrupts. Its width
accompanies the observation for wrapping differences. The installed wake/timer
and spurious entries count actual external interrupt deliveries on all cores.
`execution_counts` observes acknowledged online permanent contexts, including
parked APs; it is not a scheduler-thread count or the configured vCPU count.
Host builds return missing hardware observations.
Startup, worker wakes and cache/TLB rendezvous share one ordered APIC ICR
sender. Firmware MADT entry lengths are checked before local APIC fields are read.

The System disk is `disk::nvme_device::Disk`, created by its asynchronous
`begin`/`Startup::poll` mechanism. System retains the namespace pin, Move cell
and final metadata destinations through the actual Step fence, including
timeout or uncertain completion. There is no per-read staging copy or private
polling loop. Model Images use `disk::virtio_blk::ModelDisk`.
The physical GPU claim, restore, spaces and channels live in `gpu::device`.
Moving these modules does not prove device completion or model readiness.

## Dependencies

The one Memory Object table, engine owners, firmware/CPU instructions and the
common resource types. The TLS owner retains the std text component's charged
backing; core startup and Expert workers do not share its thread-local state.
Dynamic TLS uses the linked module's offset directly in that installed block.
RAM DMA addresses are physical observations. CPU users obtain the validated
current Object's direct-map alias through the existing RAM access port.

## Testing

Run the `platform::` library subset through `os/Cargo.toml`, using the Workspace's queued `cargo` command. These CPU cases simulate privileged
operations. `./modelos build` checks the assembly/runtime link; the unified
`./modelos test boot` modes provide actual serial, HTTP and device evidence.
Guest starts, HTTP responses, whole-job success and model inference are counted
separately. A source relocation alone adds no physical qualification.

The Linux `linux-vendor` build reads CLOCK_MONOTONIC at the existing clock
seam so the shared placement and source-cost policy observes elapsed time.
Bare-metal execution keeps its calibrated TSC clock.

## Warm entry

A trusted replacement receives a pinned, page-aligned `handoff::Record`.
Its first 4096 bytes copy the original loader page. The reserved tail at
`0xf00` carries a marker and its complement. A missing marker pair means
cold boot. A torn marker, bad version, impossible frequency, incompatible
record size or overlapping reservation halts warm startup. No successor
may bootstrap hardware from a rejected handoff.

`entry::admit_memory` first excludes the current kernel from E820 RAM,
then imports the record and pins every fixed System range before any heap
or device allocation. These include the live arenas and sector-padded
payload destinations. Staging a successor uses the same allocator and
cannot claim these Objects. System admission checks the placement, kind
and original source of each row before consuming any pin. Only ordinary
payloads are read again. The previous TSC frequency is retained. The owner keeps
the incoming record immutable and reuses one separate outgoing allocation
across retries. After CPU and device work drains, each AP acknowledges
leaving the dispatch loop before the BSP sends INIT. A failed rendezvous
requires a cold restart.

### Running a trusted update

Use a prepared Workspace with the matching Linux role, capture, GPU and
read-only model disks. Start from a cold build that already contains this
loader. Keep both revisions in Git. From the repository root run

```sh
./modelos build
MODELOS_WARM=1 python3 tools/serve.py
```

On a prepared host with a different PCI address, also set
`MODELOS_WARM_GPU` to the full host address of the GPU (function 0).
The launcher checks for an NVIDIA display controller and an optional
same-slot NVIDIA audio function. This does not change driver bindings,
the captured GPU identity or the GPU lock. The original boot capture
must still match the card.

Use the evidence directory printed by the server. In a second shell on
the same host, select the candidate source in the build worktree and run

```sh
device="$evidence/guest/warm.bin"
python3 -m eval.replace "$device"
./modelos build --warm --dry-run
./modelos build --warm
python3 -m eval.replace "$device" --generation 0 --candidate "$(git rev-parse HEAD)" \
    --probe-url http://127.0.0.1:8000
```

Use the reported generation for subsequent updates. A dry run compares
the cold receipt, source paths, compiler, flags and inputs. It returns
`restart-required` with a reason for incompatible changes. `warm-reload`
requests disk reads. `warm-reuse` allows the guest to reuse weights only
after matching their sources and physical extents. The final check also
covers the currently running revision and the attached disk identities.
The warm build links the sole replacement ELF without rewriting disks.

The host and candidate are trusted. A private 128 MiB ivshmem window
carries one ELF at a time. Only its owner may publish. No HTTP route takes
executable images. The optional probe submits the same greedy request
before and after the jump. Its result reports both token sequences,
mismatch count, first differing index, weight hits and misses, and elapsed
time from publication to readiness and to the first returned token.
An interrupted probe cannot undo a successful transfer. Add
`--cold-corpus "$corpus"` to reuse the first 128-ID text and single
output token of the cold test. Otherwise the prompt requests 32 tokens.
Compare both IDs and text against the independent cold receipt.

`guest_stage_ns` measures ELF staging, drain, device and CPU shutdown,
entry until the new owner finds the mailbox, and restoration until ready.
The native weight counters distinguish logical bytes reused from completed
disk transfer bytes. A retry for RAM alone does not count as a disk read.
The serial log records GSP TX, RX and next sequence at claim and after
successful schedule and cache-flush replies.

For GPU runs QEMU logs its VFIO reset paths to `warm.trace`. The host
reports the matching lines since publication in `vfio_reset_events`.
An empty array means no additional traced calls. A null value means
there was no usable trace or no earlier reset to establish coverage.
Neither result alone establishes physical GPU continuity.

The old image validates and stages all segments before it stops taking
requests. It finishes buffered work and waits for replies and GPU work to
drain. A refusal before sealing releases the staged image and keeps the
old service. After sealing, the owner stops the emulated NIC and disks,
detaches runtime GPU mappings, stops the other cores and enters the new
image. A failure after sealing needs a cold restart. Never overwrite a
timed-out command. The new owner publishes readiness after the network
and all boot Instances are ready. Clients reconnect. TCP sessions, KV,
loaded policies and live tuning changes do not migrate.

The [KVM test](../../tests/warm/README.md) covers CPU and emulated device
transitions. Physical GPU takeover, firmware continuity and equivalent
inference still require a device run.
