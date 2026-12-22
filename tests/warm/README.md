# CPU guest replacement test

Run on an x86_64 KVM host with QEMU, GNU binutils, ld.lld and the
repository Rust toolchain including `x86_64-unknown-none`. The test uses a
temporary directory in the canonical build directory and the same Cargo
target as the role build.

The standalone test boots one vCPU with the entry in `entry.S`.

```sh
python3 tests/warm/run.py
```

To exercise the production CPU startup and shutdown sequence, supply the
unmodified role assembly from the `modelos/v6.18.57` Linux workspace.
The matching role linker script is optional. Without it, the test uses
its own two-segment ELF layout.

```sh
python3 tests/warm/run.py --head "$ROLE/head.S" --linker "$ROLE/vmlinux.lds.S"
```

This mode requires a host exposing AVX2 and 1 GiB pages to KVM. QEMU
starts three vCPUs. On every entry the actual role assembly builds the
page tables, clears BSS and calls the test's `start_kernel` adapter.
The guest initializes the BSP, discovers both APs through the firmware
MADT and starts them with the role trampoline. The host checks that all
three cores came online at every generation. The BSP calls `stop_aps`
before each transfer and can jump only after both APs acknowledge.

Each run uses one QEMU process and one cold boot through a multiboot shim.
The host sends a malformed ELF, checks that the old code refuses it and
then publishes twenty candidates through the production ivshmem device.
Every candidate has a different immediate in its text. The successor
executes that instruction and checks its value against the incoming
handoff generation. Each report includes the image address, retained
page, TSC frequency, guest and host time, and online core count.
Each successor also reports the five intervals from staging through
restoration. The harness checks their order using the retained calibration. A stale
text mapping, an overwritten retained page, a missing generation or a
clock discontinuity fails the run.

Both modes use the production memory, handoff, clock, PCI, MMIO,
mailbox, staging and page-table transition paths. Each generation starts
the NVMe controller, reads and checks a different 4096-byte block using
DMA, negotiates the virtio block queues and initializes a virtio NIC.
Before each jump the guest stops those devices and disables bus mastering.
In the default mode the NIC has no peer. This exercises queue setup and shutdown without TCP
traffic, a model, the serving loop or a physical GPU.

### Exercise whole-image rollback

```sh
python3 tests/warm/run.py --checkpoint --head "$ROLE/head.S" --linker "$ROLE/vmlinux.lds.S"
```

This run requires qemu-img and a QEMU that can save an emulated NVMe
controller. It passes with 11.2.0. QEMU 10.2.1 stops the run before the first
publication with the reason. To select another build, put its directory first
in `PATH`. GPUs and NVMe drives passed through with VFIO stay refused.

The guest keeps the read-only NVMe disk of the default mode and adds a
writable virtio cache on a private qcow2 overlay. Two independently linked images alternate between one 4096-byte write
and two 2048-byte writes, with four and eight TCP slots respectively.
The host connects through a loopback-only QEMU user network. Every boot
and both restored predecessors must serve their own generation byte on a
fresh TCP connection. No model is loaded. Before every jump the host saves
the VM through QMP. Each generation reads its own
4096-byte block through NVMe, writes it to the same cache block and flushes
it. Until the next image arrives it keeps one more NVMe read outstanding.
The disk is limited to 100 reads per second, so most snapshots catch that
read inside the device. The departing owner takes the completion, checks RAM,
then reads the cache block and its NVMe block again through its existing
queues and verifies every byte.

The first publisher exits with code 61 after posting its ELF. The rollback CLI
reads the pending receipt after the successor has overwritten
the cache. It restores generation zero. The host also rolls back a
retained generation two to generation one. In both cases the resumed
predecessor must pass its RAM and device checks before retry. The run
requires 22 successful checks for 20 advances and two retries. It also
requires exactly 23 NVMe controller starts, one for each entered image. A
restored predecessor that started its controller again would add one.
The first snapshot waits 1.5 seconds, because KVM drops a restored clock
value below one second and the guest then sees time run backwards. Host time
includes checkpoints, recovery and retries through the last report.
Guest time can rewind on restoration. Neither clock measures inference.
