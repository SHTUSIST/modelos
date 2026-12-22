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

### Exercise crashes and rollback

```sh
python3 tests/warm/run.py --rollback --head "$ROLE/head.S" --linker "$ROLE/vmlinux.lds.S"
```

This run requires qemu-img. It undoes updates with a checkpoint if QEMU can
save the emulated NVMe controller, and with a restart otherwise. QEMU 11.2.0
takes checkpoints. QEMU 10.2.1 cannot save the controller, so the same command
restarts the guest. The last output line names the method. To select another
build, put its directory first in `PATH`.

The guest keeps the read-only NVMe disk of the default mode and adds a
writable virtio cache on a private qcow2 overlay. Two independently linked images alternate between one 4096-byte write
and two 2048-byte writes, with four and eight TCP slots respectively.
The host connects through a loopback-only QEMU user network. Every entered
image and every restored predecessor must serve its own generation byte on a
fresh TCP connection. No model is loaded. Each generation reads its own
4096-byte block through NVMe, writes it to the same cache block and flushes
it. Until the next image arrives it keeps one more NVMe read outstanding.
The disk is limited to 100 reads per second, so most snapshots catch that
read inside the device. The departing owner takes the completion, checks RAM,
then reads the cache block and its NVMe block again through its existing
queues and verifies every byte.

Before the twenty updates the host undoes three candidates and offers one
malformed ELF:

- The first loads an empty interrupt table and traps, which triple faults.
  Its publisher exits with code 61 right after posting it. QEMU must stay
  alive for the rollback command.
- The second works and overwrites the cache. Its publisher dies as well.
- The third halts with interrupts off. Its publisher times out and rolls back.
- The malformed ELF is refused. The old image must keep running without a
  restore or a restart.

The host also accepts generation two and then rolls it back. A checkpoint
returns to generation one, a restart to generation zero. After a restart the
receipt must equal the one of a new launch, and the guest must pass its device
checks again before it takes the remaining updates. The run counts the images
that left and the images that reported. Each departure must have passed the
data check. Each report must match exactly one NVMe controller start, so a
restored predecessor that started its controller again would fail the run.

The first snapshot waits 1.5 seconds, because KVM drops a restored clock
value below one second and the guest then sees time run backwards. Host time
includes crashes, recovery and retries through the last report. Guest time
starts at the last cold boot or can rewind on restoration. Neither clock
measures inference.
