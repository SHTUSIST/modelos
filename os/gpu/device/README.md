# Physical GPU resources

## What it is

`Restore::new` consumes sealed original System payload initialization and owns
the actual bootstrap activation. Entry advances its existing Executor/Step
once per owner pass, beside the control plane. Successful whole completion
exposes the same `Booted`/GSP owner; code, weights, KV and Native binding still
require model activation.

Resources come from `Claim::for_program`: actual PCI identity/header, decode
and master off during BAR sizing, high halves skipped, only required windows
mapped through shared MMIO (BAR1 write-combining, registers uncached) and the
all-core fence. Space keeps the same BAR1 cache mode for later code writes,
avoiding a conflicting remap when bootstrap already accessed the aperture.
Exact-width config writes
preserve W1C status. Actual FADT-described RTC, original arena pins and one
charged exact metadata/TX/RX/copy frame survive partial/unknown failure. No
Drop releases a claim, resets, frees or grants completion. Immutable Program
and tokenizer payloads never become writable bootstrap RAM ports.

`Space` takes one persistent MMU sequence from the retained `Booted` owner
only after its initial schedule replies complete. It shares retained RefCell
register ports with GSP instead of inventing a mutable BAR slice. Original arenas resolve RAM table words;
immutable payloads never do. MMU port/coherence uncertainty retains ownership
and refuses ticket completion until actual reset.

Before model work, `Space` enables TEX/GCC fault replay on every inherited
compute channel's matching private-root PDB and subcontext PDBs. It flushes
and reads back the fields before publishing their fault Bindings; COPY
channels and foreign roots retain their settings. Both priority channels
therefore use the same first-touch KV mapping/replay path.

Notification rings share one retained coherent RAM allocation, mapped into free
CPU-invisible intervals of the installed BAR2 VAS. The same MMU completes its
fence and PTE readback before fault/counter base registers receive BAR2 virtual
addresses. RAM and table leases remain owned through GPU reset.

`Mover` encodes exactly the operand count retained in its Move. Dynamic
producers set the count before their dependency flag and retain the list until
COPY completion, including an empty list's Step completion. `Mover::release`
returns its channel to the original lease with one pool drainage check; a pending
empty ticket or channel keeps the Mover and lease with their owner.
Pool contention returns Busy before reading COPY operands or encoding commands;
the same pending Move builds its commands once a channel becomes available.
Activation can borrow an idle COPY context over its retained compute context;
Body owns both the loan and compute context until the complete Step fences.
Resource initialization and restore keep the loan through command rebinding,
so activation transfers can run beside another Instance's compute submissions.

## Public interface

`Restore::new`, `channels::Channels::new`, `space::Space::new` and
`Claim::for_program`.

## Depends on

Depends on `gpu/bootstrap`, original System Scope and CPU aliases, canonical
PCI/MMIO/ObjectMemory, RTC and Engine Step. Run touched boot_memory CPU checks
and kernel-feature check in the canonical target. Physical bootstrap/PCI/DMA
and first served model still require actual guest evidence. Actual PCI absence
is distinguished from bad identity/mapping/clock, while retaining the control
plane; neither case publishes NativeAcceptance or model Ready.

## Test

Actual `gpu-bootstrap-r1` on source5de4b628 reached the full original
bootstrap Step and private MMU Space in a GPU guest, with a real HTTP200.
It did not activate/serve a model. The launcher reported BAR P2P unsupported;
no peer-DMA qualification follows. Native channel handoff is now wired through
`Channels::new` and its charged one-time registry; physical handoff
passed in the actual `native-channels-r1` GPU guest. Fresh model mappings and
tensor copies are a separate changed-source first-use boundary. Its README describes the exact
ownership seam and touched CPU checks.

`space::Mapped::unmap` clears a drained mapping's PTEs and posts one MMU
invalidate; `Unmapping::poll` returns its VA once that fence completes. This
GPU mechanism owns neither an engine graph nor an Image allocation table.

COPY batch storage is admitted with `dma::batch_words` before encoding. The
encoder returns the actual word count directly; Channel still enforces the
hardware GPFIFO entry limit before publication.

## Transfer to another image in the same guest

The owner first stops admission, drains every channel view and peer transfer,
and collects outstanding GSP replies. With all other users frozen, poll
`Restore::export_warm` on each pass. A busy return keeps the owner frozen.
Other failures require a cold boot with the original resources still pinned.

Before installing runtime mappings, the driver remembers the empty directory
slots in the inherited compute, BAR1 and BAR2 address spaces. At export it
disables the fault and notification writers, observes their drain, restores
the original empty slots and waits for each root's MMU invalidation. This
disconnects whole runtime subtrees before any of their pages can be reused.
The bootstrap arenas and the GPU firmware remain live. This relies on the
owner retaining exclusive use of the free intervals throughout the session.

`WarmGpu` records the PCI function, BAR configuration and extents, bootstrap
segment identity, GSP queue positions and next sequence, handles, modes,
geometry and drained channel producer positions. Only the trusted previous
image can establish that every shared FIFO view collected its GPU releases.
Those words can be reused after collection. The new image checks the current
USERD puts before posting controls and again when building the new registry.

`Restore::resume` checks the sealed System catalogue and live PCI function
without writing PCI configuration. It maps the retained windows, binds the
GSP ring and skips the tape. Polling waits for the new schedule and a cache
flush before the driver can serve a model. A failed warm claim cannot be
treated as a CPU-only boot. Host tests cover the record, cursor mismatches,
schedule replies and removal of runtime links. Only a physical device run
can establish firmware continuity and correct post-transfer inference.
