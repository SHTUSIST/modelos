# Net

## What it is

The network stack the serving stage runs on, and nothing more.
`stack.rs` owns smoltcp and the sockets; `nic` owns the device under them.
Receive tokens borrow completed DMA frames and return their descriptors after
consumption or discard, without an intermediate frame buffer.
`bring_up` (kernel build) maps both over the one object pool and translates
their result codes onto the `Result` the serving stage already handles. A
build without `nic` has no device: a test defines the `mos_nic_*` calls.

## Public interface

`server::serve` calls `stack::{accept, read, write, eof}` directly.
The serialized owner passes its round time to `stack::poll` to advance TCP
and send queued bytes; `close` / `abort` release a slot.

The [tuning endpoint](../server/README.md#joint-runtime-tuning) limits
ingress and egress work independently on the next poll. Both default to 32.
New connections use the selected Reno or CUBIC controller, Nagle setting
and ACK delay. An idle listener refreshes before processing a SYN.
An established connection keeps the settings it negotiated.

## Depends on

`os/pci` (BARs and config space), `os/nic` (the device) and `os/memory` (the
pool the rings and buffers come from). Knows no model, Step, Request or
policy.

## Test

`./modelos test unit`; `net/stack_tests.rs` runs the stack over a client NIC
the test supplies, with no device.

The single smoltcp interface grows its socket table from the serving owner's
Image demand. Its owned TCP buffers use the existing role allocator backed by
original ObjectMemory/pinned RAM regions. Growth moves Socket owners into the
larger table and updates handles without resetting the interface, connections,
sequence state, unread input or queued output. New listeners use the same port.
The real upstream-client CPU fixture checks pending input/output through growth.
The former fixed-layout NIC RAM arena and size helper are removed.
