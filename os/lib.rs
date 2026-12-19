// SPDX-License-Identifier: MIT
//! OS mechanisms own Image, memory, execution and GPU state. Model semantics
//! implement the public model interfaces from their own crate.
#![no_std]
// The role already has one GlobalAlloc over original ObjectMemory-backed RAM.
extern crate alloc;
#[cfg(test)]
extern crate std;
// Share the actual ObjectMemory/PageTables fixture with integration tests.
#[cfg(test)]
extern crate self as modelos_core;
pub mod engine;
pub mod image;
/// The shared owner-core diagnostic output and deferred log interface.
pub mod log;
pub mod memory;
pub mod resources;
/// The names a module writes as `crate::…` rather than by its own path: the
/// Instance and Step contract, its failure class, and the placement policy.
pub use engine::objects::{
    Accounting, Admission, Envelope, Event, Handle,
    Image, Instance, InstanceState, InstanceWorkspace,
    InstanceWorkspaceLayout, Phase, Policy, RequestState, StepBudget,
};
pub use engine::{policy, step, training, worker};
pub use gpu::channel::Channel;
pub use disk::weights::WeightReader;
pub use image::{Directory, Program};
pub use resources::Device;
pub use resources::{execution::{Error, Result}, Work};
/// The Step contract a model's own device implements, and the two names a
/// model's activation signature carries: the parsed directory it binds
/// against, its kernel bindings, and the reader of its own weights.
pub use step::Step;
pub mod disk;
pub mod gpu;
/// Architecture interfaces consumed by the OS and implemented by models.
pub mod model;
/// The serving pass's sockets, over the NIC.
pub mod net;
/// The NIC maps device BARs and polls real rings, so it is the kernel
/// build's. A lib test defines the `mos_nic_*` device calls itself.
pub mod nic;
pub mod pci;
pub mod platform;
pub mod server;
mod tuning;
/// A panic in the runtime prints and halts on the booting core. The kernel
/// envelope supplies the serial writer as a Rust function; this handler
/// stops with interrupts off. Nothing unwinds, because there is no
/// unwinder in the archive and no thread to unwind to.
#[cfg(all(feature = "kernel", target_os = "none"))]
#[panic_handler]
fn panic(info: &core::panic::PanicInfo<'_>) -> ! {
    use crate::log::{puts, write_bytes};
    unsafe {
        puts(c"ROLE_PANIC ");
        if let Some(message) = info.message().as_str() {
            write_bytes(&message.as_bytes()[..message.len().min(191)]);
        }
        if let Some(at) = info.location() {
            puts(c" at ");
            write_bytes(&at.file().as_bytes()[..at.file().len().min(159)]);
            puts(c":");
            write_bytes(itoa::Buffer::new().format(at.line()).as_bytes());
        }
        puts(c"\n");
    }
    platform::processor::halt()
}

