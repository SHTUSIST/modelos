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
pub mod unit;

// One binding per implementation. A host can read this list without loading
// the kernel. The action target is the name of the runtime adapter.
unit::units! {
    #[path = "disk/weights.rs"] pub mod weight_reader: [disk, engine, image, memory, model, platform, resources, tuning] => [patch(disk)];
    pub mod disk: [weight_reader, engine, gpu, image, log, memory, model, pci, platform, resources, tuning] => [patch(disk)];
    pub mod engine: [disk, gpu, image, log, memory, model, net, platform, resources, server, tuning] => [patch(admission), patch(wake), patch(instance), patch(policy), replace(policy), patch(scheduler), replace(scheduler)];
    pub mod gpu: [disk, engine, image, log, memory, model, pci, platform, resources, tuning] => [patch(gpu), patch(kv)];
    pub mod image: [disk, engine, gpu, log, memory, model, platform, resources, tuning] => [patch(reclaim), patch(memory)];
    pub mod log: [gpu, memory, platform] => [];
    pub mod memory: [disk, engine, gpu, image, log, model, platform, resources, tuning] => [patch(memory), patch(kv)];
    pub mod model: [disk, engine, gpu, image, log, memory, platform, resources] => [];
    #[path = "net/stack.rs"] pub mod tcp: [nic, resources, tuning] => [patch(net)];
    pub mod net: [tcp] => [];
    pub mod nic: [log, memory, pci, platform, resources] => [];
    pub mod pci: [memory, platform, resources] => [];
    pub mod platform: [disk, engine, gpu, image, log, memory, model, pci, resources, server] => [];
    pub mod resources: [gpu, image, memory] => [];
    pub mod server: [engine, log, memory, net, platform, resources, tuning] => [patch(admission)];
    mod tuning: [disk, engine, gpu, memory, platform, resources, server] => [patch(tuning)];
}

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
