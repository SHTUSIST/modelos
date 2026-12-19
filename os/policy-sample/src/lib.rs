// SPDX-License-Identifier: MIT
//! A policy built as the shared object `os/engine/policy/loaded.rs` loads
//! (docs/todo.md 4a): `#![no_std]`, built against `modelos-policy-abi`, one
//! `extern "C"` entry and the ABI version it was built for.
//!
//! It is the loader's fixture: `loaded`'s host test builds this crate and
//! loads the result, and nothing in the image links it. What it writes is
//! deliberately visible in a table: by default the PCIe share 3, the RAM walk in
//! LRU order, no tail skip; and, when the model has a Join bank, every key
//! that is not resident in VRAM goes to the CPU under the Scan strategy.

#![no_std]

extern crate compiler_builtins;

use modelos_policy_abi::{
    tuning::{Parameter, Registration},
    Context, Join, HOOK_DRAFT, HOOK_JOIN, HOOK_PLACEMENT, HOOK_PLAN, HOOK_ROUTE, HOOK_TIER, OK,
};

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {}
}

/// The ABI this object was built against.
#[no_mangle]
pub static mos_policy_version: u32 = modelos_policy_abi::VERSION;

/// The hooks this object serves: every one.
#[no_mangle]
pub static mos_policy_hooks: u32 = HOOK_PLACEMENT | HOOK_TIER | HOOK_DRAFT | HOOK_JOIN | HOOK_ROUTE | HOOK_PLAN;

/// The owner writes only these two slots. The rest of the policy stays private.
static mut SETTINGS: Registration = Registration::new(&[
    Parameter::integer("pcie", 3, 0, 256),
    Parameter::choice("eviction", 1, &["lru", "random"]),
]);

#[no_mangle]
pub extern "C" fn mos_policy_tuning_v1() -> *mut Registration {
    core::ptr::addr_of_mut!(SETTINGS)
}

#[no_mangle]
pub extern "C" fn mos_policy(context: *mut Context) -> i32 {
    if context.is_null() {
        return modelos_policy_abi::INVALID;
    }
    // Safety: the loader hands a live context for the call's duration.
    let context = unsafe { &mut *context };
    if context.version != modelos_policy_abi::VERSION {
        return modelos_policy_abi::UNSUPPORTED;
    }
    // Safety: the serialized owner does not tune a mapped object during a hook.
    unsafe {
        context.placement_out.pcie_num = SETTINGS.fields[0].value as i32;
        context.placement_out.lru = u32::from(SETTINGS.fields[1].value == 1);
    }
    context.placement_out.pcie_auto = -1;
    if context.hooks & HOOK_PLACEMENT != 0 && context.block_len != 0 {
        for row in unsafe { core::slice::from_raw_parts_mut(context.blocks, context.block_len as usize) } {
            row.target = 0; // This policy keeps movable KV in RAM.
        }
    }
    // Reverse the ready queue for the batch hook.
    if context.hooks & HOOK_PLAN != 0 {
        if let Some(batch) = unsafe { context.batch.as_mut() } {
            let ready = unsafe { core::slice::from_raw_parts_mut(batch.ready, context.queue.waiting as usize) };
            ready.reverse();
            batch.len = ready.len() as u32;
            if let Some(first) = ready.first() { batch.first = first.work.handle.slot; }
        }
        context.plan = modelos_policy_abi::Plan::default();
    }
    // The route hook: the cheapest measured tier, and the mechanism's own
    // choice when nothing is measured. A zero latency is unknown, not free.
    if context.hooks & HOOK_ROUTE != 0 && !context.tier.is_null() {
        let tier = unsafe { &mut *context.tier };
        let mut best = -1i32;
        let mut best_ns = 0u64;
        for at in 1..tier.latency_ns.len() {
            let ns = tier.latency_ns[at];
            if ns != 0 && (best < 0 || ns < best_ns) {
                best = at as i32;
                best_ns = ns;
            }
        }
        tier.choice = best;
    }
    // The Join hook, when the model has one: every key that is not resident
    // goes to the CPU, and the layer scans. A test reads the published
    // table back, so the hook crosses the boundary rather than being
    // declared only.
    let join = context.join;
    if context.hooks & HOOK_JOIN != 0 && !join.is_null() {
        let join = unsafe { &mut *join };
        if join.layers as usize <= modelos_policy_abi::JOIN_LAYERS
            && join.entries as usize <= modelos_policy_abi::JOIN_ENTRIES
        {
            for layer in 0..join.layers {
                join.strategy[layer as usize] = 2; // Scan
                for key in 0..join.entries {
                    let at = layer as usize * join.entries as usize + key as usize;
                    let resident = Join::fact(unsafe { &*context.resident }, layer, key);
                    join.targets[at] = if resident { 0 } else { 2 }; // Resident / Cpu
                }
            }
            join.publish = 1;
        }
    }
    // The two optional inputs, made visible in a table rather than acted on:
    // `prefill` says whether the model published a native KV observation, and
    // `tail_skip` carries how many state-view rows it published. A loader
    // test reads them back, so both cross the ABI boundary.
    context.placement_out.prefill = u32::from(context.kv_present != 0);
    context.placement_out.tail_skip = context.state_len.min(u32::from(u8::MAX));
    OK
}
