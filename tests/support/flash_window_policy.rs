// SPDX-License-Identifier: MIT
//! Functional isolation of the captured Flash round through the existing
//! policy-object ABI. Every other placement/Join/draft field stays supplied
//! by the owner. This is not linked into the Role or a benchmark policy.
// Release policy objects abort; host unwinding builds use std's panic runtime.
#![cfg_attr(panic = "abort", no_std)]
use modelos_policy_abi::{Context, HOOK_PLACEMENT, INVALID, OK, UNSUPPORTED, VERSION};

#[cfg(panic = "abort")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {}
}

#[no_mangle]
pub static mos_policy_version: u32 = VERSION;

#[no_mangle]
pub static mos_policy_hooks: u32 = HOOK_PLACEMENT;

#[no_mangle]
pub extern "C" fn mos_policy(context: *mut Context) -> i32 {
    let Some(context) = (unsafe { context.as_mut() }) else {
        return INVALID;
    };
    if context.version != VERSION {
        return UNSUPPORTED;
    }
    context.placement_out.prefill = 0;
    OK
}
