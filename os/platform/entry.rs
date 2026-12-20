// SPDX-License-Identifier: MIT
//! Boot assembly handoff, RAM admission and the serving owner loop.

/// The zero page, at the offsets Linux fixes for it. Only the E820 map and the
/// ACPI pointer are read here.
pub mod zero_page {
    /// Entries in the E820 map, `u8`.
    pub const E820_ENTRIES: usize = 0x1e8;
    /// The E820 table: `[u64 addr, u64 size, u32 type; 20]`.
    pub const E820_TABLE: usize = 0x2d0;
    /// One E820 entry is 20 bytes: two `u64` then the `u32` type.
    pub const E820_STRIDE: usize = 20;
    /// The most entries the map can hold.
    pub const E820_MAX: usize = 128;
    /// Address of the ACPI RSDP, when the loader supplied one.
    pub const RSDP: usize = 0x70;
    /// The direct map: physical addresses above this are already virtual.
    pub const DIRECT: u64 = 0xffff_8880_0000_0000;
}

use crate::resources::Range;

/// Read the E820 map from a zero page at `zero_page`, which must already be
/// mapped at its virtual address. Only type-1 entries are returned; the
/// caller decides what to reserve out of them.
///
/// # Safety
/// `zero_page` must point at a readable `boot_params` of at least 0xd00 bytes
/// and `out` must have room for `E820_MAX` ranges.
pub(super) unsafe fn read_e820(zero_page: *const u8, out: &mut [Range; zero_page::E820_MAX]) -> usize {
    let entries = core::ptr::read_volatile(zero_page.add(zero_page::E820_ENTRIES)) as usize;
    let entries = entries.min(zero_page::E820_MAX);
    let mut kept = 0usize;
    for index in 0..entries {
        let entry = zero_page.add(zero_page::E820_TABLE + index * zero_page::E820_STRIDE);
        let start = core::ptr::read_unaligned(entry as *const u64);
        let bytes = core::ptr::read_unaligned(entry.add(8) as *const u64);
        let kind = core::ptr::read_unaligned(entry.add(16) as *const u32);
        if kind == 1 && bytes != 0 {
            out[kept] = Range { address: start, bytes };
            kept += 1;
        }
    }
    kept
}

/// The first frame `role_fault_stubs` pushes: `vector/error`, then `rip`,
/// then `cr2` is read from the register rather than the frame.
const FRAME_VECTOR: usize = 0;
const FRAME_RIP: usize = 2;

use crate::log::puts;
use crate::platform::{envelope, processor};

/// Admit usable RAM, pinning any live handoff and its arenas before the
/// first heap allocation or CPU start. A rejected warm boot must halt.
///
/// # Safety
/// Once on the BSP with a fresh table. The direct map covers the loader's
/// zero page and all usable RAM. The entire running image (including its
/// stack and tables) lies in the excluded physical interval.
pub unsafe fn admit_memory(physical_boot_params: u64, kernel_begin: u64, kernel_end: u64) -> crate::Result<()> {
    if kernel_begin >= kernel_end { return Err(crate::Error::Invalid); }
    let page = zero_page::DIRECT.checked_add(physical_boot_params).ok_or(crate::Error::Invalid)?;
    envelope::role_boot_params_store(page as *const u8);
    for range in envelope::ram_ranges() {
        // The trampoline, real-mode structures and firmware occupy low RAM.
        let begin = range.address.max(0x10_0000);
        let end = range.end()?;
        for (start, stop) in [(begin, end.min(kernel_begin)), (begin.max(kernel_end), end)] {
            if start < stop {
                let piece = Range { address: start, bytes: stop - start };
                super::objects::with_memory(|m| m.add_range(crate::memory::Tier::Ram, piece))?;
            }
        }
    }
    super::handoff::admit(physical_boot_params)
}

/// The owner loop's entry. `physical_boot_params` arrives in `%rdi` from
/// `head.S`; the direct map makes it readable at `DIRECT + physical`.
///
/// # Safety
/// Called once, on the booting core, before any other Rust code runs.
pub unsafe fn start_kernel(
    physical_boot_params: u64,
    models: &'static dyn crate::model::activation::Factory,
) -> ! {
    core::arch::asm!("cli", options(nomem, nostack, preserves_flags));
    // Core 0 first: it installs the GDT, IDT and its own stack, so every
    // later call is safe to make.
    processor::role_core_init(0);
    extern "C" {
        static _text: u8;
        static _end: u8;
    }
    admit_memory(physical_boot_params, envelope::physical(&_text), envelope::physical(&_end))
        .expect("invalid boot memory or warm handoff");
    crate::log::note(b"ROLE_BOOT rust entry; boot envelope; no rest_init", &[]);

    let ram: u64 = envelope::ram_ranges().iter().map(|range| range.bytes).sum();
    crate::log::note(b"ROLE_RAM bytes=", &[(b"", ram as u64)]);

    processor::role_start_aps();
    crate::log::note(b"ROLE_READY cores started", &[]);
    // The catalogue/Scope must not move after `parts` borrows it, so the
    // System lives in this frame and `Owner` only ever names it. The
    // driver never writes it again after the handoff.
    let mut system = core::pin::pin!(core::mem::MaybeUninit::<
        crate::platform::system::System,
    >::uninit());
    // Reuse the existing heap's original initial-region policy before
    // Rust IO tables make the first allocation. Its RAM fallback remains
    // the original ObjectMemory resource admission.
    crate::server::text_binding::reserve_heap(0).expect("role allocator RAM");
    // The original ObjectMemory-backed allocator owns serving storage;
    // the same stage grows it as registered Image envelopes become known.
    let mut replacement = crate::engine::boot::Replacement::discover();
    let mut activation = Owner::new(system.as_mut().get_unchecked_mut().as_mut_ptr(), models);
    // Move the owner into its one stable heap allocation before its first
    // poll can create internal borrows. This is a serving-loop callback;
    // only a real fenced Step implements the activation completion proof.
    let mut stage = crate::server::stage::Live::new(Some(alloc::boxed::Box::new(
        move |_now, runlists, schedule, plan, budgets_only, handoff| {
            if handoff.blocks() {
                activation.poll_handoff(handoff);
                return false;
            }
            if !budgets_only {
                if let Some(update) = replacement.as_mut() {
                    update.poll(&mut activation, _now, handoff);
                }
            }
            activation.images.schedule_table = *schedule;
            // Consume the preceding policy publication before polling
            // can change the acknowledged hardware state.
            if let Some(plan) = plan {
                activation.post_schedule(&plan);
            }
            let moved = activation.poll(budgets_only);
            if let Some(actual) = activation.runlists() {
                *runlists = actual;
            }
            moved
        },
    )));
    loop {
        // Admission, activation, model Steps and output drainage all
        // advance through this one owner pass.
        let served =
            unsafe { crate::server::stage::pass_once(&mut stage, envelope::role_now_ns()) };
        if served {
            continue;
        }
        core::hint::spin_loop();
    }
}

use crate::engine::boot::Owner;

/// The fault path. A hold on a static keeps two cores from interleaving
/// the print when both fault at once; the halt is the same either way.
///
/// # Safety
/// Called from `head.S` with `%rsp` pointing at the pushed frame.
#[no_mangle]
pub unsafe extern "C" fn role_fault(frame: *const u64) -> ! {
    static HOLD: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);
    while HOLD
        .compare_exchange(
            false,
            true,
            core::sync::atomic::Ordering::Acquire,
            core::sync::atomic::Ordering::Relaxed,
        )
        .is_err()
    {
        core::hint::spin_loop();
    }
    let vector = core::ptr::read_volatile(frame.add(FRAME_VECTOR));
    let rip = core::ptr::read_volatile(frame.add(FRAME_RIP));
    let cr2: u64;
    core::arch::asm!("mov {}, cr2", out(reg) cr2, options(nomem, nostack, preserves_flags));
    puts(c"ROLE_EXCEPTION vector/error/rip/cr2=");
    envelope::role_hex(vector);
    envelope::role_hex(rip);
    envelope::role_hex(cr2);
    puts(c" halted\n");
    HOLD.store(false, core::sync::atomic::Ordering::Release);
    processor::halt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_zero_page_offsets_are_the_ones_linux_fixes() {
        // 0x2d0 is where boot_params puts e820_table and 0x1e8 its count;
        // both are part of the boot protocol, so a change here is a bug.
        assert_eq!(zero_page::E820_ENTRIES, 0x1e8);
        assert_eq!(zero_page::E820_TABLE, 0x2d0);
        assert_eq!(zero_page::E820_STRIDE, 20);
    }
}
