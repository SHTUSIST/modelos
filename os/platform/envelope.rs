// SPDX-License-Identifier: MIT
//! Calibrated TSC, retained E820 ranges and the loader's zero page.

use core::sync::atomic::{AtomicU64, Ordering};

// The boot-facing names refer to the one shared log implementation.
pub use crate::log::{put, put_hex, ring, role_hex, role_puts, write_byte, write_str, COM1};

/// TSC ticks per second, calibrated once at boot. Zero until then.
static TSC_HZ: AtomicU64 = AtomicU64::new(0);

/// Record the calibration. Split out because the PIT sequence that measures
/// it lives with the rest of the processor state (`platform::processor`).
pub fn set_ticks_per_second(hz: u64) {
    TSC_HZ.store(hz, Ordering::Release);
}

/// The calibrated frequency, or zero before calibration.
pub fn ticks_per_second() -> u64 {
    TSC_HZ.load(Ordering::Acquire)
}

/// The TSC, for the elapsed figures a boot reports.
#[inline]
pub fn tsc() -> u64 {
    // Safety: `rdtsc` reads a counter and has no memory effect.
    unsafe { core::arch::x86_64::_rdtsc() }
}

/// The clock in nanoseconds since boot, for the figures a log line carries;
/// Linux vendor execution uses CLOCK_MONOTONIC; other uncalibrated hosts return zero.
pub fn now_ns() -> u64 {
    #[cfg(all(feature = "kernel", target_os = "none"))]
    {
        // Safety: the boot calibrated the TSC before any caller runs.
        unsafe { role_now_ns() }
    }
    #[cfg(all(feature = "linux-vendor", target_os = "linux"))]
    {
        extern "C" { fn clock_gettime(clock: i32, time: *mut i64) -> i32; }
        let mut time = [0i64; 2];
        if unsafe { clock_gettime(1, time.as_mut_ptr()) } != 0 { return 0; }
        time[0] as u64 * 1_000_000_000 + time[1] as u64
    }
    #[cfg(not(any(all(feature = "kernel", target_os = "none"), all(feature = "linux-vendor", target_os = "linux"))))]
    { 0 }
}

/// Nanoseconds from the calibrated TSC, or zero before calibration.
/// # Safety
/// Called on the owner core.
pub unsafe fn role_now_ns() -> u64 {
    let hz = ticks_per_second();
    if hz == 0 {
        return 0;
    }
    let ticks = tsc();
    ticks / hz * 1_000_000_000 + (ticks % hz) * 1_000_000_000 / hz
}

use super::entry::{read_e820, zero_page};
use crate::resources::Range;

/// The zero page, kept for the reads that need more than the E820 ranges -
/// the ACPI pointer, which `processor` walks to find the MADT.
static PAGE: AtomicU64 = AtomicU64::new(0);
// The loader's original page may itself be in usable E820 RAM.
static mut SAVED_PAGE: [u8; 4096] = [0; 4096];

/// The zero page's address, or null before the loader's copy is taken.
pub fn boot_params() -> *const u8 {
    PAGE.load(Ordering::Acquire) as *const u8
}

static mut BOOT_ENTRIES: usize = 0;
static mut BOOT_RANGES: [Range; zero_page::E820_MAX] = [Range {
    address: 0,
    bytes: 0,
}; zero_page::E820_MAX];

/// Copy the zero page's usable ranges into the boot's own storage.
///
/// # Safety
/// One booting core, before any other reader; `physical` must point at a
/// readable `boot_params` mapped through the direct map.
pub(super) unsafe fn role_boot_params_store(page: *const u8) {
    let saved = core::ptr::addr_of_mut!(SAVED_PAGE).cast::<u8>();
    core::ptr::copy_nonoverlapping(page, saved, 4096);
    let page = saved.cast_const();
    BOOT_ENTRIES = read_e820(page, &mut *core::ptr::addr_of_mut!(BOOT_RANGES));
    PAGE.store(page as u64, Ordering::Release);
}

/// Usable E820 ranges retained once before the APs start.
pub(super) unsafe fn ram_ranges() -> &'static [Range] {
    let ranges = &*core::ptr::addr_of!(BOOT_RANGES);
    &ranges[..BOOT_ENTRIES]
}

/// The physical address of a kernel virtual one: the load address is
/// `0xffff_ffff_8000_0000` plus whatever EFI chose, and the direct map
/// covers the rest.
///
/// # Safety
/// `at` must be a kernel virtual address.
pub(crate) unsafe fn physical(at: *const u8) -> u64 {
    extern "C" {
        static role_phys_delta: u64;
    }
    let address = at as u64;
    if address >= 0xffff_ffff_8000_0000 {
        address - 0xffff_ffff_8000_0000 + role_phys_delta
    } else {
        address - zero_page::DIRECT
    }
}

/// The NIC's own halt: one line, then stop. The NIC crate calls this on a
/// fault it cannot recover from; it is the envelope's, so the NIC has no
/// serial code of its own.
pub unsafe fn mos_net_panic() -> ! {
    write_str(c"ROLE_NET_ERROR\n".as_ptr().cast());
    crate::platform::processor::halt()
}
