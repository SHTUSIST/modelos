// SPDX-License-Identifier: MIT
//! Boot glue: the ordered stages of one role boot and the cores it owns.
#[cfg(test)]
#[path = "boot_tests.rs"]
mod boot_tests;
pub mod entry;
/// Retained boot state for whole-image replacement.
pub mod handoff;
/// Calibrated TSC, zero page and firmware RAM ranges.
pub mod envelope;

/// The owner closure over the canonical Memory table and its CPU RAM alias.
pub mod objects;

/// A host test build's definitions of the image's assembly and text symbols,
/// so `cargo test` links. Never compiled into the image.
#[cfg(not(target_os = "none"))]
pub mod host_stubs;
/// GDT, IDT, local APIC and the AP startup sequence.
pub mod processor;
/// Trusted warm ELF staging and the final owner-core transition.
pub mod replace;
/// The C library surface a `std` staticlib names, at plain `extern "C"` names.
/// Host tests link their real C library, so these are the kernel's alone.
#[cfg(all(feature = "kernel", target_os = "none"))]
pub mod support;
/// The serving owner's charged ELF TLS block and x86-64 thread pointer.
pub(crate) mod tls;
pub mod wait;

/// One actual CPU MMIO mapper shared by NIC, NVMe and GPU resource factories.
pub mod mmio;

/// One checked firmware-table walk used by processor topology and RTC.
pub mod acpi;
/// Actual firmware-described wall clock; no captured/uptime epoch.
pub mod clock;

/// Original firmware System Image resources and existing disk Step handoff.
pub mod system;
pub mod update;
