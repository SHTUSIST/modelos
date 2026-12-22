// SPDX-License-Identifier: MIT
//! Private QEMU ivshmem-plain window. Serving sockets never accept kernels.
use super::{envelope, mmio, replace::Image};
use crate::{pci, Error, Result};
use core::ptr::{read_volatile, write_volatile};
const SIZE: usize = 128 << 20;
const HEADER: usize = 4096;
const MAGIC: u64 = u64::from_le_bytes(*b"MOSWARM1");
const READY: u64 = 1;
const SUBMITTED: u64 = 2;
const DRAINING: u64 = 3;
const TRANSFERRING: u64 = 4;
const FAILED: u64 = 5;
const REJECTED: u64 = 6;

/// The trusted x86 host releases the payload on SUBMITTED and cannot
/// overwrite it until the owner publishes READY or REJECTED.
pub struct Update {
    base: *mut u64,
    pub(crate) reuse: bool,
}
impl Update {
    /// Map only a provisioned mailbox.
    /// # Safety
    /// BSP after RAM admission. The trusted VMM owns the only other mapping.
    pub unsafe fn discover() -> Option<Self> {
        let bdf = pci::find(|_, id| id == 0x1110_1af4)?;
        let command = pci::config_read(bdf, 4) as u16;
        pci::command(bdf, 0, 7);
        let resource = pci::bar(bdf, 2);
        pci::command(bdf, command & 7, 0);
        let (address, length) = resource?;
        if length != SIZE as u64 || address == 0 || address % length != 0 { return None; }
        let base = mmio::map_resource(address, length, mmio::Cache::Uncached).ok()?.pointer().cast::<u64>();
        pci::command(bdf, 2, 0);
        if read_volatile(base) != MAGIC { return None; }
        // Words 8..13 use the same calibrated guest clock on both sides.
        // The successor starts its restore interval when it finds this window.
        write_volatile(base.add(12), envelope::role_now_ns());
        Some(Self { base, reuse: false })
    }

    /// Advertise the successor after all boot Instances are ready or parked.
    /// # Safety
    /// Serialized owner only, once per image.
    pub unsafe fn ready(&mut self, generation: u64, hits: u64, misses: u64) {
        write_volatile(self.base.add(2), generation);
        write_volatile(self.base.add(5), hits);
        write_volatile(self.base.add(6), misses);
        write_volatile(self.base.add(7), envelope::ticks_per_second());
        let (reused, read) = crate::image::activation::retention::bytes();
        write_volatile(self.base.add(14), reused);
        write_volatile(self.base.add(15), read);
        write_volatile(self.base.add(13), envelope::role_now_ns());
        self.publish(READY);
    }
    unsafe fn publish(&mut self, state: u64) {
        core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
        write_volatile(self.base.add(1), state);
    }

    /// Stage the entire candidate before closing admission.
    /// # Safety
    /// The sole trusted writer leaves the payload immutable until release.
    pub unsafe fn poll(&mut self) -> Option<Image> {
        if read_volatile(self.base.add(1)) != SUBMITTED { return None; }
        core::sync::atomic::fence(core::sync::atomic::Ordering::Acquire);
        write_volatile(self.base.add(8), envelope::role_now_ns());
        let bytes = read_volatile(self.base.add(3)) as usize;
        let reuse = read_volatile(self.base.add(4));
        if (1..=SIZE - HEADER).contains(&bytes) && reuse <= 1 {
            let data = core::slice::from_raw_parts(self.base.cast::<u8>().add(HEADER), bytes);
            if let Ok(image) = Image::stage(data) {
                self.reuse = reuse == 1;
                write_volatile(self.base.add(9), envelope::role_now_ns());
                self.publish(DRAINING);
                return Some(image);
            }
        }
        self.publish(REJECTED);
        None
    }
    /// Mark irreversible transfer. A timeout now requires a cold boot.
    /// # Safety
    /// Sole owner, after the drain.
    pub unsafe fn transferring(&mut self) {
        write_volatile(self.base.add(10), envelope::role_now_ns());
        self.publish(TRANSFERRING);
    }
    /// Last timestamp before entering the staged ELF.
    /// # Safety
    /// Sole owner after all device and secondary CPU shutdowns.
    pub unsafe fn sealed(&mut self) {
        write_volatile(self.base.add(11), envelope::role_now_ns());
    }
    pub(crate) unsafe fn failed(&mut self) { self.publish(FAILED); }
    pub(crate) unsafe fn rejected(&mut self) { self.publish(REJECTED); }
}

// Only the BSP touches this table. Retain the UC mappings actually enabled by
// these drivers. Never size live BARs during quiescence or disable GPU DMA.
static mut VIRTIO: alloc::vec::Vec<(u32, *mut u8)> = alloc::vec::Vec::new();
static mut NVME: Option<(u32, *mut u8)> = None;

pub(crate) unsafe fn virtio(bdf: u32, common: *mut u8) {
    let devices = &mut *core::ptr::addr_of_mut!(VIRTIO);
    if let Some(device) = devices.iter_mut().find(|row| row.0 == bdf) {
        device.1 = common;
    } else {
        devices.push((bdf, common));
    }
}

pub(crate) unsafe fn nvme(bdf: u32, bar: *mut u8) {
    NVME = Some((bdf, bar));
}

unsafe fn stop_master(bdf: u32) -> Result<()> {
    pci::command(bdf, 0, 4);
    if pci::config_read(bdf, 4) & 4 != 0 { return Err(Error::Engine); }
    Ok(())
}

/// Only after the final TCP and disk turn. A timeout is never a fence.
/// # Safety
/// Sole boot core after all submissions have stopped. Keep every DMA buffer
/// pinned, even on error, until the device is quiescent or the VM resets.
pub unsafe fn stop_virtio() -> Result<()> {
    use pci::virtio::{common::DEVICE_STATUS, registers};
    let deadline = envelope::role_now_ns().saturating_add(5_000_000_000);
    for &(bdf, common) in &*core::ptr::addr_of!(VIRTIO) {
        registers::write8(common, DEVICE_STATUS, 0);
        while registers::read8(common, DEVICE_STATUS) != 0 {
            if envelope::role_now_ns() >= deadline { return Err(Error::Engine); }
            core::hint::spin_loop();
        }
        stop_master(bdf)?;
    }
    Ok(())
}

/// Quiesce the serving topology, which also requires a System NVMe device.
/// # Safety
/// Same ownership and DMA lifetime requirements as `stop_virtio`.
pub unsafe fn stop_io() -> Result<()> {
    stop_virtio()?;
    let deadline = envelope::role_now_ns().saturating_add(5_000_000_000);
    let (bdf, bar) = NVME.ok_or(Error::State)?;
    let cc = bar.add(0x14).cast::<u32>();
    let status = bar.add(0x1c).cast::<u32>();
    write_volatile(cc, read_volatile(cc) & !1);
    while read_volatile(status) & 1 != 0 {
        if envelope::role_now_ns() >= deadline { return Err(Error::Engine); }
        core::hint::spin_loop();
    }
    stop_master(bdf)
}
