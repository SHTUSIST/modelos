// SPDX-License-Identifier: MIT
//! The GPU's own notifications, serviced every owner pass: the replayable
//! fault ring (C369, `gpu::fault_buffer`) and access counter 0's notify
//! buffer (C365, `gpu::access`), both over the domain MMU's BAR0 port.
//!
//! A fault is drained, decoded, counted and handed to the owner, which
//! places it in the KV tail its Instance declared
//! (`page_tables::demand::Tail`); outside a declared tail the fault stays
//! the Step's own failure, which its fence deadline reports. An access
//! notification is drained and counted, so the hot spans the counters name
//! reach the policy's tables.
use crate::{
    gpu::{
        access,
        fault::Fault,
        fault_buffer::{FaultBuffer, Progress, Stage},
        page_tables::{bar::{self, PendingWindow}, Hardware, PageTables},
    },
    memory::{CoherentRam, Error, MemoryRegion, Range, Result, Tier},
    platform::{mmio::Registers, objects},
};
use core::sync::atomic::{fence, Ordering};

/// The replayable fault ring's entries: 32 KiB.
const FAULT_ENTRIES: usize = 1024;
/// The most entries one pass drains from each ring, so a pass stays bounded.
pub const PER_PASS: usize = 64;
/// What the rings reported since the domain came up.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub faults: u64,
    pub notifications: u64,
    pub accesses: u64,
    /// Program-time CONFIG readback. Unknown remains absent and cannot supply
    /// an attribution granule or a notification epoch.
    pub counter_configuration: Option<access::Configuration>,
}

/// Both rings and the RAM they live in, kept for the domain's life: a ring
/// the device may still write is never freed.
pub struct Events {
    rings: MemoryRegion<CoherentRam>,
    tables: PageTables<{ objects::RANGES }>,
    mapping: Option<PendingWindow<u64>>,
    pub(super) saved: crate::gpu::page_tables::Vacancies,
    faults: Option<FaultBuffer<'static>>,
    counters: Option<access::Buffer<'static>>,
    counts: Counts,
    /// Whether the fault ring's coming up was reported.
    reported: bool,
}
impl Events {
    /// Retain both coherent rings in free CPU-invisible BAR2 intervals.
    /// Producers remain disabled until the same MMU fences and reads back PTEs.
    /// # Safety
    /// The serialized GPU owner holds the installed BAR2 VAS through reset.
    pub unsafe fn start(port: &mut (impl Hardware<Fence = u64> + Registers)) -> Result<Self> {
        // GSP owns the second top-level directory of the 57-bit BAR2 VAS.
        let tables = PageTables::new(
            bar::root(port, 0xb80f70)?,
            Range { address: 1 << 56, bytes: 1 << 56 },
        );
        let rings = MemoryRegion::allocate(crate::memory::Kind::Program, 2 << 20, 2 << 20)?;
        core::ptr::write_bytes(rings.pointer(), 0, rings.physical().bytes as usize);
        fence(Ordering::SeqCst);
        let saved = tables.save_vacancies(port, &[])?;
        let mapping = tables.prepare_bar(port, Tier::Ram, rings.physical())?;
        Ok(Self {
            rings, tables, saved, mapping: Some(mapping), faults: None, counters: None,
            counts: Counts::default(), reported: false,
        })
    }
    /// Serving works without a ring the device refused, a transfer to another image does not.
    pub(super) fn can_stop(&self) -> bool {
        self.faults.as_ref().is_some_and(|ring| ring.stage == Stage::Live) && self.counters.is_some()
    }
    /// Quiesce both writers. A partially programmed ring has no drain
    /// proof, so a failed setup must keep every mapping through cold reset.
    pub(super) fn stop(&mut self, port: &mut impl Registers) -> Result<bool> {
        if self.mapping.is_some() { return Err(Error::Uncertain); }
        let faults = self.faults.as_mut().ok_or(Error::Uncertain)?;
        let counters = self.counters.as_mut().ok_or(Error::Uncertain)?;
        Ok(faults.stop(port)? == Progress::Stopped && counters.stop(port)?)
    }
    pub(super) fn root(&self) -> crate::memory::Location { self.tables.root() }
    /// Notification producer only; fault service keeps its original lifecycle.
    pub fn pause(&mut self, port: &mut impl Registers) -> Result<bool> {
        match self.counters.as_mut() {
            Some(buffer) => buffer.stop(port),
            None => Ok(false),
        }
    }
    /// # Safety
    /// The real privileged clear Step fenced after notification DMA stopped.
    pub unsafe fn restart(&mut self, port: &mut impl Registers) -> Result<()> {
        let buffer = self.counters.as_mut().ok_or(Error::Invalid)?;
        buffer.restart(port)?;
        self.counts.counter_configuration = buffer.configuration();
        Ok(())
    }
    /// One bounded action a pass: bring the fault ring up, then drain up to
    /// `PER_PASS` entries from each ring. Each fault is counted and handed
    /// to `faulted`, where a declared demand range can place it.
    pub fn service(
        &mut self,
        port: &mut (impl Hardware<Fence = u64> + Registers),
        mut observed: impl FnMut(access::Event, Option<access::Configuration>),
        mut faulted: impl FnMut(Fault),
    ) -> Result<Counts> {
        if let Some(mapping) = self.mapping.take() {
            let window = match unsafe { objects::with_memory(|memory| mapping.finish(memory, &mut self.tables, port)) } {
                Ok(window) => window,
                Err((error, mapping)) => {
                    self.mapping = Some(mapping);
                    return if error == Error::Busy { Ok(self.counts) } else { Err(error) };
                }
            };
            let address = window.bus(0, self.rings.physical().address, 2 << 20)?;
            let words = unsafe { core::slice::from_raw_parts_mut(self.rings.pointer().cast::<[u32; 8]>(), FAULT_ENTRIES + access::GB100_ENTRIES) };
            let (faults, counters) = words.split_at_mut(FAULT_ENTRIES);
            self.faults = Some(unsafe { FaultBuffer::bind(faults, address) });
            match unsafe { access::program(counters, address + (FAULT_ENTRIES * 32) as u64, port) } {
                Ok(buffer) => {
                    self.counts.counter_configuration = buffer.configuration();
                    self.counters = Some(buffer);
                    crate::log::note(b"ROLE_GPU_EVENTS access_counters_programmed", &[]);
                }
                Err(_) => crate::log::note(b"ROLE_GPU_EVENTS access_counters_refused", &[]),
            }
        }
        if let Some(faults) = self.faults.as_mut() {
            match faults.progress(port) {
                Ok(Progress::Live) => {
                    if !self.reported {
                        self.reported = true;
                        crate::log::note(b"ROLE_GPU_EVENTS fault_ring_live", &[]);
                    }
                    for _ in 0..PER_PASS {
                        match faults.poll(port) {
                            Ok(Some(fault)) => {
                                self.counts.faults += 1;
                                faulted(fault);
                            }
                            Ok(None) => break,
                            Err(_) => {
                                crate::log::note(b"ROLE_GPU_EVENTS fault_ring_held", &[]);
                                break;
                            }
                        }
                    }
                }
                Ok(_) => {}
                Err(_) => {
                    if !self.reported {
                        self.reported = true;
                        crate::log::note(b"ROLE_GPU_EVENTS fault_ring_refused", &[]);
                    }
                }
            }
        }
        if let Some(counters) = self.counters.as_mut() {
            for _ in 0..PER_PASS {
                match counters.poll(port) {
                    Ok(Some(event)) => {
                        self.counts.notifications += 1;
                        self.counts.accesses += u64::from(event.count);
                        observed(event, counters.configuration());
                    }
                    Ok(None) => break,
                    Err(_) => break,
                }
            }
        }
        Ok(self.counts)
    }
}

#[cfg(test)]
#[test]
fn an_image_transfer_needs_both_event_rings() {
    let _pool = objects::HostPool::new(4 << 20);
    let rings = unsafe { MemoryRegion::allocate(crate::memory::Kind::Program, 4096, 4096) }.unwrap();
    let words = || alloc::vec![[0u32; 8]; 2].leak();
    let root = crate::memory::Location { tier: Tier::Ram, address: 0 };
    let mut events = Events {
        rings, tables: PageTables::new(root, Range { address: 0, bytes: 1 << 21 }), mapping: None,
        saved: Default::default(), faults: Some(unsafe { FaultBuffer::bind(words(), 0) }), counters: None,
        counts: Counts::default(), reported: false,
    };
    assert!(!events.can_stop(), "a refused counter ring serves but cannot prove it stopped");
    let registers = access::Offsets { get: 0, put: 0, index_mask: 1, error_mask: 0 };
    events.counters = Some(unsafe { access::Buffer::inherit(words(), 0, registers) });
    assert!(!events.can_stop(), "a fault ring the device refused has no drain proof");
    events.faults.as_mut().unwrap().stage = Stage::Live;
    assert!(events.can_stop());
}
