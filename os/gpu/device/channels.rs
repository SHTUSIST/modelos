// SPDX-License-Identifier: MIT
//! One retained channel registry after the actual original bootstrap fence.
//! Hardware FIFO capacity sizes metadata in canonical pinned Objects. No
//! duplicate transport, BAR owner, fixed model table or implicit retirement.
use super::Restore;
use crate::memory::{CoherentRam, MemoryRegion};
use crate::{
    disk::BlockQueue,
    gpu::{
        self,
        bootstrap::execution::Cursor,
        channel::{Channel, Engine, Pending},
    },
};
use alloc::vec::Vec;
use core::{
    mem::{align_of, size_of},
    ptr,
};
struct Slot<'a> {
    backing: Option<MemoryRegion<CoherentRam>>,
    channel: Option<Channel<'a>>,
    rm_handle: u32,
    /// What every view of this channel shares, and the aliases and FIFO
    /// depth a further view is built on once the first is taken.
    share: crate::gpu::channel::Share,
    aliases: Option<crate::gpu::channel::Aliases>,
}
/// Original context set's transport owners, including every partial refusal.
/// Drop never releases DMA, MMIO, FIFO metadata or the bootstrap claim.
#[must_use = "Retain original channels and backing through last work or actual reset"]
pub struct Channels<'a> {
    compute: Option<crate::gpu::bootstrap::topology::Compute>,
    runlists: crate::gpu::runlist::Runlists,
    metadata: MemoryRegion<CoherentRam>,
    slots: *mut Slot<'a>,
    count: usize,
    /// The pending tables of the views lent beyond each channel's first.
    views: Vec<MemoryRegion<CoherentRam>>,
}
/// An owner-assigned queue ID and the actual inherited channel. The ID is a
/// registry slot, not the RM handle, model ordinal, role or doorbell token.
pub use crate::gpu::copy::Taken;
impl<'a> Channels<'a> {
    pub unsafe fn new<S: BlockQueue>(
        restore: &Restore<'a, S>,
    ) -> core::result::Result<Self, (gpu::Error, Option<Self>)> {
        let booted = restore.booted().unwrap();
        let count = booted.contexts().len();
        let bytes = count
            .checked_mul(size_of::<Slot>())
            .filter(|n| *n > 0 && *n <= isize::MAX as usize)
            .ok_or((gpu::Error::Bounds, None))?;
        let metadata = MemoryRegion::allocate(crate::memory::Kind::Program, bytes as u64, align_of::<Slot>() as u64)
            .map_err(|_| (gpu::Error::Bounds, None))?;
        let slots = metadata.pointer().cast::<Slot>();
        for at in 0..count {
            slots.add(at).write(Slot {
                backing: None,
                channel: None,
                rm_handle: 0,
                share: crate::gpu::channel::Share::default(),
                aliases: None,
            });
        }
        let mut owner = Self {
            metadata,
            compute: booted.compute().ok(),
            runlists: booted.runlists(),
            slots,
            count,
            views: Vec::new(),
        };
        match owner.prepare(restore) {
            Ok(()) => Ok(owner),
            Err(e) => Err((e, Some(owner))),
        }
    }
    unsafe fn prepare<S: BlockQueue>(&mut self, restore: &Restore<'a, S>) -> gpu::Result<()> {
        for at in 0..self.count {
            let context = &restore.booted().unwrap().contexts()[at];
            // Context parsing already checked the hardware FIFO geometry.
            let entries = context.fifo_entries() - 1;
            let bytes = entries * size_of::<Pending>();
            let held = MemoryRegion::allocate(crate::memory::Kind::Program, bytes as u64, align_of::<Pending>() as u64)
                .map_err(|_| gpu::Error::Bounds)?;
            let cpu = held.pointer().cast::<Pending>();
            for slot in 0..entries {
                cpu.add(slot).write(Pending::FREE);
            }
            let record = self.slots.add(at);
            ptr::addr_of_mut!((*record).backing).write(Some(held));
            // All references below derive from the SAME immovable pinned frame.
            // Do not form &mut Slot: its backing pin is borrowed by the channel.
            let backing: &'a MemoryRegion<CoherentRam> =
                (&*ptr::addr_of!((*record).backing)).as_ref().unwrap();
            let lease = backing.lease().map_err(|_| gpu::Error::Invalid)?;
            let pending = (lease, core::slice::from_raw_parts_mut(cpu, entries));
            let doorbell = restore.claim.unwrap().doorbell(context.doorbell())?;
            let mut channel = context
                .inherit(restore.initialized.ram(), doorbell, pending, Cursor::FRESH)
                .map_err(|(error, _, _)| error)?;
            ptr::addr_of_mut!((*record).share).write(crate::gpu::channel::Share {
                outstanding: 0,
                views: 1,
            });
            channel.attach(ptr::addr_of_mut!((*record).share));
            ptr::addr_of_mut!((*record).aliases).write(Some(channel.aliases()));
            ptr::addr_of_mut!((*record).rm_handle).write(context.channel());
            ptr::addr_of_mut!((*record).channel).write(Some(channel));
        }
        Ok(())
    }
    /// Every view charges the same counter until poll observes its own
    /// release. A borrowed compute or COPY view need not be taken back.
    pub(super) fn drained_put(&self, index: usize, handle: u32) -> gpu::Result<u32> {
        if index >= self.count { return Err(gpu::Error::Bounds); }
        // The registry's backing remains pinned; access only the shared
        // credit and immutable aliases, never a lent channel's pending table.
        unsafe {
            let slot = self.slots.add(index);
            if (*slot).rm_handle != handle { return Err(gpu::Error::Invalid); }
            if (*slot).share.outstanding != 0 { return Err(gpu::Error::Busy); }
            let aliases = (*slot).aliases.ok_or(gpu::Error::Missing)?;
            let put = ptr::read_volatile(aliases.userd.add(0x8c / 4));
            if put >= aliases.entries { return Err(gpu::Error::Invalid); }
            Ok(put)
        }
    }
    /// Number of actual contexts, not an admission or model count.
    pub fn len(&self) -> usize {
        self.count
    }
    /// Transfer a checked owner-assigned queue slot exactly once. Refusal
    /// leaves its original channel/backing untouched; no alias is recreated.
    pub fn take(&mut self, id: u32) -> gpu::Result<Taken<'a>> {
        if id as usize >= self.count {
            return Err(gpu::Error::Bounds);
        }
        let record = unsafe { self.slots.add(id as usize) };
        let channel = unsafe { (&mut *ptr::addr_of_mut!((*record).channel)).take() }
            .ok_or(gpu::Error::Busy)?;
        let rm_handle = unsafe { ptr::read(ptr::addr_of!((*record).rm_handle)) };
        Ok(Taken {
            id,
            rm_handle,
            compute: self.compute,
            channel,
        })
    }
    /// Compute units of the static GR geometry the bootstrap acknowledged;
    /// `None` while no reply named it.
    pub fn compute_units(&self) -> Option<u32> {
        self.compute.map(|c| c.units())
    }
    /// Spread compute bindings across contexts; priority breaks load ties.
    /// Step scheduling assigns its live priority; COPY contexts stay separate.
    pub fn take_compute_for(
        &mut self,
        priority: crate::gpu::runlist::Priority,
    ) -> gpu::Result<Taken<'a>> {
        let at = (0..self.count)
            .filter(|&at| self.runlists.get(at).is_some_and(|l| l.engine == crate::gpu::runlist::Engine::Compute))
            .min_by_key(|&at| unsafe {
                let slot = &*self.slots.add(at);
                (slot.share.views - u32::from(slot.channel.is_some()), self.runlists.get(at).unwrap().priority != priority)
            })
            .ok_or(gpu::Error::Missing)?;
        if unsafe { &*self.slots.add(at) }.channel.is_some() {
            self.take(at as u32)
        } else {
            unsafe { self.share(at) }
        }
    }
    /// First still-owned copy-engine context (`COPY4`, then `COPY5`). A copy
    /// channel never enters a model binding; only copies post on it.
    pub fn take_copy(&mut self) -> gpu::Result<Taken<'a>> {
        for at in 0..self.count {
            let copy = unsafe {
                (&*ptr::addr_of!((*self.slots.add(at)).channel))
                    .as_ref()
                    .is_some_and(|c| c.engine() == Engine::Copy)
            };
            if copy {
                return self.take(at as u32);
            }
        }
        Err(gpu::Error::Missing)
    }
    /// One more view of channel `at` (already taken), with its own pending
    /// table, attached to the channel's share record.
    unsafe fn share(&mut self, at: usize) -> gpu::Result<Taken<'a>> {
        let record = self.slots.add(at);
        // Each Instance owns its pending table. The inherited context count
        // does not impose an eight-Instance limit: RAM backs further views.
        self.views.try_reserve(1).map_err(|_| gpu::Error::Bounds)?;
        let views = (*ptr::addr_of!((*record).share))
            .views
            .checked_add(1)
            .ok_or(gpu::Error::Bounds)?;
        let aliases = ptr::read(ptr::addr_of!((*record).aliases)).ok_or(gpu::Error::Missing)?;
        let entries = aliases.entries as usize - 1;
        let bytes = entries * size_of::<Pending>();
        let held = MemoryRegion::allocate(crate::memory::Kind::Program, bytes as u64, align_of::<Pending>() as u64)
            .map_err(|_| gpu::Error::Bounds)?;
        let cpu = held.pointer().cast::<Pending>();
        for slot in 0..entries {
            cpu.add(slot).write(Pending::FREE);
        }
        let table = core::slice::from_raw_parts_mut(cpu, entries);
        let mut channel =
            Channel::inherit_engine(aliases, table, crate::gpu::channel::Engine::Compute)?;
        channel.attach(ptr::addr_of_mut!((*record).share));
        (*ptr::addr_of_mut!((*record).share)).views = views;
        self.views.push(held);
        Ok(Taken {
            id: at as u32,
            rm_handle: ptr::read(ptr::addr_of!((*record).rm_handle)),
            compute: self.compute,
            channel,
        })
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use {super::*, crate::platform::objects};
    use std::boxed::Box;

    #[test]
    fn shared_compute_views_never_consume_or_relabel_copy_contexts() {
        unsafe {
            let _pool = objects::HostPool::new(16384 * 8);
            let metadata = MemoryRegion::allocate(
                crate::memory::Kind::Program,
                (4 * size_of::<Slot>()) as u64,
                align_of::<Slot>() as u64,
            )
            .unwrap();
            let slots = metadata.pointer().cast::<Slot>();
            let engines = [Engine::Compute, Engine::Compute, Engine::Copy, Engine::Copy];
            for (at, engine) in engines.into_iter().enumerate() {
                let fifo = Box::leak(Box::new([0u64; 4]));
                let userd = Box::leak(Box::new([0u32; 40]));
                let doorbell = Box::leak(Box::new([0u32; 40]));
                let aliases = crate::gpu::channel::Aliases {
                    fifo: fifo.as_mut_ptr(),
                    entries: 4,
                    userd: userd.as_mut_ptr(),
                    userd_bytes: 160,
                    doorbell: doorbell.as_mut_ptr(),
                    doorbell_bytes: 160,
                    token: at as u32 + 1,
                };
                let backing = MemoryRegion::allocate(
                    crate::memory::Kind::Program,
                    (3 * size_of::<Pending>()) as u64,
                    align_of::<Pending>() as u64,
                )
                .unwrap();
                let pending = backing.pointer().cast::<Pending>();
                pending.cast::<[Pending; 3]>().write([Pending::FREE; 3]);
                let mut channel = Channel::inherit_engine(
                    aliases,
                    core::slice::from_raw_parts_mut(pending, 3),
                    engine,
                )
                .unwrap();
                let record = slots.add(at);
                record.write(Slot {
                    backing: Some(backing),
                    channel: None,
                    rm_handle: at as u32 + 7,
                    share: crate::gpu::channel::Share {
                        outstanding: 0,
                        views: 1,
                    },
                    aliases: Some(aliases),
                });
                channel.attach(ptr::addr_of_mut!((*record).share));
                ptr::addr_of_mut!((*record).channel).write(Some(channel));
            }
            let mut channels = Channels {
                compute: None,
                runlists: crate::gpu::runlist::Runlists::of(engines.into_iter()),
                metadata,
                slots,
                count: 4,
                views: Vec::new(),
            };
            use crate::engine::policy::schedule::{Class, Table};
            // Equal-priority bindings use both FIFOs before sharing either one.
            let mut b = channels.take_compute_for(Table::DEFAULT.priority(Class::Latency)).unwrap();
            let a = channels.take_compute_for(Table::DEFAULT.priority(Class::Latency)).unwrap();
            let latency = channels.take_compute_for(Table::DEFAULT.priority(Class::Latency)).unwrap();
            assert_eq!((a.id, b.id), (0, 1));
            assert!((*slots).channel.is_none() && (*slots.add(1)).channel.is_none());
            let batch = channels
                .take_compute_for(Table::DEFAULT.priority(Class::Batch))
                .unwrap();
            assert_eq!((latency.id, latency.rm_handle), (b.id, b.rm_handle));
            assert_eq!((batch.id, batch.rm_handle), (a.id, a.rm_handle));
            let off = Table {
                priority: false,
                ..Table::DEFAULT
            };
            let disabled = channels
                .take_compute_for(off.priority(Class::Latency))
                .unwrap();
            assert_eq!(
                (disabled.id, disabled.rm_handle),
                (batch.id, batch.rm_handle)
            );
            let mut release = 0;
            let ticket = crate::resources::Ticket { step: 7, op: 1 };
            b.channel.post(ticket, 0x4000, 4, &mut release, 9).unwrap();
            assert_eq!(channels.drained_put(1, 8), Err(gpu::Error::Busy));
            ptr::write_volatile(&mut release, 9);
            assert_eq!(b.channel.poll(), Some(ticket));
            assert_eq!(channels.drained_put(1, 8), Ok(1));
            assert_eq!(channels.drained_put(1, 7), Err(gpu::Error::Invalid));
            // Further bindings balance both compute contexts without lending COPY.
            let mut many = Vec::new();
            for _ in 0..16 {
                let lent = channels.take_compute_for(Table::DEFAULT.priority(Class::Latency));
                assert!(
                    lent.is_ok(),
                    "RAM-backed pending tables must not stop at eight views"
                );
                let view = lent.unwrap();
                assert!(view.id < 2 && view.rm_handle == view.id + 7);
                assert_eq!(view.channel.engine(), Engine::Compute);
                many.push(view);
            }
            assert!(channels.views.len() > 8);
            assert!(many.iter().any(|view| view.id == a.id));
            assert!((*slots).share.views.abs_diff((*slots.add(1)).share.views) <= 1);
            for i in 0..channels.views.len() {
                for j in 0..i {
                    assert_ne!(channels.views[i].object(), channels.views[j].object());
                }
            }
            channels.runlists = crate::gpu::runlist::Runlists::of([Engine::Compute].into_iter());
            let single = channels
                .take_compute_for(crate::gpu::runlist::Priority::High)
                .unwrap();
            assert_eq!(
                (single.id, single.rm_handle),
                (a.id, a.rm_handle),
                "a one-compute boot uses its actual Low context without relabelling it"
            );
            assert_eq!(
                ((*slots.add(2)).share.views, (*slots.add(3)).share.views),
                (1, 1)
            );
            let ce = channels.take(2).unwrap();
            assert_eq!(ce.channel.engine(), Engine::Copy);
            assert_eq!(
                ce.rm_handle, 9,
                "the original copy context remains available to its owner"
            );
            let cf = channels.take_copy().unwrap();
            assert_eq!((cf.id, cf.channel.engine()), (3, Engine::Copy));
            assert!(
                matches!(channels.take_copy(), Err(gpu::Error::Missing)),
                "both copy contexts are taken"
            );
        }
    }
}
