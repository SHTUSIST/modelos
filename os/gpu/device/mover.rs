// SPDX-License-Identifier: MIT
//! `Op::Move` on a GPU channel's copy engine reads owner-retained COPY
//! operands after its producer dependency fences.
//! The same device handles disk uploads, tier moves and worker COPY, and fences
//! each encoded batch by its one SYS release.
//! One Move is in flight at a time: a Step's Move nodes run one after another,
//! each posted on the fence of the one before.
use crate::{
    gpu::{
        dma,
        channel::Channel,
        execution::GpuDevice,
        program::CopyOperands,
        page_tables::Mapping,
    },
    memory::{state::transfer::MappedRange, CoherentRam, MemoryRegion, Tier},
    resources::{
        execution::{Error, Result},
        Completion, Device, Op, Posted, Ticket, Work,
    },
};
use core::{borrow::BorrowMut, cell::UnsafeCell, marker::PhantomData};

#[must_use = "Retain the COPY device through the Step's drainage"]
pub struct Mover<'a, 'c, D = GpuDevice<'a, 'c>> {
    device: D,
    _channel: PhantomData<&'c ()>,
    commands: &'a mut [u32],
    push: MappedRange<'a>,
    signal: &'a UnsafeCell<u32>,
    release: u64,
    /// A Move with no transfers still owes the Step one completion.
    empty: Option<Ticket>,
    pub(crate) pool: Option<&'c crate::gpu::copy::Pool<'c>>,
    copy: Option<(crate::gpu::copy::Lease<'c>, Channel<'c>)>,
    /// Summed `busy_ns` of the Moves this Mover fenced; disk Moves of the same Step are not in it.
    pub(crate) copy_busy_ns: u64,
}
impl<'a, 'c> Mover<'a, 'c> {
    /// Bind a producer-written operand list to an idle independent COPY channel.
    ///
    /// # Safety
    /// The command and release mappings are the corresponding CPU/GPU aliases
    /// in this channel's space. Keep them, the producer and its operands through
    /// Step drainage; no other writer may use this staging before it drains.
    pub unsafe fn bind(
        channel: Channel<'c>,
        (commands, words): (MappedRange<'a>, &'a mut [u32]),
        (release, signal): (MappedRange<'a>, &'a UnsafeCell<u32>),
    ) -> Self {
        Self::with_device(GpuDevice::new(channel), (commands, words), (release, signal))
    }
    /// Bind COPY staging to the owner's existing device or its leased channel.
    ///
    /// # Safety
    /// The same mapping, alias and retention contract as `bind` applies.
    pub unsafe fn with_device<D: BorrowMut<GpuDevice<'a, 'c>>>(
        device: D,
        (commands, words): (MappedRange<'a>, &'a mut [u32]),
        (release, signal): (MappedRange<'a>, &'a UnsafeCell<u32>),
    ) -> Mover<'a, 'c, D> {
        Mover {
            device,
            _channel: PhantomData,
            push: commands.head(words.len() as u64 * 4),
            commands: words,
            signal,
            release: release.address(),
            empty: None,
            pool: None,
            copy: None,
            copy_busy_ns: 0,
        }
    }
    /// Bind the owner's mapped command RAM, whose last word is its release.
    ///
    /// # Safety
    /// The command mapping and CPU alias name this same retained RAM Object.
    /// Keep it and every operand's backing through Step drainage, as for `bind`.
    pub unsafe fn over_command<D: BorrowMut<GpuDevice<'a, 'c>>>(
        command: &MemoryRegion<CoherentRam>,
        device: D,
        mapping: &'a Mapping,
    ) -> Mover<'a, 'c, D> {
        let offset = command.physical().bytes - 4;
        let signal = &*command.pointer().add(offset as usize).cast::<UnsafeCell<u32>>();
        let commands =
            core::slice::from_raw_parts_mut(command.pointer().cast::<u32>(), offset as usize / 4);
        Self::with_device(
            device,
            (MappedRange::new(mapping, 0, offset), commands),
            (MappedRange::new(mapping, offset, 4), signal),
        )
    }
    /// Return this Move's original channel directly to its pool.
    /// # Safety
    /// The serialized owner supplies this channel's original lease and retains
    /// its operands and staging until every accepted ticket has been collected.
    pub unsafe fn release(mut self, mut lease: crate::gpu::copy::Lease<'c>) -> core::result::Result<(), (Self, crate::gpu::copy::Lease<'c>)> {
        if self.empty.is_some() { return Err((self, lease)); }
        lease.restore(self.device.channel);
        if let Err(mut lease) = lease.release() {
            self.device.channel = lease.take().unwrap().channel;
            return Err((self, lease));
        }
        Ok(())
    }
    /// The channel's device back, once no Move is in flight.
    pub fn into_device(mut self) -> core::result::Result<GpuDevice<'a, 'c>, Self> {
        if self.in_flight() { return Err(self); }
        unsafe { self.return_copy(); }
        Ok(self.device)
    }
}
impl<'a, 'c, D: BorrowMut<GpuDevice<'a, 'c>>> Mover<'a, 'c, D> {
    /// The last accepted Move drained, or its post accepted nothing.
    unsafe fn return_copy(&mut self) {
        if let Some((mut lease, compute)) = self.copy.take() {
            lease.restore(core::mem::replace(&mut self.device.borrow_mut().channel, compute));
            lease.release().ok().unwrap();
        }
    }
    /// Whether a Move is in flight.
    pub fn in_flight(&self) -> bool {
        self.empty.is_some() || self.device.borrow().channel().in_flight()
    }
}
impl<'a, 'c, D: BorrowMut<GpuDevice<'a, 'c>>> Device for Mover<'a, 'c, D> {
    fn post(&mut self, ticket: Ticket, op: &Op<'_>, _batch: &[Work]) -> Result<Posted> {
        if self.in_flight() {
            return Ok(Posted::Busy);
        }
        let plan = match *op {
            Op::Move { plan } => plan,
            Op::Gpu => {
                return self.device.borrow_mut().post(ticket, op, &[]);
            }
            _ => return Err(Error::Invalid),
        };
        let (list, count) = plan.list();
        if count == 0 {
            self.empty = Some(ticket);
            return Ok(Posted::Accepted);
        }
        // A denied lease retries without reading operands or rebuilding commands.
        let loan = self.pool.and_then(|pool| unsafe { pool.take(false) });
        if loan.is_none() && self.pool.is_some_and(|pool| pool.independent()) { return Ok(Posted::Busy); }
        // The Step's producer dependency fenced before post reads this list.
        let list = unsafe { core::slice::from_raw_parts(list as *const CopyOperands, count as usize) };
        let copies = list.iter().map(|copy| copy.with_release(self.release, 1));
        let words = dma::encode_batch(copies, plan.independent, self.commands);
        // Channel resets the coherent release before publishing accepted commands.
        let started = unsafe { crate::platform::envelope::role_now_ns() };
        if let Some(mut lease) = loan {
            let copy = lease.take().unwrap().channel;
            self.copy = Some((lease, core::mem::replace(&mut self.device.borrow_mut().channel, copy)));
        }
        match unsafe { self.device.borrow_mut().channel.post(
            ticket, self.push.address(), words as u32, self.signal.get(), 1,
        ) } {
            Ok(()) => {
                let bytes = if plan.object().location.tier == Tier::Ram && plan.destination().tier == Tier::Vram {
                    list.iter().map(|copy| u64::from(copy.bytes)).sum()
                } else { 0 };
                self.device.borrow_mut().copying = Some((started, bytes));
                Ok(Posted::Accepted)
            },
            Err(error) => {
                unsafe { self.return_copy(); }
                if error == crate::gpu::Error::Busy { Ok(Posted::Busy) } else { Err(Error::Engine) }
            }
        }
    }

    fn poll(&mut self) -> Result<Option<Completion>> {
        let mut completion = match self.empty.take() {
            Some(ticket) => Some(Completion { ticket, result: Ok(()), busy_ns: 0 }),
            None => self.device.borrow_mut().poll()?,
        };
        if let Some(done) = &mut completion {
            if let Some((started, bytes)) = self.device.borrow_mut().copying.take() {
                done.busy_ns = unsafe { crate::platform::envelope::role_now_ns() }.saturating_sub(started);
                self.copy_busy_ns = self.copy_busy_ns.saturating_add(done.busy_ns);
                if started != 0 && done.busy_ns != 0 && bytes != 0 {
                    let rate = (u128::from(bytes) * 1_000_000_000 / u128::from(done.busy_ns)) as u64;
                    let channel = &mut self.device.borrow_mut().channel;
                    channel.link = channel.link.max(rate);
                }
            }
            self.device.borrow_mut().clear_prepared();
            unsafe { self.return_copy(); }
        }
        Ok(completion)
    }
}

#[cfg(test)]
#[path = "mover_tests.rs"]
mod tests;
