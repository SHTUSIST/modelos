// SPDX-License-Identifier: MIT
//! Training updates over Image-owned operands and the original Program Device.
//! A Job leases weights, Adam moments and a private gradient scratch object
//! through forward, backward and optimizer fences. Image retains the mapped
//! backing between updates; gradient contents have only update lifetime.
use crate::gpu::{execution::GpuDevice};
use core::cell::UnsafeCell;
use crate::memory::{state::transfer::MappedRange, Lease, ObjectId, ObjectMemory};
use crate::model::program::{BoundProgram, ProgramStep, SlotLease};
use crate::step::{Node, Op, Status, Step};
use crate::Result;

/// An update retains the original parameters through all three Program fences.
/// Dropping an accepted Job keeps its operand pins until device recovery.
pub struct Job<'a> {
    leases: [Option<Lease>; 4],
    pub(super) programs: core::array::IntoIter<(MappedRange<'a>, &'a UnsafeCell<u32>, u32), 3>,
}
impl<'a> Job<'a> {
    pub fn begin<const O: usize, const R: usize>(
        objects: [ObjectId; 4], programs: [(MappedRange<'a>, &'a UnsafeCell<u32>, u32); 3],
        memory: &mut ObjectMemory<O, R>,
    ) -> Result<Self> {
        let mut job = Self {
            leases: core::array::from_fn(|_| None),
            programs: programs.into_iter() };
        for (lease, object) in job.leases.iter_mut().zip(objects) {
            match memory.pin(object) {
                Ok(pin) => *lease = Some(pin),
                Err(error) => { job.release(memory); return Err(error.into()); }
            }
        }
        Ok(job)
    }
    pub(crate) fn release<const O: usize, const R: usize>(&mut self, memory: &mut ObjectMemory<O, R>) {
        for lease in &mut self.leases {
            if let Some(pin) = lease.take() { memory.unpin(pin); }
        }
    }
    /// Bind the next Image Program to the owner's reused Step and charged slot.
    /// # Safety
    /// This is the original exclusive Device; Image commands, operands and release
    /// meet `Submission::new` and their mappings stay retained through drainage.
    pub unsafe fn bind_step(
        &mut self, mut step: Step<'a>, slot: SlotLease<'a, 'a>,
        device: &mut GpuDevice<'a, 'a>, mappings: &'a [&'a crate::gpu::page_tables::Mapping],
    ) -> Result<ProgramStep<'a>> {
        let (push, release, value) = self.programs.next().unwrap();
        let bound = BoundProgram::image(slot, push, release, value);
        step.append(Node { device: 0, op: Op::Gpu, after: 0 });
        device.prepare(bound.submission(mappings));
        Ok(bound.prepare_step(step, None))
    }
}

impl crate::step::Gpu<'_> {
    pub(crate) fn training_active(&self) -> bool { self.training.is_some() }
    pub(crate) fn training_status(&mut self, cancel: bool) -> Result<Status> {
        if let Some(task) = self.task.as_mut() {
            if cancel { task.cancel(); }
            return Ok(task.step.status());
        }
        if cancel {
            unsafe { crate::platform::objects::with_memory(|m| self.training.as_mut().unwrap().release(m)) };
            self.training = None;
            self.training_result = Some((Status::Cancelled, 0));
            return Ok(Status::Cancelled);
        }
        Ok(Status::Ready)
    }
}

/// Control-body ABI: little-endian u64 GPU addresses of weight, first moment,
/// second moment and private gradient scratch, followed by three records of
/// (push VA, word count, coherent release VA, release value).
/// Programs and operands are initialized by the deployed Image, not HTTP.
/// The sole owner serializes this call with activation, serving and polling.
pub(crate) unsafe fn submit(instance: u64, body: &[u8]) -> crate::Result<()> {
    use crate::{Error as E, InstanceState};
    if body.len() != 128 { return Err(E::Invalid); }
    let word = |i: usize| u64::from_le_bytes(body[8*i..8*i+8].try_into().unwrap());
    let instance = crate::engine::owner::registry::get(instance)?;
    if instance.state() != InstanceState::Ready || instance.holds_requests() || instance.engine.training_active()
        || instance.placement_request().is_some()
    { return Err(E::State); }
    let native = instance.engine.native.as_ref().ok_or(E::State)?;
    if !native.is_idle() || !instance.engine.prefix.is_idle() { return Err(E::State); }
    let mappings = native.training_mappings();
    let range = |address: u64, bytes: u64| -> crate::Result<_> {
        mappings.iter().copied().find(|m| address >= m.virtual_address()
            && address.checked_add(bytes).is_some_and(|end| end <= m.virtual_address() + m.bytes()))
            .map(|m| MappedRange::new(m, address - m.virtual_address(), bytes))
            .ok_or(E::Invalid)
    };
    let mut parameters = [None; 4];
    for i in 0..4 {
        let mapped = range(word(i), 1)?;
        let m = mapped.mapping();
        let object = crate::platform::objects::with_memory(|memory| memory.get(m.object()))?;
        if m.virtual_address() != word(i) || m.object_offset() != 0 || m.bytes() != object.bytes
            || parameters[..i].contains(&Some(m.object()))
        { return Err(E::Invalid); }
        parameters[i] = Some(m.object());
    }
    let ids = parameters.map(Option::unwrap);
    let bytes = crate::platform::objects::with_memory(|memory| memory.get(ids[0]))?.bytes;
    for id in &ids[1..] {
        if crate::platform::objects::with_memory(|memory| memory.get(*id))?.bytes != bytes {
            return Err(E::Invalid);
        }
    }
    let mut programs = [None, None, None];
    for (phase, slot) in programs.iter_mut().enumerate() {
        let at = 4 + phase * 4;
        let words = word(at+1);
        if !(1..u64::from(crate::gpu::channel::PUSH_WORD_LIMIT)).contains(&words) { return Err(E::Invalid); }
        let bytes = words * 4;
        let value = u32::try_from(word(at+3)).map_err(|_| E::Invalid)?;
        if word(at) % 4 != 0 || word(at+2) % 4 != 0 { return Err(E::Invalid); }
        let push = range(word(at), bytes)?;
        let signal = range(word(at+2), 4)?;
        let m = signal.mapping();
        let object = crate::platform::objects::with_memory(|memory| memory.get(m.object()))?;
        if object.location.tier != crate::memory::Tier::Ram || ids.contains(&m.object()) { return Err(E::Invalid); }
        let offset = m.object_offset() + word(at+2) - m.virtual_address();
        for i in 0..3 {
            let command = range(word(4+4*i), word(5+4*i).checked_mul(4).ok_or(E::Invalid)?)?;
            let c = command.mapping();
            let at = c.object_offset() + command.address() - c.virtual_address();
            if c.object() == m.object() && offset < at + command.bytes() && at < offset + 4 {
                return Err(E::Invalid);
            }
        }
        let physical = object.location.address + offset;
        let release = &*((crate::platform::objects::map_base() + physical) as *const core::cell::UnsafeCell<u32>);
        *slot = Some((push, release, value));
    }
    instance.flush_prefix()?;
    let job = crate::platform::objects::with_memory(|memory| Job::begin(ids, programs.map(Option::unwrap), memory))?;
    instance.engine.planned_slot = None;
    crate::image::activation::retention::training_submitted();
    instance.engine.training = Some(job);
    instance.engine.training_result = None;
    Ok(())
}

#[cfg(test)]
#[path = "../../tests/core/training_job.rs"]
mod tests;
