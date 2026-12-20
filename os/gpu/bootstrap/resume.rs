// SPDX-License-Identifier: MIT
//! Continue a predecessor image's completed bootstrap on the same live GSP
//! queue and channels. The record carries device facts in fixed-width
//! fields: the ring and its host cursors, RM handles, acknowledged
//! allocations, modes and geometry, and each channel's cursor. It carries no
//! schedule: the resumed owner posts its whole control set again.
use super::{Booted, Hardware, Program};
use crate::gpu::{
    bootstrap::{identity, preemption, schedule, topology::Compute},
    runlist::{Preemption, Runlists},
    Error, Result,
};
const MAX: usize = Runlists::MAX;

/// Where a channel continues: the USERD put its predecessor published, and
/// the release word of the Op before it with the value that completes it.
/// Blackwell publishes no GPGet, so that release proves the GPU consumed
/// every entry before `put`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cursor {
    pub put: u32,
    pub release_value: u32,
    pub release_pa: u64,
}
impl Cursor {
    /// A context bootstrap just handed over: nothing posted on it yet.
    pub const FRESH: Self = Self {
        put: 0,
        release_value: 0,
        release_pa: 0,
    };
}

/// A completed bootstrap's facts, as a replacement image reads them.
/// Zero means none for every handle, mode, allocation and geometry word.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuResume {
    /// The GSP ring's physical base and its host TX/RX cursors.
    pub ring: u64,
    pub tx: u32,
    pub rx: u32,
    /// The sequence the next RM control takes.
    pub next_sequence: u32,
    pub client: u32,
    pub subdevice: u32,
    pub groups: [u32; MAX],
    /// Each context's channel handle and the group it was allocated in.
    pub channels: [[u32; 2]; MAX],
    /// Acknowledged compute preemption: channel handle, then 1 Fence or 2 Cta.
    pub modes: [[u32; 2]; MAX],
    /// TPCs, SMs per TPC and their product, from the static-GR reply.
    pub compute: [u32; 3],
    /// Each context's acknowledged allocation: channel, flags, instance,
    /// bytes and address space.
    pub allocations: [[u64; 5]; MAX],
    /// Each context's cursor, in context order.
    pub cursors: [Cursor; MAX],
}

impl<'a, H: Hardware> Booted<'a, H> {
    /// Serialize all contexts, including a channel whose put wrapped to zero.
    /// Refuse a partial schedule even if an older schedule is still usable.
    pub fn record(&self, gsp: (u32, u32), channels: &[Cursor]) -> Result<GpuResume> {
        if channels.iter().any(|&c| c != Cursor::FRESH && c.release_pa == 0) {
            return Err(Error::Invalid);
        }
        self.snapshot(gsp, channels)
    }
    fn snapshot(&self, gsp: (u32, u32), channels: &[Cursor]) -> Result<GpuResume> {
        self.drained()?;
        if channels.len() != self.contexts().len() || channels.len() > MAX {
            return Err(Error::Invalid);
        }
        let handles = self.scheduling.handles();
        let mut record = GpuResume {
            ring: self.ring,
            tx: gsp.0,
            rx: gsp.1,
            next_sequence: self.next_sequence,
            client: handles.client.unwrap_or(0),
            subdevice: handles.subdevice.unwrap_or(0),
            compute: self.compute.map_or([0; 3], |c| [c.tpcs, c.sms_per_tpc, c.units]),
            ..GpuResume::default()
        };
        for at in 0..MAX {
            record.groups[at] = handles.groups[at].unwrap_or(0);
            record.channels[at] = handles.channels[at].map_or([0; 2], |(c, g)| [c, g]);
            record.modes[at] = self.preemption.modes[at].map_or([0; 2], |(c, mode)| match mode {
                Preemption::Fence => [c, 1],
                Preemption::Cta => [c, 2],
            });
            record.allocations[at] = self.identities.channels[at].map_or([0; 5], |a| {
                [a.channel.into(), a.flags.into(), a.instance, a.bytes, a.address_space.into()]
            });
        }
        for (slot, cursor) in record.cursors.iter_mut().zip(channels) {
            *slot = *cursor;
        }
        record.validate(&self.program)?;
        Ok(record)
    }
    fn drained(&self) -> Result<()> {
        if let Some((_, _, failed)) = self.cache {
            return Err(failed.unwrap_or(Error::Busy));
        }
        let posting = self.posting.as_ref().ok_or(Error::Busy)?;
        if !posting.complete() { return Err(posting.failed.unwrap_or(Error::Busy)); }
        Ok(())
    }
    /// Continue a predecessor's bootstrap without executing its tape again.
    /// Nothing is posted here: the first `post_schedule` posts the whole
    /// control set at the recorded sequence, from this image's own runlists.
    /// # Safety
    /// `record` is the predecessor's `record` of the SAME GPU, ring and
    /// `program`, and `hardware` binds that ring at the recorded cursors
    /// (`Mapped::resume_at`). Every Executor obligation holds as if this
    /// owner had executed the tape itself.
    pub unsafe fn resume(
        program: Program<'a>,
        hardware: H,
        tx: &'a mut [u8],
        rx: &'a mut [u8],
        copy: &'a mut [u8],
        record: &GpuResume,
    ) -> Result<Self> {
        record.validate(&program)?;
        if record.cursors.iter().any(|&c| c != Cursor::FRESH && c.release_pa == 0) {
            return Err(Error::Invalid);
        }
        Self::resume_checked(program, hardware, tx, rx, copy, record)
    }
    unsafe fn resume_checked(
        program: Program<'a>, hardware: H, tx: &'a mut [u8], rx: &'a mut [u8],
        copy: &'a mut [u8], record: &GpuResume,
    ) -> Result<Self> {
        if tx.len() < 2 * crate::gpu::gsp::PAGE
            || rx.len() < crate::gpu::rm::CONTROL_HEAD + crate::gpu::rm::CACHE_FLUSH_BYTES
            || copy.len() < crate::gpu::rm::CONTROL_HEAD + crate::gpu::rm::CACHE_FLUSH_BYTES
        {
            return Err(Error::Bounds);
        }
        let mut scheduling = schedule::Trace::default();
        let mut preemption = preemption::Trace::default();
        let mut identities = identity::Trace::default();
        let handle = |word: u32| (word != 0).then_some(word);
        scheduling.handles.client = handle(record.client);
        scheduling.handles.subdevice = handle(record.subdevice);
        for at in 0..MAX {
            let [channel, group] = record.channels[at];
            scheduling.handles.groups[at] = handle(record.groups[at]);
            scheduling.handles.channels[at] = handle(channel).map(|c| (c, group));
            preemption.modes[at] = match record.modes[at] {
                [_, 0] => None,
                [c, 1] => Some((c, Preemption::Fence)),
                [c, 2] => Some((c, Preemption::Cta)),
                _ => return Err(Error::Invalid),
            };
            let [channel, flags, instance, bytes, address_space] = record.allocations[at];
            identities.channels[at] = (instance != 0).then_some(identity::Allocation {
                channel: channel as u32,
                flags: flags as u32,
                instance,
                bytes,
                address_space: address_space as u32,
            });
        }
        let [tpcs, sms_per_tpc, units] = record.compute;
        Ok(Self {
            preemption,
            identities,
            scheduling,
            posting: None,
            cache: None,
            compute: (units != 0).then_some(Compute { tpcs, sms_per_tpc, units }),
            hardware,
            program,
            tx,
            rx,
            copy,
            ring: record.ring,
            next_sequence: record.next_sequence,
        })
    }
}

impl GpuResume {
    fn validate(&self, program: &Program<'_>) -> Result<()> {
        let contexts = program.contexts();
        if contexts.is_empty() || contexts.len() > MAX || self.ring == 0
            || self.ring & 4095 != 0 || self.client == 0 || self.subdevice == 0
        {
            return Err(Error::Invalid);
        }
        let [tpcs, sms, units] = self.compute;
        if self.compute != [0; 3]
            && (units == 0 || units > i32::MAX as u32 || tpcs.checked_mul(sms) != Some(units))
        {
            return Err(Error::Invalid);
        }
        let computes = contexts.iter().filter(|c| c.role() == crate::gpu::channel::Engine::Compute).count();
        if 1 + 2 * computes > MAX { return Err(Error::Bounds); }
        for at in 0..MAX {
            let [channel, group] = self.channels[at];
            let [mode_channel, mode] = self.modes[at];
            if (mode_channel, mode) != (0, 0)
                && (!matches!(mode, 1 | 2)
                    || self.modes[..at].iter().any(|m| m[0] == mode_channel)
                    || !contexts.iter().any(|c| c.channel() == mode_channel
                        && c.role() == crate::gpu::channel::Engine::Compute))
            {
                return Err(Error::Invalid);
            }
            let [allocated, flags, instance, bytes, space] = self.allocations[at];
            let Some(context) = contexts.get(at) else {
                if self.channels[at] != [0; 2] || self.allocations[at] != [0; 5]
                    || self.cursors[at] != Cursor::FRESH { return Err(Error::Invalid); }
                continue;
            };
            if context.words[1] != u64::from(self.client) || context.channel() != channel
                || group == 0 || !self.groups.contains(&group)
                || self.cursors[at].put as usize >= context.fifo_entries()
                || self.cursors[at].release_pa & 3 != 0
            {
                return Err(Error::Invalid);
            }
            if self.allocations[at] != [0; 5] && (allocated != u64::from(channel)
                || flags > u64::from(u32::MAX) || space > u64::from(u32::MAX)
                || instance == 0 || instance & 4095 != 0 || bytes < 0x208
                || instance.checked_add(bytes).is_none_or(|end| end > 1 << 52))
            {
                return Err(Error::Invalid);
            }
        }
        Ok(())
    }
}

impl<'a> Booted<'a, crate::gpu::bootstrap::ports::Mapped<'a>> {
    /// A trusted whole-image transfer has collected every view's SYS
    /// release before retiring its backing. The old addresses may already
    /// belong to unrelated objects. Use that proof plus a live USERD check.
    pub(in crate::gpu) unsafe fn resume_drained(
        program: Program<'a>, mut hardware: crate::gpu::bootstrap::ports::Mapped<'a>,
        tx: &'a mut [u8], rx: &'a mut [u8], copy: &'a mut [u8], record: &GpuResume,
    ) -> Result<Self> {
        record.validate(&program)?;
        for (context, cursor) in program.contexts().iter().zip(record.cursors) {
            context.check_drained(hardware.ram, cursor)?;
        }
        hardware.verify_resume(record.ring, record.tx, record.rx)?;
        crate::log::note(b"ROLE_WARM_GSP verified tx=", &[(b"", record.tx.into()),
            (b" rx=", record.rx.into()), (b" next_sequence=", record.next_sequence.into())]);
        Self::resume_checked(program, hardware, tx, rx, copy, record)
    }
    pub(crate) fn report_resumed(&self) {
        if let Ok((tx, rx)) = self.hardware.positions(self.ring) {
            crate::log::note(b"ROLE_WARM_GSP schedule_and_flush_ack tx=", &[(b"", tx.into()),
                (b" rx=", rx.into()), (b" next_sequence=", self.next_sequence.into())]);
        }
    }
    pub(crate) fn checkpoint(&self, cursors: &[Cursor]) -> Result<GpuResume> {
        self.snapshot(self.hardware.positions(self.ring)?, cursors)
    }
    /// Prepare before committing. Rebinding leaves the allocation, queue
    /// backing, MMU loan, scratch and all external Booted pointers intact.
    pub(crate) fn begin_handoff(&mut self, preemption: bool) -> Result<()> {
        self.drained()?;
        let lists = self.runlists().with_preemption(|_| {
            Some(if preemption { Preemption::Cta } else { Preemption::Fence })
        });
        let next = self.prepare_schedule(&lists)?;
        self.hardware.rebind(self.ring)?;
        self.posting = Some(next);
        Ok(())
    }
}
