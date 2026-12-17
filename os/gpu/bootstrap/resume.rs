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
    /// This bootstrap's facts, taken with no RPC outstanding: `gsp` is the
    /// queue's host (tx, rx) and `channels` each context's cursor in order.
    pub fn record(&self, gsp: (u32, u32), channels: &[Cursor]) -> GpuResume {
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
        record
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
