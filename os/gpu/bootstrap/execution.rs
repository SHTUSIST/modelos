// SPDX-License-Identifier: MIT
//! Execute the existing producer tape as one Engine Op. Each poll advances up to
//! 64 ready operations or 4 KiB fragments, yielding on a device wait. No recorded RX
//! injection, independent owner loop or model-Ready shortcut exists here.
use super::{domain::Domain, record, Context};
use crate::{
    engine::{Completion, Device, Op, Posted, Ticket},
    gpu::{
        self,
        gsp::{wide, word, Frame, Received},
    },
    Work,
};
use gpu::{Error, Result};
const CHUNK: usize = 4096;
/// The physical space selected by the ORIGINAL operation, not a placement policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Space {
    Ram,
    Vram,
    PhysicalBarOrRam,
    Bar,
}
/// Actual bootstrap ports. No default/no-op implementation is supplied.
/// # Safety
/// Implementations retain the SAME charged RAM Objects/pins, actual PCI/BAR
/// mappings, firmware ring and exclusive GPU/reset owner through completion or
/// ACTUAL reset. Errors after possible publication keep those owners; dropping
/// this value may not free/reuse DMA storage. The owner supplies declared
/// RAM/BAR ranges from its current mappings.
/// Memory reads/writes/flushes use real coherence; GSP uses the existing sole
/// gsp::Queue and its live RX, never an expected reply passed by the executor.
/// `realtime_ns` is an actual wall-clock sample, not elapsed uptime or tape time.
/// All operations are bounded; Busy accepts nothing, with no hidden wait loop.
pub unsafe trait Hardware {
    /// One actual BAR0 register read; never a hidden retry.
    fn read32(&mut self, offset: u64) -> Result<u32>;
    /// One ordered actual BAR0 write; failure may leave ownership unknown.
    fn write32(&mut self, offset: u64, value: u32) -> Result<()>;
    /// Bounded physical read from the admitted original owner.
    fn read(&mut self, space: Space, address: u64, out: &mut [u8]) -> Result<()>;
    /// Bounded physical write to the admitted original owner.
    fn write(&mut self, space: Space, address: u64, bytes: &[u8]) -> Result<()>;
    /// Actual RAM cache publication and device visibility ordering.
    fn flush(&mut self, address: u64, bytes: u64) -> Result<()>;
    /// Exact-width config cycle on the admitted actual function.
    fn pci_write(&mut self, bdf: u64, offset: u64, width: u64, value: u64) -> Result<()>;
    /// Live wall-clock sample used by the original secure-clock offset.
    fn realtime_ns(&mut self) -> Result<u64>;
    /// Publish through the sole live GSP Queue; Busy must accept nothing.
    fn gsp_post(&mut self, ring: u64, frame: Frame<'_>) -> Result<()>;
    /// Receive actual DMA bytes through that same Queue, without expected data.
    fn gsp_receive(&mut self, ring: u64, out: &mut [u8]) -> Result<Option<Received>>;
}
/// Original physical/VA owner placement, validated against ACTUAL GPU capacity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Owner {
    words: [u64; 8],
}
impl Owner {
    fn parse(p: &[u8]) -> Result<Self> {
        Ok(Self { words: super::le_words(p)? })
    }
    /// Actual physical VRAM allocation, separate from virtual scope.
    pub fn vram(&self) -> crate::resources::Range {
        crate::resources::Range {
            address: self.words[1],
            bytes: self.words[2],
        }
    }
    /// Original placement constructor's channel handle, not the OS runlist ID.
    pub fn channel(&self) -> u32 {
        self.words[7] as u32
    }
}
/// Fully checked immutable tape; owns no hardware readiness or physical memory.
pub struct Program<'a> {
    pub(super) tape: &'a [u8],
    contexts: alloc::vec::Vec<Context>,
    tx: usize,
    rx: usize,
    pub(super) owner: Owner,
    domain: Domain,
    hardware: Option<super::hardware::Facts>,
}
impl<'a> Program<'a> {
    /// Read scratch sizes and owner metadata from the original producer tape.
    /// The executor dispatches its operations and checks actual device replies.
    pub fn parse(tape: &'a [u8]) -> Result<Self> {
        let mut contexts = alloc::vec::Vec::new();
        let (mut at, mut tx, mut rx) = (0, 0, 0);
        let (mut owner, mut domain, mut hardware) = (None, None, None);
        while at < tape.len() {
            let (k, _, _, p, next) = record(tape, at)?;
            match k {
                4 => tx = tx.max((p.len() + 24).div_ceil(4096) * 4096),
                10 => tx = tx.max(p.len()),
                5 => rx = rx.max(p.len()),
                29 => owner = Some(Owner::parse(p)?),
                30 => {
                    let context = Context::parse(p)?;
                    if contexts.iter().any(|old: &Context| old.channel() == context.channel()) {
                        return Err(Error::Invalid);
                    }
                    contexts.try_reserve(1).map_err(|_| Error::Bounds)?;
                    contexts.push(context);
                }
                31 => domain = Some(Domain::parse(p)?),
                33 => hardware = Some(super::hardware::Facts::parse(p)?),
                _ => {}
            }
            at = next;
        }
        Ok(Self {
            tape,
            contexts,
            tx,
            rx,
            owner: owner.ok_or(Error::Missing)?,
            domain: domain.ok_or(Error::Missing)?,
            hardware,
        })
    }
    /// Exact caller-charged TX and RX scratch capacities (bytes).
    pub fn scratch(&self) -> (usize, usize) {
        (self.tx, self.rx)
    }
    /// Dynamic original native queue metadata; still no channel readiness.
    pub fn contexts(&self) -> &[Context] {
        &self.contexts
    }
    /// Original typed hardware identity, absent on diagnostic tapes.
    /// A real resource factory must refuse absence; it cannot guess a GPU.
    pub fn hardware(&self) -> Option<super::hardware::Facts> {
        self.hardware
    }
}
/// Existing Step adapter. It owns the real hardware ports and charged scratch;
/// failures return one completion outcome to the reset owner.
#[must_use = "Keep bootstrap resources through whole Step completion or actual reset"]
pub struct Executor<'a, H: Hardware> {
    program: Program<'a>,
    hardware: H,
    tx: &'a mut [u8],
    rx: &'a mut [u8],
    copy: &'a mut [u8],
    ticket: Option<Ticket>,
    complete: bool,
    at: usize,
    part: usize,
    waiting: bool,
    ring: u64,
    timer: Option<u64>,
    clock_pair: Option<(u64, u64)>,
    topology: super::topology::Trace,
    preemption: super::preemption::Trace,
    identities: super::identity::Trace,
    scheduling: super::schedule::Trace,
    next_sequence: u32,
}
impl<'a, H: Hardware> Executor<'a, H> {
    pub fn new(
        program: Program<'a>,
        hardware: H,
        tx: &'a mut [u8],
        rx: &'a mut [u8],
        copy: &'a mut [u8],
    ) -> Self {
        Self {
            program,
            hardware,
            tx,
            rx,
            copy,
            ticket: None,
            complete: false,
            at: 0,
            part: 0,
            waiting: false,
            ring: 0,
            timer: None,
            clock_pair: None,
            topology: super::topology::Trace::default(),
            preemption: super::preemption::Trace::default(),
            identities: super::identity::Trace::default(),
            scheduling: super::schedule::Trace::default(),
            next_sequence: 1,
        }
    }
    /// Current original tape byte offset; observation only.
    pub fn offset(&self) -> usize {
        self.at
    }
    fn stable_clock(&mut self, high: u64, low: u64) -> Result<Option<u64>> {
        let a = self.hardware.read32(high)?;
        let b = self.hardware.read32(low)?;
        let c = self.hardware.read32(high)?;
        Ok((a == c).then_some((a as u64) << 32 | b as u64))
    }
    fn advance(&mut self) -> Result<bool> {
        let (k, a, v, p, next) = record(self.program.tape, self.at)?;
        if self.waiting {
            if self.hardware.read32(0xb830b0)? & 0x80000000 != 0 {
                return Ok(false);
            }
            self.waiting = false;
            self.at = next;
            return Ok(false);
        }
        let done = match k {
            0 => {
                self.complete = true;
                return Ok(true);
            }
            1 => {
                self.hardware.write32(a, v as u32)?;
                if a == 0xb830b0 && v & 0x80000000 != 0 {
                    self.waiting = true;
                    false
                } else {
                    true
                }
            }
            2 => self.hardware.read32(a)? == v as u32,
            3 | 13 | 23 => {
                let n = (p.len() - self.part).min(CHUNK);
                self.hardware.write(
                    if k == 3 {
                        Space::Ram
                    } else if k == 23 {
                        Space::Vram
                    } else {
                        Space::PhysicalBarOrRam
                    },
                    a + self.part as u64,
                    &p[self.part..self.part + n],
                )?;
                if k == 3 {
                    self.hardware.flush(a + self.part as u64, n as u64)?;
                }
                self.part += n;
                if self.part == p.len() {
                    if k == 3 && p.len() == gpu::gsp::RING_BYTES {
                        self.ring = a;
                    }
                    true
                } else {
                    false
                }
            }
            4 | 10 => {
                let bytes = if k == 10 {
                    self.tx[..p.len()].copy_from_slice(p);
                    p.len()
                } else {
                    Frame::encode(a as u8, p, self.tx)?.bytes().len()
                };
                let payload_len = word(self.tx, 16) as usize;
                let payload = &mut self.tx[24..24 + payload_len];
                if a == 0x26 && payload_len == 2296 {
                    payload[520..528]
                        .copy_from_slice(&self.timer.ok_or(Error::Missing)?.to_le_bytes());
                }
                if a == 0x25
                    && payload_len == 272
                    && word(payload, 12) == 0x4c
                    && word(payload, 40) == 0x20801803
                {
                    payload[72..].fill(0);
                }
                let frame = Frame::parse(&self.tx[..bytes])?;
                match self.hardware.gsp_post(self.ring, frame) {
                    Err(Error::Busy) => return Ok(false),
                    other => other?,
                }
                if a == 0x25 {
                    self.topology.request(frame)?;
                    self.preemption.request(frame);
                    self.identities.request(frame, &self.program.contexts);
                    self.scheduling.request(frame, &self.program.contexts);
                    if payload_len >= 32 {
                        self.next_sequence = self.next_sequence.max(
                            word(frame.payload(), 24)
                                .checked_add(1)
                                .ok_or(Error::Bounds)?,
                        );
                    }
                }
                true
            }
            5 => {
                let Some(received) = self.hardware.gsp_receive(self.ring, self.rx)? else {
                    return Ok(false);
                };
                if received.kind as u64 != a
                    || received.bytes != p.len()
                    || self.rx[..received.bytes] != *p
                {
                    return Err(Error::Invalid);
                }
                self.topology.reply(&self.rx[..received.bytes])?;
                self.preemption.reply(&self.rx[..received.bytes]);
                self.identities.reply(&self.rx[..received.bytes]);
                self.scheduling.reply(&self.rx[..received.bytes]);
                true
            }
            6 => {
                let Some(gpu) = self.stable_clock(0x118f58, 0x118f54)? else {
                    return Ok(false);
                };
                let realtime = match self.hardware.realtime_ns() {
                    Err(Error::Busy) => return Ok(false),
                    other => other?,
                };
                let offset = realtime.wrapping_sub(gpu);
                self.hardware.write32(0x118df8, (offset >> 32) as u32)?;
                self.hardware.write32(0x118df4, offset as u32 | 1)?;
                self.timer = Some(offset);
                true
            }
            7 => {
                if self.hardware.read32(a)? != v as u32 {
                    return Err(Error::Invalid);
                }
                true
            }
            11 => {
                self.hardware.pci_write(wide(p, 0), a, v, wide(p, 8))?;
                true
            }
            14 => {
                let pair = a & !7;
                let clock =
                    if let Some((old, clock)) = self.clock_pair.filter(|(old, _)| *old == pair) {
                        let _ = old;
                        clock
                    } else {
                        let Some(clock) = self.stable_clock(0xbb0084, 0xbb0080)? else {
                            return Ok(false);
                        };
                        self.clock_pair = Some((pair, clock));
                        clock
                    };
                let value = if v == 0xbb0080 {
                    clock as u32
                } else {
                    (clock >> 32) as u32
                };
                self.hardware
                    .write(Space::PhysicalBarOrRam, a, &value.to_le_bytes())?;
                true
            }
            16 => {
                let remaining = v - self.part as u64;
                let n = remaining.min(CHUNK as u64);
                self.hardware.flush(a + self.part as u64, n)?;
                self.part += n as usize;
                if self.part as u64 == v {
                    self.hardware.read32(0)?;
                    true
                } else {
                    false
                }
            }
            17 => {
                self.hardware.read32(a)?;
                true
            }
            18 => {
                self.hardware.write(Space::Bar, a, p)?;
                true
            }
            19 => {
                self.hardware
                    .read(Space::Bar, a, &mut self.copy[..v as usize])?;
                true
            }
            20 => {
                if self.hardware.read32(0xb8300c)? != word(p, 20) {
                    return Err(Error::Invalid);
                }
                true
            }
            24 => {
                let (src, bytes, source, dest) = (wide(p, 0), wide(p, 8), wide(p, 16), wide(p, 24));
                let n = (bytes - self.part as u64).min(CHUNK as u64) as usize;
                let backwards = source == dest && a > src && a < src + bytes;
                let offset = if backwards {
                    bytes - self.part as u64 - n as u64
                } else {
                    self.part as u64
                };
                self.hardware.read(
                    if source == 1 { Space::Vram } else { Space::Ram },
                    src + offset,
                    &mut self.copy[..n],
                )?;
                self.hardware.write(
                    if dest == 1 { Space::Vram } else { Space::Ram },
                    a + offset,
                    &self.copy[..n],
                )?;
                if dest == 0 {
                    self.hardware.flush(a + offset, n as u64)?;
                }
                self.part += n;
                self.part as u64 == bytes
            }
            27 | 29 | 30 | 31 | 33 => true,
            28 => true,
            _ => return Err(Error::Unsupported),
        };
        if done {
            self.at = next;
            self.part = 0;
        }
        Ok(false)
    }
    /// Extract the SAME resource owner only after this exact nonempty bootstrap
    /// Op and whole empty-batch activation Step completed, not an empty Step.
    /// Bootstrap completion is not code/weights/KV initialization or model Ready.
    pub fn finish(self) -> Booted<'a, H> {
        Booted {
            hardware: self.hardware,
            program: self.program,
            tx: self.tx,
            rx: self.rx,
            copy: self.copy,
            ring: self.ring,
            next_sequence: self.next_sequence,
            compute: self.topology.compute(),
            preemption: self.preemption,
            identities: self.identities,
            scheduling: self.scheduling,
            posting: None,
            cache: None,
        }
    }
}
impl<H: Hardware> Device for Executor<'_, H> {
    fn post(&mut self, ticket: Ticket, _op: &Op<'_>, _batch: &[Work]) -> crate::Result<Posted> {
        if self.ticket.is_some() {
            return Ok(Posted::Busy);
        }
        self.ticket = Some(ticket);
        Ok(Posted::Accepted)
    }
    fn poll(&mut self) -> crate::Result<Option<Completion>> {
        if self.ticket.is_none() || self.complete {
            return Ok(None);
        }
        for _ in 0..64 {
            let before = (self.at, self.part);
            match self.advance() {
                Ok(false) if before != (self.at, self.part) => continue,
                Ok(false) => return Ok(None),
                result => {
                    self.complete = true;
                    return Ok(Some(Completion {
                        ticket: self.ticket.unwrap(),
                        result: result.map(|_| ()).map_err(|_| crate::Error::Engine),
                        busy_ns: 0,
                    }));
                }
            }
        }
        Ok(None)
    }
}
/// Completed original bootstrap, retaining all actual hardware and scratch.
/// It gives no model Ready or Version grant and does not release the GSP ring.
pub struct Booted<'a, H: Hardware> {
    preemption: super::preemption::Trace,
    identities: super::identity::Trace,
    scheduling: super::schedule::Trace,
    posting: Option<super::posting::Posting>,
    cache: Option<((u64, u32, bool, bool), bool, Option<Error>)>,
    compute: Option<super::topology::Compute>,
    hardware: H,
    program: Program<'a>,
    tx: &'a mut [u8],
    rx: &'a mut [u8],
    copy: &'a mut [u8],
    ring: u64,
    next_sequence: u32,
}
impl<'a, H: Hardware> Booted<'a, H> {
    /// Exact geometry from the already acknowledged static-GR control, if present.
    pub fn compute(&self) -> Result<super::topology::Compute> {
        self.compute.ok_or(Error::Missing)
    }

    /// The original channel order/roles and live acknowledged compute modes.
    /// An absent mode stays fence-only; no RPC is issued by reading this table.
    /// ModelOS's own schedule replaces the order's levels once all its
    /// replies are in (`replace_schedule`).
    pub fn runlists(&self) -> crate::gpu::runlist::Runlists {
        let order = crate::gpu::runlist::Runlists::of(
            self.program.contexts.iter().map(Context::role),
        );
        self.levels().unwrap_or(order).with_preemption(|at| {
            self.program
                .contexts
                .get(at)
                .and_then(|c| self.preemption.mode(c.channel()))
        })
    }

    /// Same native context's actual accepted allocation and live success reply.
    /// This observes identity/flags, not model initialization or a clear fence.
    pub fn channel_allocation(&self, index: usize) -> Option<super::identity::Allocation> {
        self.identities.get(index)
    }
    /// Live acknowledged private domain that matched the original expectation.
    pub fn domain(&self) -> Domain {
        self.program.domain
    }
    /// Original placement, checked by the retained hardware's actual capacity.
    pub fn owner(&self) -> Owner {
        self.program.owner
    }
    /// Same tape's actual native contexts, for subsequent exact resource handoff.
    pub fn contexts(&self) -> &[Context] {
        &self.program.contexts
    }
    /// The next sequence after actually posted original RPCs, for this GSP owner.
    pub fn next_sequence(&self) -> u32 {
        self.next_sequence
    }
    /// Disable device preemption by requesting WFI in the original RM controls.
    /// Once accepted, the retained initial schedule ignores later policy edits.
    /// runlists() continues reporting only actually acknowledged modes.
    pub fn post_initial_schedule(&mut self, preemption: bool) -> Result<bool> {
        let mut lists = self.runlists();
        if !preemption {
            lists = lists.with_preemption(|_| Some(crate::gpu::runlist::Preemption::Fence));
        }
        self.post_schedule(&lists)
    }
    /// Advance the initial schedule on the SAME live GSP queue. The first call
    /// freezes all controls using acknowledged allocation handles; later calls
    /// retain that plan through Busy, accepted posts and actual replies. Each
    /// call performs at most one post or receive. Completion is idempotent.
    pub fn post_schedule(&mut self, lists: &crate::gpu::runlist::Runlists) -> Result<bool> {
        if self.cache.is_some() { return Ok(false); }
        if self.ring == 0 {
            return Err(Error::Missing);
        }
        if self.posting.is_none() {
            self.posting = Some(self.prepare_schedule(lists)?);
        }
        let result = self.poll_schedule();
        if let Err(error) = result {
            self.posting.as_mut().unwrap().failed = Some(error);
        }
        result
    }
    fn prepare_schedule(
        &self,
        lists: &crate::gpu::runlist::Runlists,
    ) -> Result<super::posting::Posting> {
        let handles = self.scheduling.handles();
        super::posting::Posting::prepare(
            lists,
            handles.client().ok_or(Error::Missing)?,
            |at| handles.channel(at),
            |at| handles.group(at),
            handles.subdevice().ok_or(Error::Missing)?,
            self.next_sequence,
        )
    }
    /// ModelOS's own schedule (`engine::policy::schedule::Table::choose`) replaces
    /// one whose controls all have their replies: the same
    /// `Runlists::controls` encoding, posted by `post_schedule` on the same
    /// queue at the next sequence. A plan equal to the held one posts
    /// nothing; a schedule still in flight finishes first, and a refused one
    /// stays refused. `schedule_ready` stays true throughout, since the GSP
    /// handoff happened with the first schedule.
    pub fn replace_schedule(&mut self, lists: &crate::gpu::runlist::Runlists) -> Result<bool> {
        if self.cache.is_some() { return Ok(false); }
        let posting = self.posting.as_ref().ok_or(Error::Missing)?;
        if posting.complete() && posting.plan != *lists {
            let held = self.levels().unwrap_or(posting.plan);
            let mut next = self.prepare_schedule(lists)?;
            next.settled = Some(held);
            self.posting = Some(next);
        }
        self.post_schedule(lists)
    }
    /// The levels of ModelOS's own schedule: the replacement once all its
    /// replies are in, else the schedule it replaces. None before one.
    fn levels(&self) -> Option<crate::gpu::runlist::Runlists> {
        let posting = self.posting.as_ref()?;
        if posting.complete() { Some(posting.plan) } else { posting.settled }
    }
    fn poll_schedule(&mut self) -> Result<bool> {
        let posting = self.posting.as_mut().ok_or(Error::Missing)?;
        if let Some(error) = posting.failed {
            return Err(error);
        }
        if posting.complete() {
            return Ok(true);
        }
        if posting.waiting {
            let Some(received) = self.hardware.gsp_receive(self.ring, self.rx)? else {
                return Ok(false);
            };
            let payload = self.rx.get(..received.bytes).ok_or(Error::Bounds)?;
            if posting.reply(received, payload)? {
                self.preemption.reply(payload);
            }
            return Ok(posting.complete());
        }
        let frame = Frame::encode(0x25, posting.payload(), self.tx)?;
        match self.hardware.gsp_post(self.ring, frame) {
            Err(Error::Busy) => return Ok(false),
            other => other?,
        }
        self.preemption.request(frame);
        self.next_sequence += 1; // prepare checked the entire range before publication.
        posting.waiting = true;
        Ok(false)
    }
    /// One cache operation on the original GSP queue. Its exact data/phase key
    /// prevents a different pending NVMe command from consuming this reply.
    /// The Move's previous GPU users have already fenced before this call.
    pub(crate) fn peer_fence(&mut self, key: (u64, u32, bool, bool)) -> Result<bool> {
        if self.cache.is_none() {
            if !self.posting.as_ref().is_some_and(|p| p.complete()) { return Ok(false); }
            self.next_sequence.checked_add(1).ok_or(Error::Bounds)?;
            let handles = self.scheduling.handles();
            unsafe { crate::gpu::rm::control_params(
                handles.client().ok_or(Error::Missing)?,
                handles.subdevice().ok_or(Error::Missing)?,
                crate::gpu::rm::Control::CacheFlush, self.next_sequence, 0, self.copy,
            )?; }
            self.cache = Some((key, false, None));
        }
        let (held, waiting, failed) = self.cache.unwrap();
        if let Some(error) = failed { return Err(error); }
        if held != key { return Ok(false); }
        let result = (|| {
            let bytes = crate::gpu::rm::CONTROL_HEAD + crate::gpu::rm::CACHE_FLUSH_BYTES;
            if !waiting {
                let frame = Frame::encode(0x25, &self.copy[..bytes], self.tx)?;
                match self.hardware.gsp_post(self.ring, frame) {
                    Err(Error::Busy) => return Ok(false),
                    other => other?,
                }
                self.next_sequence += 1;
                self.cache.as_mut().unwrap().1 = true;
                return Ok(false);
            }
            let Some(received) = self.hardware.gsp_receive(self.ring, self.rx)? else { return Ok(false); };
            let p = self.rx.get(..received.bytes).ok_or(Error::Bounds)?;
            if received.kind != 0x25 { return Ok(false); }
            if p.len() < 28 { return Err(Error::Invalid); }
            if word(p, 12) != crate::gpu::rm::FUNCTION_RM_CONTROL || word(p, 24) != word(self.copy, 24) {
                return Ok(false);
            }
            if p.len() != bytes || word(p, 0) != word(self.copy, 0)
                || word(p, 4) != word(self.copy, 4) || word(p, 8) as usize != bytes
                || word(p, 16) != 0 || word(p, 20) != 0 || word(p, 44) != 0
                || p[32..44] != self.copy[32..44] || p[48..bytes] != self.copy[48..bytes] {
                return Err(Error::Invalid);
            }
            Ok(true)
        })();
        match result {
            Ok(true) => self.cache = None,
            Err(error) => self.cache.as_mut().unwrap().2 = Some(error),
            _ => {}
        }
        result
    }
    /// All initial controls have their actual successful replies collected.
    /// This is GSP handoff readiness, not a model initialization grant.
    pub fn schedule_ready(&self) -> bool {
        self.posting
            .as_ref()
            .is_some_and(|p| p.complete() || p.settled.is_some())
    }
    /// Transfer all original owners for subsequent channel/Image activation.
    /// A concrete Hardware owner still enforces its own reset/drain obligations.
    pub fn into_parts(self) -> (H, &'a mut [u8], &'a mut [u8], &'a mut [u8]) {
        (self.hardware, self.tx, self.rx, self.copy)
    }
}

#[cfg(test)]
#[path = "execution_schedule_tests.rs"]
mod schedule_tests;
/// What a replacement image needs to resume this bootstrap's queue and channels.
#[path = "resume.rs"]
mod resume;
pub use resume::{Cursor, GpuResume};
impl<'a> Booted<'a, super::ports::Mapped<'a>> {
    /// Keep the same BAR/GSP/RAM ownership and single invalidation sequence.
    /// Repeated/uncertain/busy handoff refuses without granting another owner.
    pub fn take_mmu(
        &mut self,
    ) -> Result<
        crate::gpu::page_tables::mmu::Mmu<'a, super::ports::ArenaRam<'a>, super::ports::Shared<'a>>,
    > {
        use super::ports::{ArenaRam, Shared};
        let hardware = &mut self.hardware;
        if hardware.mmu_taken { return Err(Error::Busy) }
        let mmu = crate::gpu::page_tables::mmu::Mmu::inherit_ports(Shared(hardware.bar), ArenaRam(hardware.ram))
            .map_err(|(e, _, _)| match e {
                crate::memory::Error::Busy => Error::Busy,
                _ => Error::Invalid,
            })?;
        hardware.mmu_taken = true;
        Ok(mmu)
    }
}
