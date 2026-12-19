// SPDX-License-Identifier: MIT
//! The existing NVIDIA GSP MCTP ring: original framing, one retained Memory
//! pin and bounded post/receive. No RM, timer, allocator, replay or owner loop.
//! Bootstrap patches live clocks/output-only fields BEFORE using this transport.
//! ABI sources: NVIDIA message_queue_cpu.c and mctp_format.h in the pinned
//! nvidia-capture source, plus the admitted original native-capacity boot tape.
use super::{bootstrap::Ram, Error, Result};
use crate::platform::mmio::Registers;
use core::sync::atomic::{fence, Ordering};
/// Original firmware queue ABI, not a model/Request bound.
pub const PAGE: usize = 4096;
/// Slots in each original firmware direction.
pub const SLOTS: u32 = 63;
/// Complete shared ring, including the original producer control pages.
pub const RING_BYTES: usize = 0x81000;
const TX_BASE: usize = 0x2000;
const RX_BASE: usize = 0x42000;
const TX_HEAD: u64 = 0x110c00;
const TX_TAIL: u64 = 0x110c04;
const RX_HEAD: u64 = 0x110c80;
const RX_TAIL: u64 = 0x110c84;
const HEAD: usize = 24;
const MAGIC: u32 = 0x4d435450;
pub(crate) fn word(b: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(b[offset..offset + 4].try_into().unwrap())
}
pub(crate) fn wide(b: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(b[offset..offset + 8].try_into().unwrap())
}
fn wire_header(bytes: &[u8]) -> Result<(u8, usize, usize)> {
    if bytes.len() < HEAD
        || word(bytes, 0) != MAGIC
        || word(bytes, 8) & 15 != 1
        || (word(bytes, 12) >> 8) & 0xffff != 0x10de
        || word(bytes, 12) & 0xff != 0x7e
    {
        return Err(Error::Invalid);
    }
    let kind = (word(bytes, 12) >> 24) as u8;
    let payload = word(bytes, 16) as usize;
    let total = payload.checked_add(HEAD).ok_or(Error::Bounds)?;
    let slots = total.div_ceil(PAGE);
    if word(bytes, 4) as usize != total || slots == 0 || slots > SLOTS as usize {
        return Err(Error::Bounds);
    }
    Ok((kind, payload, slots))
}
/// Immutable correctly framed TX data. This does not imply that its RPC result
/// succeeded or that its live-clock/architecture payload was prepared.
#[derive(Clone, Copy)]
pub struct Frame<'a> {
    bytes: &'a [u8],
    kind: u8,
    payload: usize,
    slots: usize,
}
impl<'a> Frame<'a> {
    /// Validate an original complete padded MCTP frame, without changing it.
    pub fn parse(bytes: &'a [u8]) -> Result<Self> {
        let (kind, payload, slots) = wire_header(bytes)?;
        if bytes.len() != slots * PAGE {
            return Err(Error::Invalid);
        }
        Ok(Self {
            bytes,
            kind,
            payload,
            slots,
        })
    }
    /// Build the same original header around an ALREADY prepared payload.
    /// Checks size/type before changing private scratch. No RPC sequence or
    /// captured timestamp is chosen here; those belong to the live owner.
    pub fn encode(kind: u8, payload: &[u8], scratch: &'a mut [u8]) -> Result<Self> {
        let total = payload
            .len()
            .checked_add(HEAD)
            .filter(|n| *n <= u32::MAX as usize)
            .ok_or(Error::Bounds)?;
        let slots = total.div_ceil(PAGE);
        let bytes = slots.checked_mul(PAGE).ok_or(Error::Bounds)?;
        if !matches!(kind, 0x25 | 0x26) || slots > SLOTS as usize || bytes > scratch.len() {
            return Err(Error::Bounds);
        }
        let out = &mut scratch[..bytes];
        out.fill(0);
        for (i, value) in [
            MAGIC,
            total as u32,
            0xc0000001,
            (u32::from(kind) << 24) | 0x10de7e,
            payload.len() as u32,
            0,
        ]
        .into_iter()
        .enumerate()
        {
            out[i * 4..i * 4 + 4].copy_from_slice(&value.to_le_bytes());
        }
        out[HEAD..total].copy_from_slice(payload);
        Ok(Self { bytes: out, kind, payload: payload.len(), slots })
    }
    /// Original message type; unsolicited events are not silently filtered.
    pub fn kind(&self) -> u8 {
        self.kind
    }
    /// Original opaque payload; framing is not an RPC-result decoder.
    pub fn payload(&self) -> &[u8] {
        &self.bytes[HEAD..HEAD + self.payload]
    }
    /// Complete padded bytes actually published to the firmware ring.
    pub fn bytes(&self) -> &[u8] {
        self.bytes
    }
    /// Physical ring slots required by this frame.
    pub fn slots(&self) -> usize {
        self.slots
    }
}
/// One real DMA-received frame. The caller dispatches every event/reply itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Received {
    /// Original firmware message type, with no RPC/event filtering.
    pub kind: u8,
    /// Bytes copied into the caller's output, excluding MCTP header/padding.
    pub bytes: usize,
}
/// The same receive's already-read producer cursor and DMA header. Inspecting
/// this receipt never reads hardware again or acknowledges another slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReceiveObservation {
    pub head: u32,
    pub tail: u32,
    /// Absent when the counter was rejected before reading any DMA header.
    pub header: Option<[u32; 6]>,
}
/// Retains the original live ring and its non-Copy Memory pin. Cursor credit
/// is not GPU/model completion. An uncertain publication never frees/reuses it.
#[must_use = "Retain GSP ring/MMIO until firmware DMA actually quiesces or resets"]
pub struct Queue<'a, R> {
    ram: Ram<'a>,
    registers: R,
    offset: usize,
    tx: u32,
    rx: u32,
    receive_observation: Option<ReceiveObservation>,
}
impl<'a, R: Registers> Queue<'a, R> {
    /// Bind the actual initialized shared ring at its owned Object offset.
    /// # Safety
    /// The same GPU/GSP owns this exact initialized coherent ring, and queue
    /// base/control registers and actual MMU/cache visibility are ready. Cursors
    /// are the owner's CURRENT producer/consumer values. No other submitter or
    /// host ring writer exists. This does not start/replay bootstrap or prove
    /// any model/code initialization. Retain all resources through reset.
    pub unsafe fn after_ring_init(
        ram: Ram<'a>,
        mut registers: R,
        offset: usize,
        tx: u32,
        rx: u32,
    ) -> core::result::Result<Self, (Error, Ram<'a>, R)> {
        let valid = (|| {
            if offset & 4095 != 0
                || offset
                    .checked_add(RING_BYTES)
                    .is_none_or(|n| n as u64 > ram.physical().bytes)
            {
                return Err(Error::Bounds);
            }
            if registers.read32(TX_HEAD)? != tx || registers.read32(RX_TAIL)? != rx {
                return Err(Error::Busy);
            }
            if tx.wrapping_sub(registers.read32(TX_TAIL)?) > SLOTS
                || registers.read32(RX_HEAD)?.wrapping_sub(rx) > SLOTS
            {
                return Err(Error::Invalid);
            }
            Ok(())
        })();
        match valid {
            Ok(()) => Ok(Self {
                ram,
                registers,
                offset,
                tx,
                rx,
                receive_observation: None,
            }),
            Err(e) => Err((e, ram, registers)),
        }
    }
    /// The last host positions actually published by this queue.
    pub(super) fn positions(&self) -> (u32, u32) {
        (self.tx, self.rx)
    }
    /// Exact physical ring base in the SAME pinned RAM Object, never a CPU VA.
    pub fn physical(&self) -> u64 {
        self.ram.physical().address + self.offset as u64
    }
    /// Only actual firmware TX consumption returns ring credit. This is not
    /// an RPC success receipt. Busy/corrupt/wrap refusal changes no ring bytes.
    pub fn post(&mut self, frame: Frame<'_>) -> Result<()> {
        let consumed = self.registers.read32(TX_TAIL)?;
        let live = self.tx.wrapping_sub(consumed);
        if live > SLOTS {
            return Err(Error::Invalid);
        }
        if frame.slots as u32 > SLOTS - live {
            return Err(Error::Busy);
        }
        let next = self
            .tx
            .checked_add(frame.slots as u32)
            .ok_or(Error::Bounds)?;
        for (i, page) in frame.bytes.chunks_exact(PAGE).enumerate() {
            let slot = (self.tx + i as u32) % SLOTS;
            self.ram
                .write_bytes(self.offset + TX_BASE + slot as usize * PAGE, page)?;
        }
        fence(Ordering::Release);
        self.registers.write32(TX_HEAD, next)?;
        self.tx = next;
        Ok(())
    }
    /// One bounded receive from actual coherent DMA memory. Empty/incomplete
    /// frames return None; a short output or bad header never acknowledges a
    /// slot or changes output. No expected/captured reply bytes are accepted.
    pub fn receive(&mut self, out: &mut [u8]) -> Result<Option<Received>> {
        let head = self.registers.read32(RX_HEAD)?;
        let ready = head.wrapping_sub(self.rx);
        self.receive_observation = Some(ReceiveObservation {
            head,
            tail: self.rx,
            header: None,
        });
        // The BAR answers a register it cannot serve right now with a 0xbadf____
        // fault code. That is no cursor: the reply has not landed, ask again.
        if ready == 0 || head >> 16 == 0xbadf {
            return Ok(None);
        }
        if ready > SLOTS {
            return Err(Error::Invalid);
        }
        fence(Ordering::Acquire);
        let first = self.offset + RX_BASE + (self.rx % SLOTS) as usize * PAGE;
        let mut header = [0; HEAD];
        self.ram.read_bytes(first, &mut header)?;
        self.receive_observation.as_mut().unwrap().header =
            Some(core::array::from_fn(|i| word(&header, i * 4)));
        let (kind, bytes, slots) = wire_header(&header)?;
        if slots as u32 > ready {
            return Ok(None);
        }
        if out.len() < bytes {
            return Err(Error::Bounds);
        }
        let next = self.rx.checked_add(slots as u32).ok_or(Error::Bounds)?;
        let mut copied = 0;
        for i in 0..slots {
            let skip = if i == 0 { HEAD } else { 0 };
            let n = (bytes - copied).min(PAGE - skip);
            let slot = (self.rx + i as u32) % SLOTS;
            self.ram.read_bytes(
                self.offset + RX_BASE + slot as usize * PAGE + skip,
                &mut out[copied..copied + n],
            )?;
            copied += n;
        }
        // NVIDIA message_queue_cpu.c marks consumed DMA messages SEEN before
        // returning credit. A stale DMA kickoff must never become a fresh reply.
        self.ram.write_bytes(first, &0x5345454eu32.to_le_bytes())?;
        fence(Ordering::Release);
        self.registers.write32(RX_TAIL, next)?;
        self.rx = next;
        Ok(Some(Received { kind, bytes }))
    }
    /// Metadata from the last actual receive, retained for the reset owner.
    pub fn receive_observation(&self) -> Option<ReceiveObservation> {
        self.receive_observation
    }
}
