// SPDX-License-Identifier: MIT
//! Consume the existing producer's NativeContext v2 (288-byte) ABI. Parsing
//! is metadata only; actual bootstrap execution/idle/MMU fences remain an
//! explicit unsafe provider boundary. `execution` advances the original boot
//! operations through the existing Engine Step; it has no owner loop.
use super::{
    channel::{Aliases, Channel, Pending},
    gsp, Error, Result,
};
use crate::{
    memory::{Lease, ObjectMemory},
    resources::{ObjectId, Range},
};
use super::channel::Engine;
use core::{cell::UnsafeCell, ptr};
use self::{execution::Cursor, ports::Bar};
const PAGE: u64 = 4096;
/// Checked immutable producer metadata. Copying it retains no RAM/BAR owner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Context {
    words: [u64; 36],
}
/// Decode a record of exactly `N` little-endian words.
pub(crate) fn le_words<const N: usize>(bytes: &[u8]) -> Result<[u64; N]> {
    if bytes.len() != N * 8 {
        return Err(Error::Invalid);
    }
    let mut words = [0; N];
    for (w, b) in words.iter_mut().zip(bytes.chunks_exact(8)) {
        *w = u64::from_le_bytes(b.try_into().unwrap());
    }
    Ok(words)
}
impl Context {
    /// Decode exactly the SAME original little-endian record42/boot op30.
    /// Success does not grant allocation, mapping, channel-idle or Ready proof.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let c = Self { words: le_words(bytes)? };
        let w = &c.words;
        if w[0] != 2
            || w[1..6].iter().any(|n| *n == 0 || *n > u32::MAX as u64)
            || !matches!(w[6], 0 | 0xcec0)
            || w[7] == 0
            || w[7] >= u32::MAX as u64
            || w[8] == 0
            || w[8] & 4095 != 0
            || w[9] != 65536
            || w[8].checked_add(w[9] + 4096).is_none_or(|n| n > 1 << 40)
            || w[26] != 0
            || w[27] != 1024
            || w[28] != 8192
            || w[30] != 4096
            || w[31] == 0
            || w[31] & 4095 != 0
            || w[31].checked_add(PAGE).is_none()
            || w[32] == 0
            || w[32] & 4095 != 0
            || w[33] != 65536
            || w[32].checked_add(w[33]).is_none()
            || w[34] != 0xcab5
            || w[35] == 0
            || w[35] > u32::MAX as u64
        {
            return Err(Error::Invalid);
        }
        Ok(c)
    }
    /// Actual RM resource identity, NOT an OS runlist channel index.
    pub fn channel(&self) -> u32 {
        self.words[5] as u32
    }
    /// Actual engine class from the producer, never inferred by position.
    pub fn role(&self) -> Engine {
        if self.words[6] == 0 {
            Engine::Copy
        } else {
            Engine::Compute
        }
    }
    /// Actual hardware FIFO capacity from this same validated context record.
    /// This sizes CPU transport metadata, never model/request storage.
    pub fn fifo_entries(&self) -> usize {
        self.words[27] as usize
    }
    /// Actual original doorbell resource range; not a CPU pointer or peer bus.
    pub fn doorbell(&self) -> Range {
        Range {
            address: self.words[32],
            bytes: self.words[33],
        }
    }
    /// GPU virtual queue arena, whose physical pages stay separately owned.
    pub fn arena(&self) -> Range {
        Range {
            address: self.words[8],
            bytes: self.words[9],
        }
    }
    /// Handoff onto the EXISTING Channel transport; retain its physical pins,
    /// CPU views, doorbell and charged pending metadata in the returned lifetime.
    /// # Safety
    /// Full GPU bootstrap and prior GPU/firmware work ACTUALLY fenced. These
    /// are the same producer's exact exclusive RAM/BAR mappings in this GPU
    /// context, with real CPU coherence/MMU visibility; no other submitter or
    /// resource writer exists until final Channel/Device drainage or reset.
    /// A zero USERD cursor or parsed record cannot prove this precondition.
    /// `at` is `Cursor::FRESH` after bootstrap, or the cursor a predecessor
    /// recorded for this context; its release word lies in `ram`.
    /// The pending slice is the exact alias of its accompanying retained pin.
    /// FIFO's first two pages have one real contiguous CPU alias, not merely
    /// adjacent integers. None of the returned lifetime's resources may move.
    pub unsafe fn inherit<'a>(
        &self,
        ram: &[Ram<'a>],
        doorbell: Bar<'a>,
        pending: (&'a Lease, &'a mut [Pending]),
        at: Cursor,
    ) -> core::result::Result<Channel<'a>, (Error, Bar<'a>, (&'a Lease, &'a mut [Pending]))> {
        self.inherit_checked(ram, doorbell, pending, at, false)
    }
    // Only the drained registry may carry a nonzero put past retirement of
    // its release words. Never reinterpret such a cursor as a fresh channel.
    pub(in crate::gpu) unsafe fn check_drained(&self, ram: &[Ram<'_>], at: Cursor) -> Result<()> {
        if at.release_pa != 0 || at.release_value != 0 || at.put as usize >= self.fifo_entries() {
            return Err(Error::Invalid);
        }
        let pa = self.words[12];
        let r = ram.iter().find(|r| r.physical.contains(pa, PAGE)).ok_or(Error::Missing)?;
        let userd = r.cpu.as_ptr().cast::<u8>().add((pa - r.physical.address) as usize);
        if pa & 4095 != 0 || !userd.cast::<u32>().is_aligned()
            || ptr::read_volatile(userd.add(0x8c).cast::<u32>()) != at.put
        {
            return Err(Error::Invalid);
        }
        Ok(())
    }
    pub(in crate::gpu) unsafe fn inherit_checked<'a>(
        &self, ram: &[Ram<'a>], doorbell: Bar<'a>,
        pending: (&'a Lease, &'a mut [Pending]), at: Cursor, drained: bool,
    ) -> core::result::Result<Channel<'a>, (Error, Bar<'a>, (&'a Lease, &'a mut [Pending]))> {
        let valid = (|| {
            if drained { self.check_drained(ram, at)?; }
            let cpu = |pa: u64, n: u64| -> Result<*mut u8> {
                let r = ram
                    .iter()
                    .find(|r| r.physical.contains(pa, n))
                    .ok_or(Error::Missing)?;
                Ok(r.cpu
                    .as_ptr()
                    .cast::<u8>()
                    .cast_mut()
                    .add((pa - r.physical.address) as usize))
            };
            if at.put as usize >= self.fifo_entries()
                || (!drained && at != Cursor::FRESH && (at.release_pa == 0 || at.release_pa & 3 != 0))
            {
                return Err(Error::Invalid);
            }
            let fifo = cpu(self.words[10], 8192)?.cast::<u64>();
            let userd = cpu(self.words[12], PAGE)?.cast::<u32>();
            let bell = doorbell
                .cpu
                .as_ptr()
                .cast::<u8>()
                .cast_mut()
                .add((self.words[32] - doorbell.physical.address) as usize)
                .cast::<u32>();
            // Bootstrap leaves put at 0. A resumed context continues at its
            // recorded put once the release of the Op before it reads back.
            if ptr::read_volatile(userd.add(0x8c / 4)) != at.put
                || (!drained && at != Cursor::FRESH
                    && ptr::read_volatile(cpu(at.release_pa, 4)?.cast::<u32>()) != at.release_value)
            {
                return Err(Error::Busy);
            }
            Ok(Aliases {
                fifo,
                entries: self.words[27] as u32,
                userd,
                userd_bytes: PAGE as usize,
                doorbell: bell,
                doorbell_bytes: self.words[33] as usize,
                token: self.words[7] as u32,
            })
        })();
        let aliases = match valid {
            Ok(a) => a,
            Err(e) => return Err((e, doorbell, pending)),
        };
        match Channel::inherit_engine(
            aliases,
            core::slice::from_raw_parts_mut(
                pending.1.as_mut_ptr(),
                pending.1.len(),
            ),
            self.role(),
        ) {
            Ok(c) => Ok(c),
            Err(e) => Err((e, doorbell, pending)),
        }
    }
}
/// One original Memory pin and its exact coherent CPU RAM alias. The immutable
/// borrow prevents returning that pin while an inherited Channel still lives.
pub struct Ram<'a> {
    _lease: &'a Lease,
    physical: Range,
    cpu: &'a [UnsafeCell<u8>],
}
impl<'a> Ram<'a> {
    /// # Safety
    /// memory is the SAME table that issued lease. cpu is its EXACT coherent
    /// CPU alias after actual mapping/init fences, retained/exclusive through
    /// every accepted reader or reset. Object offsets are physical RAM here.
    pub unsafe fn after_mapping<const O: usize, const R: usize>(
        memory: &ObjectMemory<O, R>,
        lease: &'a Lease,
        cpu: &'a [UnsafeCell<u8>],
    ) -> Result<Self> {
        let object = memory.get(lease.object()).map_err(|_| Error::Invalid)?;
        Ok(Self {
            _lease: lease,
            physical: Range {
                address: object.location.address,
                bytes: object.bytes,
            },
            cpu,
        })
    }
    pub(crate) fn physical(&self) -> Range {
        self.physical
    }
    pub(crate) fn read_bytes(&self, offset: usize, out: &mut [u8]) -> Result<()> {
        let source = self
            .cpu
            .get(offset..offset.checked_add(out.len()).ok_or(Error::Bounds)?)
            .ok_or(Error::Bounds)?;
        for (dst, src) in out.iter_mut().zip(source) {
            *dst = unsafe { ptr::read_volatile(src.get()) };
        }
        Ok(())
    }
    pub(crate) fn write_bytes(&self, offset: usize, bytes: &[u8]) -> Result<()> {
        let target = self
            .cpu
            .get(offset..offset.checked_add(bytes.len()).ok_or(Error::Bounds)?)
            .ok_or(Error::Bounds)?;
        for (dst, src) in target.iter().zip(bytes) {
            unsafe {
                ptr::write_volatile(dst.get(), *src);
            }
        }
        Ok(())
    }
    pub(crate) fn flush_bytes(&self, offset: usize, bytes: usize) -> Result<()> {
        let end = offset + bytes;
        #[cfg(target_arch = "x86_64")]
        {
            let start = self.cpu.as_ptr() as usize + offset;
            let stop = self.cpu.as_ptr() as usize + end;
            for at in (start & !63..stop).step_by(64) {
                unsafe {
                    core::arch::x86_64::_mm_clflush(at as *const u8);
                }
            }
            core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
            Ok(())
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = end;
            Err(Error::Unsupported)
        }
    }
    /// The same parent Object, not an address-derived ID.
    pub fn object(&self) -> ObjectId {
        self._lease.object()
    }
}
fn record(bytes: &[u8], offset: usize) -> Result<(u32, u64, u64, &[u8], usize)> {
    let rest = bytes.get(offset..).ok_or(Error::Bounds)?;
    let head = rest.get(..24).ok_or(Error::Bounds)?;
    let n = gsp::word(head, 4) as usize;
    let payload = rest[24..].get(..n).ok_or(Error::Bounds)?;
    Ok((
        gsp::word(head, 0),
        gsp::wide(head, 8),
        gsp::wide(head, 16),
        payload,
        offset + 24 + n,
    ))
}
/// Actual-request/live-reply private VAS evidence.
pub mod domain;
/// Bounded original bootstrap execution on the existing Engine Step.
pub mod execution;

/// Retained actual RAM/BAR ports and the same live GSP ring.
pub mod ports;

/// Original hardware facts and actual PCI resource admission.
pub mod hardware;

/// Live acknowledged native channel INST descriptors.
pub mod identity;
mod posting;
mod preemption;
pub mod schedule;
/// Live acknowledged GPU compute geometry for original Program recipes.
pub mod topology;
