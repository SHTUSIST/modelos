// SPDX-License-Identifier: MIT
//! Channel INST descriptors from actual posted NV_CHANNEL_ALLOC_PARAMS and
//! matching live RM acknowledgements. This posts no additional control.
use crate::gpu::gsp::{wide, word};
use super::Context;
use crate::gpu::{fault::Binding, gsp::Frame, page_tables::Hardware, runlist::Runlists};
use crate::memory::{Error, Location, Result, Tier};
/// The existing channel allocation ABI: alloc/alloc_channel.h, eight
/// subdevices, instanceMem at 152 and flags at 20. ADDR_FBMEM is 2 in
/// g_mem_desc_nvoc.h; it is not the hardware aperture encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Allocation {
    pub(super) channel: u32,
    pub(super) flags: u32,
    pub(super) instance: u64,
    pub(super) bytes: u64,
    pub(super) address_space: u32,
}
impl Allocation {
    pub fn channel(self) -> u32 {
        self.channel
    }
    /// No SYS aperture/coherence is guessed from a CPU cache attribute.
    pub fn framebuffer_instance(self) -> Option<Location> {
        (self.address_space == 2).then_some(Location {
            tier: Tier::Vram,
            address: self.instance,
        })
    }
    /// Original accepted flags, not a model ordinal or a channel role guess.
    pub fn privileged_methods(self) -> bool {
        self.flags & (1 << 5) != 0 && self.flags & (1 << 22) == 0
    }
    fn pdb(self, hw: &mut impl Hardware) -> Result<Option<u64>> {
        self.framebuffer_instance().map(|instance| hw.read(Location {
            address: instance.address + 0x200,
            ..instance
        })).transpose()
    }
    fn matches_root(pdb: u64, root: Location) -> bool {
        let aperture_matches = match root.tier {
            Tier::Vram => pdb & 3 == 0,
            Tier::Ram => matches!(pdb & 3, 2 | 3),
            _ => false,
        };
        pdb & 0x000f_ffff_ffff_f000 == root.address && aperture_matches
    }
    /// Actual original INST/PDB address and aperture. A transfer needs the
    /// same private root, but does not require replayable-fault flags. This
    /// observes existing hardware; it neither maps nor attaches a context.
    pub fn shares_root(self, hw: &mut impl Hardware, root: Location) -> Result<bool> {
        Ok(self
            .pdb(hw)?
            .is_some_and(|pdb| Self::matches_root(pdb, root)))
    }
    /// Enable TEX/GCC fault replay before an idle compute channel is inherited.
    /// Primary and subcontext PDBs keep their actual root, aperture and format.
    /// # Safety
    /// Bootstrap has fenced; this acknowledged channel has no submitter yet.
    pub unsafe fn enable_replay(self, hw: &mut impl Hardware, root: Location) -> Result<Option<Binding>> {
        let Some(instance) = self.framebuffer_instance() else { return Ok(None) };
        let Some(pdb) = self.pdb(hw)? else { return Ok(None) };
        if !Self::matches_root(pdb, root) { return Ok(None); }
        let mut roots = 0;
        for offset in core::iter::once(0x200).chain((0..64).map(|i| 0x2a0 + 16 * i)) {
            if offset + 8 > self.bytes { break; }
            let at = Location { address: instance.address + offset, ..instance };
            let original = hw.read(at)?;
            if !Self::matches_root(original, root) { continue; }
            hw.write(at, original | 0x30)?;
            hw.flush()?;
            let observed = hw.read(at)?;
            crate::log::trace::positions(b"ROLE_GPU_PDB channel=", &[(b"", self.channel as u64),
                (b" instance=", self.instance), (b" offset=", offset), (b" before=", original),
                (b" pdb=", observed), (b" root=", root.address), (b" tier=", root.tier as u64)]);
            if observed != (original | 0x30) { return Err(Error::Uncertain); }
            roots += 1;
        }
        Ok(Some(Binding { version: 1, channel: self.channel as u64, instance: self.instance,
            bytes: self.bytes, aperture: 0, roots, owned: 1, reserved: 0 }))
    }
}
#[derive(Clone, Copy)]
struct Pending {
    index: usize,
    sequence: u32,
    allocation: Allocation,
}
#[derive(Default)]
pub(super) struct Trace {
    pending: Option<Pending>,
    pub(super) channels: [Option<Allocation>; Runlists::MAX],
}
impl Trace {
    /// Actual accepted request only. Typed declared parameters may extend
    /// past RM's logical 64-byte header into the submitted original pages.
    pub(super) fn request(&mut self, frame: Frame<'_>, contexts: &[Context]) {
        let p = &frame.bytes()[24..];
        if frame.payload().len() < 64 || word(p, 12) != 0x67 || word(p, 44) != 0xc96f {
            return;
        }
        let client = word(p, 32);
        let channel = word(p, 40);
        let Some(index) = (0..contexts.len().min(Runlists::MAX)).find(|&index| {
            contexts.get(index).is_some_and(|context| {
                context.channel() == channel && context.words[1] == client as u64
            })
        }) else {
            return;
        };
        self.channels[index] = None;
        self.pending = None;
        let declared = word(p, 52) as usize;
        if declared < 176 || declared > p.len() - 64 {
            return;
        }
        let params = &p[64..64 + declared];
        let instance = wide(params, 152);
        let bytes = wide(params, 160);
        if instance == 0
            || instance & 4095 != 0
            || bytes < 0x208
            || instance.checked_add(bytes).is_none_or(|end| end > 1 << 52)
        {
            return;
        }
        self.pending = Some(Pending {
            index,
            sequence: word(p, 24),
            allocation: Allocation {
                channel,
                flags: word(params, 20),
                instance,
                bytes,
                address_space: word(params, 168),
            },
        });
    }
    /// Same serialized ring and sequence as the accepted request. This records
    /// facts only; the existing Executor controls reply errors and progress.
    pub(super) fn reply(&mut self, p: &[u8]) {
        let Some(pending) = self.pending else { return };
        if p.len() < 32 || word(p, 12) != 0x67 || word(p, 24) != pending.sequence {
            return;
        }
        self.pending = None;
        if word(p, 16) == 0 && word(p, 20) == 0 {
            self.channels[pending.index] = Some(pending.allocation);
        }
    }
    pub(super) fn get(&self, index: usize) -> Option<Allocation> {
        self.channels.get(index).copied().flatten()
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::collections::BTreeMap;
    #[derive(Default)]
    struct Mmu {
        words: BTreeMap<(u32, u64), u64>,
        fail: bool,
        refuse_write: bool,
    }
    impl Hardware for Mmu {
        type Fence = ();
        fn read(&mut self, at: Location) -> Result<u64> {
            if self.fail {
                return Err(Error::Uncertain);
            }
            Ok(*self.words.get(&(at.tier as u32, at.address)).unwrap_or(&0))
        }
        fn write(&mut self, at: Location, value: u64) -> Result<()> {
            if !self.refuse_write { self.words.insert((at.tier as u32, at.address), value); }
            Ok(())
        }
        fn flush(&mut self) -> Result<()> { Ok(()) }
        fn invalidate(&mut self, _: Location) -> Result<()> {
            unreachable!()
        }
        fn completed(&mut self, _: &()) -> Result<bool> {
            unreachable!()
        }
    }
    fn allocation() -> Allocation {
        Allocation {
            channel: 12,
            flags: 1 << 5,
            instance: 0x4b0000,
            bytes: 4096,
            address_space: 2,
        }
    }
    #[test]
    fn idle_compute_replay_preserves_roots_and_enables_matching_subcontexts() {
        let allocation = allocation();
        assert!(allocation.privileged_methods());
        assert!(!Allocation { flags: (1 << 5) | (1 << 22), ..allocation }.privileged_methods());
        let root = Location { tier: Tier::Vram, address: 0x40000 };
        let mut hw = Mmu::default();
        for pdb in [0, root.address | 2, root.address + 4096] {
            hw.words.insert((Tier::Vram as u32, 0x4b0200), pdb);
            assert_eq!(unsafe { allocation.enable_replay(&mut hw, root) }, Ok(None));
            assert_eq!(hw.words[&(Tier::Vram as u32, 0x4b0200)], pdb);
        }
        for (tier, aperture) in [(Tier::Vram, 0), (Tier::Ram, 2), (Tier::Ram, 3)] {
            let root = Location { tier, ..root };
            for flags in [0, 0x30] {
                let pdb = root.address | 0x800 | aperture | flags;
                hw.words.insert((Tier::Vram as u32, 0x4b0200), pdb);
                hw.words.insert((Tier::Vram as u32, 0x4b02a0), pdb);
                hw.words.insert((Tier::Vram as u32, 0x4b02b0), 0x1234000);
                let binding = unsafe { allocation.enable_replay(&mut hw, root) }.unwrap().unwrap();
                assert_eq!((binding.channel, binding.instance, binding.roots), (12, 0x4b0000, 2));
                assert!(allocation.shares_root(&mut hw, root).unwrap());
                assert_eq!(hw.words[&(Tier::Vram as u32, 0x4b0200)], pdb | 0x30);
                assert_eq!(hw.words[&(Tier::Vram as u32, 0x4b02a0)], pdb | 0x30);
                assert_eq!(hw.words[&(Tier::Vram as u32, 0x4b02b0)], 0x1234000);
                let fault = crate::gpu::fault::Fault { instance: binding.instance,
                    info: 0xc0000082, ..Default::default() };
                assert_eq!(binding.accepts(&fault), Ok(()));
            }
        }
        hw.words.insert((Tier::Vram as u32, 0x4b0200), root.address);
        hw.refuse_write = true;
        assert_eq!(unsafe { allocation.enable_replay(&mut hw, root) }, Err(Error::Uncertain));
        hw.fail = true;
        assert_eq!(unsafe { allocation.enable_replay(&mut hw, root) }, Err(Error::Uncertain));
        assert_eq!(unsafe { Allocation { address_space: 1, ..allocation }.enable_replay(&mut hw, root) }, Ok(None));
    }
}
