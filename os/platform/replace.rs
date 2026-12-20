// SPDX-License-Identifier: MIT
//! Warm entry consumes a trusted, statically linked ModelOS vmlinux. The
//! predecessor keeps its text, direct map and stack until startup_64 takes
//! over in a disjoint RAM Object. No ELF address is a write destination.
use crate::{
    memory::{CoherentRam, Kind, MemoryRegion},
    Error, Result,
};
use object::{elf, read::elf::FileHeader, LittleEndian as Le};

const HUGE: u64 = 2 << 20;
const LINK: u64 = 0xffff_ffff_8000_0000;
const PAGE: u64 = 4096;
// The role maps 512 huge pages at LINK. Its relocated span can straddle a GiB.
// The boot page may add one of each. Include the top level itself.
const TABLES: u64 = 1 + 3 + 4;
type Header = elf::FileHeader64<Le>;
type Segment = elf::ProgramHeader64<Le>;

/// The only accepted layout is a static role linked at LINK + physical.
/// startup_64 is position independent until it installs its own mappings.
/// Linux links may name its physical alias in e_entry.
fn layout(bytes: &[u8]) -> Result<(&[Segment], u64, u64, u64)> {
    let header = Header::parse(bytes).map_err(|_| Error::Invalid)?;
    if !header.is_little_endian() || header.e_type.get(Le) != elf::ET_EXEC
        || header.e_machine.get(Le) != elf::EM_X86_64
        || header.e_version.get(Le) != elf::EV_CURRENT as u32
        || header.e_ehsize.get(Le) as usize != size_of::<Header>()
        || header.e_phoff.get(Le) < size_of::<Header>() as u64
        || header.e_phnum.get(Le) > 64
    {
        return Err(Error::Invalid);
    }
    let ph = header.program_headers(Le, bytes).map_err(|_| Error::Invalid)?;
    let linked = header.e_entry.get(Le);
    let entry = linked.checked_sub(LINK).unwrap_or(linked);
    let (mut first, mut end, mut executable) = (None, 0, false);
    for s in ph {
        match s.p_type.get(Le) {
            elf::PT_INTERP | elf::PT_DYNAMIC => return Err(Error::Invalid),
            elf::PT_LOAD => {}
            _ => continue,
        }
        let (address, file, memory) = (s.p_paddr.get(Le), s.p_filesz.get(Le), s.p_memsz.get(Le));
        let offset = s.p_offset.get(Le);
        let alignment = s.p_align.get(Le).max(1);
        // Linux's separate non-executable per-CPU template may have VMA
        // zero. Its load address still participates in the physical layout.
        let template = s.p_vaddr.get(Le) == 0 && s.p_flags.get(Le) & elf::PF_X == 0;
        if memory == 0 || file > memory || address < end
            || !alignment.is_power_of_two() || alignment > HUGE
            || s.p_vaddr.get(Le) % alignment != offset % alignment
            || (!template && LINK.checked_add(address) != Some(s.p_vaddr.get(Le)))
            || offset.checked_add(file).is_none_or(|last| last > bytes.len() as u64)
        {
            return Err(Error::Invalid);
        }
        end = address.checked_add(memory).filter(|&n| n <= 1 << 30).ok_or(Error::Invalid)?;
        first.get_or_insert(address & !(HUGE - 1));
        executable |= s.p_flags.get(Le) & elf::PF_X != 0 && (address..address + file).contains(&entry);
    }
    let base = first.filter(|_| executable).ok_or(Error::Invalid)?;
    Ok((ph, base, end - base, entry - base))
}

/// A fully copied successor with a private transition root. Its RAM is pinned
/// until cancellation or the new kernel's early memory admission.
#[must_use]
pub struct Image {
    ram: MemoryRegion<CoherentRam>,
    root: u64,
    entry: u64,
}

impl Image {
    /// Validate *all* program headers before charging RAM or copying a byte.
    /// # Safety
    /// The serving owner alone may stage. The complete ELF must be immutable
    /// throughout this call and outside the allocator's free pool.
    pub unsafe fn stage(elf: &[u8]) -> Result<Self> {
        let (ph, base, span, offset) = layout(elf)?;
        let size = span.next_multiple_of(PAGE);
        let ram = MemoryRegion::allocate(Kind::Program, size + TABLES * PAGE, HUGE)?;
        let root = ram.address() + size;
        // The AP trampoline loads role_pml4 into CR3 from EAX before
        // entering long mode. Refuse a high placement before draining.
        #[cfg(target_os = "none")]
        if root + TABLES * PAGE > 1u64 << 32 {
            ram.retire().map_err(|(error, _)| error)?;
            return Err(Error::Capacity);
        }
        core::ptr::write_bytes(ram.pointer(), 0, ram.bytes() as usize);
        let entry = ram.address() + offset;
        for s in ph.iter().filter(|s| s.p_type.get(Le) == elf::PT_LOAD) {
            core::ptr::copy_nonoverlapping(
                elf.as_ptr().add(s.p_offset.get(Le) as usize),
                ram.pointer().add((s.p_paddr.get(Le) - base) as usize),
                s.p_filesz.get(Le) as usize,
            );
        }
        Ok(Self { ram, root, entry })
    }

    /// Cancel a staged update before transferring control.
    /// # Safety
    /// Only the allocating owner, before any other core or device uses the image.
    pub unsafe fn retire(self) -> Result<()> {
        self.ram.retire().map_err(|(error, _)| error.into())
    }

    /// Switch roots with no stack accesses, then enter the physical alias of
    /// startup_64. Both %rsi (Linux protocol) and %rdi carry the zero page.
    /// # Safety
    /// Boot core only, APs stopped and DMA quiescent except for retained
    /// owners. Caller attests the candidate is trusted ModelOS boot code.
    /// The aligned physical boot page must be retained and direct mapped.
    pub unsafe fn enter(self, boot_params: u64) -> ! {
        use super::entry::zero_page::DIRECT;
        let table = |address: u64| (DIRECT + address) as *mut u64;
        let cr3: u64;
        core::arch::asm!("mov {}, cr3", out(reg) cr3, options(nostack, preserves_flags));
        // Preserve just the old high mappings for this instruction stream and
        // the direct map. Build independent, executable 2 MiB low aliases.
        core::ptr::copy_nonoverlapping(
            table(cr3 & 0x000f_ffff_ffff_f000).add(256), table(self.root).add(256), 256,
        );
        let mut next = self.root + PAGE;
        for physical in (self.ram.address()..self.root).step_by(HUGE as usize)
            .chain(core::iter::once(boot_params & !(HUGE - 1)))
        {
            let mut page = table(self.root);
            for shift in [39, 30] {
                let slot = page.add(((physical >> shift) & 511) as usize);
                if *slot == 0 {
                    *slot = next | 3;
                    next += PAGE;
                }
                page = table(*slot & !(PAGE - 1));
            }
            *page.add(((physical >> 21) & 511) as usize) = physical | 0x83;
        }
        // Flush stale global translations as well as ordinary translations.
        core::arch::asm!(
            "cli", "cld", "mov rax, cr4", "and rax, -129", "mov cr4, rax",
            "mov cr3, r8", "jmp r9",
            in("r8") self.root, in("r9") self.entry, in("rsi") boot_params, in("rdi") boot_params,
            options(noreturn, nostack)
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reject_malformed_loads_before_staging_and_allow_cancellation() {
        let _pool = crate::platform::objects::HostPool::new(8 << 20);
        let mut elf = [0u8; 256];
        elf[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
        for (at, n) in [(16, 2u64 | (62 << 16) | (1 << 32)), (24, 0x200000),
            (32, 64), (52, 64 | (56 << 16) | (2 << 32)), (64, 1 | (5 << 32)),
            (72, 192), (80, 0xffffffff80200000), (88, 0x200000), (96, 16), (104, 64),
            (120, 1 | (6 << 32)), (128, 224), (136, 0xffffffff80200040),
            (144, 0x200040), (152, 8), (160, 64)] {
            elf[at..at + 8].copy_from_slice(&n.to_le_bytes());
        }
        elf[192] = 42;
        let free = || unsafe { crate::platform::objects::free_bytes() };
        let before = free();
        for (at, value) in [(5, 2), (18, 3), (24, 16), (68, 4), (72, 255),
            (88, 255), (96, 65), (163, 64), (111, 255), (136, 32), (144, 32)] {
            let mut bad = elf;
            bad[at] = value;
            assert!(matches!(unsafe { Image::stage(&bad) }, Err(Error::Invalid)), "{at}");
            assert_eq!(free(), before);
        }
        let mut overlap = elf;
        overlap[136..144].fill(0); // VMA-zero per-CPU template
        overlap[144] = 32;
        assert!(unsafe { Image::stage(&overlap) }.is_err());
        let image = unsafe { Image::stage(&elf).unwrap() };
        let loaded = unsafe { core::slice::from_raw_parts(image.ram.pointer(), 128) };
        assert_eq!(loaded[0], 42);
        assert!(loaded[1..].iter().all(|&x| x == 0));
        unsafe { image.retire().unwrap() };
        assert_eq!(free(), before);
    }
}
