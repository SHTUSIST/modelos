// SPDX-License-Identifier: MIT
//! Processor state the boot installs: the GDT and TSS, the IDT, the local
//! APIC, and bringing the application processors up and parking them.
//!
//! This is `role_core_init` and `role_start_aps` from the C envelope, written
//! here because the C is out of the tree. The order and the constants are the
//! ones the C used: the kernel's own segments and a 64-bit code segment, an
//! IDT whose every vector is the fault stub and whose wake/spurious vectors
//! are the assembly handlers, and APs woken one at a time by their INIT and
//! two SIPIs, each park in `role_ap_entry` until the boot releases it.
//!
//! Nothing here allocates, and nothing here is re-entrant: the booting core
//! runs it once, before the owner loop starts.

use crate::platform::envelope;
use core::sync::atomic::{AtomicU32, Ordering};

/// Cores this runtime will start. A bound, not a layout: `role_cpus` grows as
/// each AP answers.
pub const MAX_CPUS: usize = 32;
/// One 2 MiB AP stack per core, as the C had, so the AP's own frames and any
/// worker it runs have room without a heap.
const AP_STACK: usize = 512 * 1024;
/// One fault stack per core: 8 KiB is what the C reserved for an exception
/// frame and the print that follows it.
const FAULT_STACK: usize = 8 * 1024;
/// The AP trampoline is copied below 1 MiB and entered in real mode, so its
/// address is fixed by the CPU, not chosen here.
const TRAMPOLINE: u64 = 0x8000;
/// The SIPI handoff words, in the same page as the trampoline.
const HANDOFF_CR3: u64 = 0x8f00;
const HANDOFF_STACK: u64 = 0x8f08;
const HANDOFF_ENTRY: u64 = 0x8f10;
const HANDOFF_SLOT: u64 = 0x8f18;
/// The local APIC, reached through the direct map.
const LAPIC: u64 = 0xfee0_0000;
/// Its registers, by the offsets the C used.
const LAPIC_ID: u64 = 0x20;
const LAPIC_SPURIOUS: u64 = 0xf0;
const LAPIC_ICR_LOW: u64 = 0x300;
const LAPIC_ICR_HIGH: u64 = 0x310;
/// The direct map base; `role_va` in the C was this plus the physical address.
const DIRECT: u64 = 0xffff_8880_0000_0000;

/// The flat segments and the code segment the boot switches to. Indices are
/// the selectors: 8 kernel code, 16 kernel data, 24 the TSS, as the C used.
const KERNEL_CS: u16 = 8;
const KERNEL_DS: u16 = 16;
const TSS_SELECTOR: u16 = 24;

/// A 64-bit task state segment, only for its IST stacks and its I/O map base.
#[repr(C, packed)]
struct Tss {
    reserved: u32,
    rsp: [u64; 3],
    reserved2: u64,
    ist: [u64; 7],
    reserved3: u64,
    reserved4: u16,
    iomap: u16,
}

/// One IDT gate: offset, selector, IST index, type/attributes.
#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Gate {
    low: u16,
    selector: u16,
    ist: u8,
    kind: u8,
    middle: u16,
    high: u32,
    zero: u32,
}

const GATE_EMPTY: Gate = Gate {
    low: 0,
    selector: 0,
    ist: 0,
    kind: 0,
    middle: 0,
    high: 0,
    zero: 0,
};

/// A descriptor-table register, as `lgdt`/`lidt` read it.
#[repr(C, packed)]
struct TableRegister {
    limit: u16,
    base: u64,
}

/// One core's GDT: null, kernel code, kernel data, TSS low, TSS high.
static mut GDT: [[u64; 5]; MAX_CPUS] = [[0; 5]; MAX_CPUS];
static mut TSS: [Tss; MAX_CPUS] = [const {
    Tss {
        reserved: 0,
        rsp: [0; 3],
        reserved2: 0,
        ist: [0; 7],
        reserved3: 0,
        reserved4: 0,
        iomap: 0,
    }
}; MAX_CPUS];
static mut FAULT_STACKS: [[u8; FAULT_STACK]; MAX_CPUS] = [[0; FAULT_STACK]; MAX_CPUS];
static mut AP_STACKS: [[u8; AP_STACK]; MAX_CPUS] = [[0; AP_STACK]; MAX_CPUS];
/// One table for the machine: every core loads the same IDT.
static mut IDT: [Gate; 256] = [GATE_EMPTY; 256];
/// The cores that have answered. One until an AP does.
pub static CPUS: AtomicU32 = AtomicU32::new(1);
// Count the two installed external-interrupt entries, including spurious
// deliveries. Exceptions are faults, not interrupts in this observation.
static INTERRUPTS: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
core::arch::global_asm!(
    ".pushsection .text",
    ".global role_counted_wake",
    "role_counted_wake:",
    "lock inc qword ptr [rip + {counter}]",
    "jmp {wake}",
    ".global role_counted_spurious",
    "role_counted_spurious:",
    "lock inc qword ptr [rip + {counter}]",
    "jmp {spurious}",
    ".popsection",
    counter = sym INTERRUPTS,
    wake = sym role_wake_isr,
    spurious = sym role_spurious_isr,
);
static CYCLE_MASK: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// Owner-core architectural unhalted cycles, not TSC elapsed ticks. A CPU
/// without the fixed cycle counter reports missing; host builds never read PMCs.
pub fn owner_cycles() -> Option<(u64, u64)> {
    #[cfg(all(feature = "kernel", target_os = "none"))]
    unsafe {
        let mask = CYCLE_MASK.load(Ordering::Relaxed);
        if mask != 0 {
            let (low, high): (u32, u32);
            core::arch::asm!("lfence", "rdpmc", "lfence", in("ecx") 0x4000_0001u32,
                out("eax") low, out("edx") high, options(nostack, preserves_flags));
            return Some((((high as u64) << 32 | low as u64) & mask, mask));
        }
    }
    None
}

/// Actual online execution contexts and delivered external interrupts. There
/// is no task scheduler: one permanent context runs on each acknowledged core.
pub fn execution_counts() -> (Option<u32>, Option<u64>) {
    if cfg!(all(feature = "kernel", target_os = "none")) {
        (Some(CPUS.load(Ordering::Acquire)), Some(INTERRUPTS.load(Ordering::Relaxed)))
    } else {
        (None, None)
    }
}
/// The AP slot that last reported itself up. One AP runs at a time.
static AP_ONLINE: AtomicU32 = AtomicU32::new(0);
/// Set once every AP is in high virtual code and the low alias is gone.
static RELEASED: AtomicU32 = AtomicU32::new(0);
/// Each AP's local APIC id, for the ICR writes that wake it.
static mut APIC_IDS: [u8; MAX_CPUS] = [0; MAX_CPUS];

extern "C" {
    /// The CPU's own pointer to the top-level page table, from `head.S`.
    static role_pml4: [u64; 512];
    /// The load delta `head.S` measured.
    /// The 16-bit trampoline and its end, from `head.S`.
    static role_ap_begin: u8;
    static role_ap_end: u8;
    /// The two assembly handlers the IDT names.
    fn role_wake_isr();
    fn role_spurious_isr();
    fn role_counted_wake();
    fn role_counted_spurious();
    fn role_fault_stubs();
}

unsafe fn apic_read(offset: u64) -> u32 {
    core::ptr::read_volatile((DIRECT + LAPIC + offset) as *const u32)
}

unsafe fn apic_write(offset: u64, value: u32) {
    core::ptr::write_volatile((DIRECT + LAPIC + offset) as *mut u32, value);
}

use super::envelope::physical;

/// Install one gate.
unsafe fn gate(number: usize, target: u64, ist: u8) {
    IDT[number] = Gate {
        low: target as u16,
        selector: KERNEL_CS,
        ist,
        // Present, DPL 0, 64-bit interrupt gate: 0x8e.
        kind: 0x8e,
        middle: (target >> 16) as u16,
        high: (target >> 32) as u32,
        zero: 0,
    };
}

/// `role_core_init`: the state every core needs before it can call Rust.
///
/// `slot` is the core's index in the GDT/TSS/stacks, zero for the boot core.
/// The boot core also builds the IDT, because the APs load the same one.
///
/// # Safety
/// Once per core, on that core, in ring 0 with interrupts off.
pub unsafe fn role_core_init(slot: u32) {
    let slot = slot as usize;
    let gdt = &mut GDT[slot];
    // Null: the CPU requires it.
    gdt[0] = 0;
    // 64-bit kernel code: present, DPL 0, code, long, 4 KiB granularity.
    gdt[1] = 0x00af_9a00_0000_ffff;
    // Data: present, DPL 0, writable, 4 KiB granularity.
    gdt[2] = 0x00cf_9200_0000_ffff;
    // The TSS: a 16-byte system segment across both entries.
    let tss = &mut TSS[slot];
    tss.ist[0] = (&raw mut FAULT_STACKS[slot] as *mut u8).add(FAULT_STACK) as u64;
    tss.iomap = core::mem::size_of::<Tss>() as u16;
    let base = tss as *mut Tss as u64;
    gdt[3] = 103 | ((base & 0xff_ffff) << 16) | (0x89u64 << 40) | ((base >> 24 & 0xff) << 56);
    gdt[4] = base >> 32;
    let register = TableRegister {
        limit: (core::mem::size_of_val(&*gdt) - 1) as u16,
        base: gdt.as_ptr() as u64,
    };
    core::arch::asm!("lgdt [{}]", in(reg) &register, options(nostack, preserves_flags));
    // Reload the segments through a far return, because `cs` cannot be
    // written any other way.
    // Intel syntax: push the target selector and return address, then a far
    // return, which is the only way `cs` can be loaded.
    // The two pushes below do write the stack, so this block must not claim
    // `nostack`; and the numeric label keeps the far return out of the named
    // label set that `deny(named_asm_labels)` forbids.
    core::arch::asm!(
        "lea rax, [rip + 2f]",
        "push {cs}",
        "push rax",
        "retfq",
        "2:",
        cs = in(reg) KERNEL_CS as u64,
        out("rax") _,
        options(preserves_flags),
    );
    core::arch::asm!(
        "mov ds, {ds:x}",
        "mov es, {ds:x}",
        "mov ss, {ds:x}",
        "ltr ax",
        ds = in(reg) KERNEL_DS,
        in("ax") TSS_SELECTOR,
        options(nostack, preserves_flags),
    );
    if slot == 0 {
        for vector in 0..256 {
            // The C gave every vector the general stub, then replaced the
            // first 32 with the vector-specific ones.
            gate(
                vector,
                role_fault_stubs as *const () as usize as u64 + 13 * 16,
                1,
            );
        }
        for vector in 0..32 {
            gate(
                vector,
                role_fault_stubs as *const () as usize as u64 + vector as u64 * 16,
                1,
            );
        }
        gate(0xf1, role_counted_wake as *const () as usize as u64, 0);
        gate(0xff, role_counted_spurious as *const () as usize as u64, 0);
        // Architectural fixed counter 1 counts unhalted core cycles. Enable
        // OS/user counting, with neither AnyThread nor overflow interrupts.
        #[cfg(all(feature = "kernel", target_os = "none"))]
        if core::arch::x86_64::__cpuid(0).eax >= 0xa {
            let pmu = core::arch::x86_64::__cpuid_count(0xa, 0);
            let width = (pmu.edx >> 5) & 0xff;
            if pmu.eax & 0xff >= 2 && pmu.edx & 0x1f >= 2 && (1..=64).contains(&width) {
                for (msr, value) in [(0x38du32, 0x30u64), (0x38f, 1 << 33)] {
                    core::arch::asm!("wrmsr", in("ecx") msr, in("eax") value as u32,
                        in("edx") (value >> 32) as u32, options(nostack, preserves_flags));
                }
                CYCLE_MASK.store(u64::MAX >> (64 - width), Ordering::Relaxed);
            }
        }
    }
    let idt = TableRegister {
        limit: (core::mem::size_of_val(&*core::ptr::addr_of!(IDT)) - 1) as u16,
        base: core::ptr::addr_of!(IDT) as u64,
    };
    core::arch::asm!("lidt [{}]", in(reg) &idt, options(nostack, preserves_flags));
    // Each fixed role core owns its FPU permanently. Enable YMM before any
    // production CPU Op; there is no task/FPU state to save or restore.
    crate::engine::enable_role_fpu().expect("CPU lacks the production AVX2 kernel ISA");
    // PAT slot 4 is write-combining, for the GPU's BAR1 aperture, which the
    // direct map reaches with that attribute.
    const PAT_MSR: u32 = 0x277;
    let mut low: u32;
    let mut high: u32;
    core::arch::asm!("rdmsr", in("ecx") PAT_MSR, out("eax") low, out("edx") high);
    high = (high & !0xff) | 1;
    core::arch::asm!("wrmsr", in("ecx") PAT_MSR, in("eax") low, in("edx") high);
    // The APIC is enabled on every core, with its spurious vector at 0xff and
    // the role's wake vector at 0xf1; the boot core owns the timer.
    apic_write(LAPIC_SPURIOUS, 0x1ff);
    apic_write(0x350, if slot != 0 { 0x1_0000 } else { 0x7_0000 });
    apic_write(0x360, 0x400);
    // The std serving component installs its own charged TLS after Memory
    // is available. Processor startup never aliases the linker template.
}

/// Calibrate on cold boot only. A successor uses the retained PIT reading.
///
/// # Safety
/// Once on the BSP in ring zero after RAM admission, with exclusive PIT access.
pub unsafe fn init_clock() {
    if envelope::ticks_per_second() == 0 { calibrate_tsc(); }
}

/// Establish the clock, then wake and park every other core.
///
/// # Safety
/// Once, on the boot core, after `role_core_init(0)`.
pub unsafe fn role_start_aps() {
    init_clock();
    let madt = match super::acpi::find(*b"APIC").filter(|table| table.len() >= 44) {
        Some(madt) => madt,
        None => {
            envelope::write_str(c"ROLE_NO_MADT\\n".as_ptr().cast());
            halt();
        }
    };
    // The trampoline runs in real mode below 1 MiB, so it is copied there.
    let begin = &role_ap_begin as *const u8;
    let bytes = (&role_ap_end as *const u8).offset_from(begin) as usize;
    let trampoline = (DIRECT + TRAMPOLINE) as *mut u8;
    core::ptr::copy_nonoverlapping(begin, trampoline, bytes);
    let bsp = (apic_read(LAPIC_ID) >> 24) as u8;
    // Slot zero belongs to the actual boot core, whose APIC ID need not be zero.
    APIC_IDS[0] = bsp;
    let mut at = 44usize;
    while at + 2 <= madt.len() {
        let entry = madt.as_ptr().add(at);
        let kind = core::ptr::read_volatile(entry);
        let length = core::ptr::read_volatile(entry.add(1)) as usize;
        if length < 2 || at + length > madt.len() {
            break;
        }
        if kind != 0 || length < 8 {
            at += length;
            continue;
        }
        let flags = core::ptr::read_unaligned(entry.add(4) as *const u32);
        let id = core::ptr::read_volatile(entry.add(3));
        let slot = CPUS.load(Ordering::Acquire);
        if flags & 1 != 0 && id != bsp && (slot as usize) < MAX_CPUS {
            APIC_IDS[slot as usize] = id;
            core::ptr::write_volatile(
                (DIRECT + HANDOFF_CR3) as *mut u64,
                physical(role_pml4.as_ptr().cast()),
            );
            let stack = &raw mut AP_STACKS[slot as usize] as *mut u8;
            core::ptr::write_volatile(
                (DIRECT + HANDOFF_STACK) as *mut u64,
                stack.add(AP_STACK) as u64,
            );
            core::ptr::write_volatile(
                (DIRECT + HANDOFF_ENTRY) as *mut u64,
                role_ap_entry as *const () as usize as u64,
            );
            core::ptr::write_volatile((DIRECT + HANDOFF_SLOT) as *mut u32, slot);
            core::arch::asm!("mfence", options(nostack, preserves_flags));
            // INIT, then two SIPIs: the sequence the CPU requires, and the
            // delays it asks for between them.
            send_ipi(id, 0xc500, u64::MAX).unwrap();
            delay_us(10_000);
            send_ipi(id, 0x8500, u64::MAX).unwrap();
            delay_us(200);
            send_ipi(id, 0x608, u64::MAX).unwrap();
            delay_us(200);
            let deadline = envelope::tsc() + envelope::ticks_per_second();
            while AP_ONLINE.load(Ordering::Acquire) != slot && envelope::tsc() < deadline {
                core::arch::asm!("pause", options(nomem, nostack, preserves_flags));
            }
            if AP_ONLINE.load(Ordering::Acquire) != slot {
                envelope::write_str(c"ROLE_AP_FAILED\\n".as_ptr().cast());
                halt();
            }
            CPUS.store(slot + 1, Ordering::Release);
            envelope::write_str(c"ROLE_AP parked slot=".as_ptr().cast());
            envelope::role_hex(slot as u64);
            envelope::write_str(c"\\n".as_ptr().cast());
        }
        at += length;
    }
    // Every AP runs high virtual code now, so the boot-only low alias goes.
    core::ptr::write_volatile(role_pml4.as_ptr() as *mut u64, 0);
    core::arch::asm!("mov {}, cr3", in(reg) physical(role_pml4.as_ptr().cast()),
        options(nostack, preserves_flags));
    RELEASED.store(1, Ordering::Release);
}

// A one-way transition. One denotes the BSP, then each AP adds itself
// once after leaving the worker loop with interrupts disabled.
static STOPPED: AtomicU32 = AtomicU32::new(0);

/// Put all application processors into wait-for-SIPI before the BSP
/// discards their stacks, code and translations. Do not restart work on
/// failure: some APs may have already stopped.
///
/// # Safety
/// Called once on the BSP after all CPU submissions and DMA are drained,
/// with interrupts disabled. No later cache rendezvous may use this topology.
pub unsafe fn stop_aps() -> crate::Result<()> {
    let hz = envelope::ticks_per_second();
    if hz == 0 || core_slot() != Some(0) { return Err(crate::Error::State); }
    let deadline = envelope::tsc().checked_add(hz).ok_or(crate::Error::State)?;
    let count = CPUS.load(Ordering::Acquire) as usize;
    if count == 1 { return Ok(()); }
    STOPPED.store(1, Ordering::Release);
    for i in 1..count {
        send_ipi(APIC_IDS[i], 0xf1, deadline)?;
    }
    while STOPPED.load(Ordering::Acquire) as usize != count {
        if envelope::tsc() >= deadline { return Err(crate::Error::Engine); }
        core::hint::spin_loop();
    }
    for i in 1..count {
        send_ipi(APIC_IDS[i], 0xc500, deadline)?;
    }
    delay_us(10_000);
    for i in 1..count {
        send_ipi(APIC_IDS[i], 0x8500, deadline)?;
    }
    while apic_read(LAPIC_ICR_LOW) & (1 << 12) != 0 {
        if envelope::tsc() >= deadline { return Err(crate::Error::Engine); }
        core::hint::spin_loop();
    }
    Ok(())
}

/// Send one ICR command to `id`, high half first.
unsafe fn send_ipi(id: u8, command: u32, deadline: u64) -> crate::resources::Result<()> {
    while apic_read(LAPIC_ICR_LOW) & (1 << 12) != 0 {
        if envelope::tsc() >= deadline {
            return Err(crate::resources::Error::Uncertain);
        }
        core::hint::spin_loop();
    }
    apic_write(LAPIC_ICR_HIGH, (id as u32) << 24);
    apic_write(LAPIC_ICR_LOW, command);
    Ok(())
}

/// Spin for a short, bounded time. The PIT and the TSC, not a timer.
unsafe fn delay_us(microseconds: u64) {
    let hz = envelope::ticks_per_second();
    let cycles = hz / 1_000_000 * microseconds;
    let start = envelope::tsc();
    while envelope::tsc() - start < cycles {
        core::arch::asm!("pause", options(nomem, nostack, preserves_flags));
    }
}

/// Measure the TSC once against PIT channel 2. The C's sequence: latch the
/// PIT for about 10 ms and count the TSC across it, then scale by 100.
unsafe fn calibrate_tsc() {
    fn outb(port: u16, value: u8) {
        // Safety: port I/O in ring 0.
        unsafe {
            core::arch::asm!("out dx, al", in("dx") port, in("al") value,
                options(nomem, nostack, preserves_flags))
        }
    }
    unsafe fn inb(port: u16) -> u8 {
        let value: u8;
        unsafe {
            core::arch::asm!("in al, dx", out("al") value, in("dx") port,
                options(nomem, nostack, preserves_flags))
        }
        value
    }
    // Gate 2 on, then a one-shot count that runs to zero.
    outb(0x61, (unsafe { inb(0x61) } & !2) | 1);
    outb(0x43, 0xb0);
    outb(0x42, 0x9b);
    outb(0x42, 0x2e);
    let start = envelope::tsc();
    // Bit 5 of port 0x61 clears when the count reaches zero: about 10 ms.
    while unsafe { inb(0x61) } & 32 == 0 {
        core::arch::asm!("pause", options(nomem, nostack, preserves_flags));
    }
    let elapsed = envelope::tsc() - start;
    envelope::set_ticks_per_second(elapsed * 100);
}

/// `role_ap_entry`: what an AP runs after the trampoline jumps to it. It
/// installs its own GDT/TSS/IDT, reports itself up, waits for the release,
/// then serves the cache/TLB rendezvous for the rest of the boot and sleeps
/// until one arrives.
///
/// # Safety
/// Entered by the trampoline with `slot` in `%edi`, on that AP, with the
/// boot core's page tables already loaded.
#[no_mangle]
pub unsafe extern "C" fn role_ap_entry(slot: u32) -> ! {
    role_core_init(slot);
    AP_ONLINE.store(slot, Ordering::Release);
    while RELEASED.load(Ordering::Acquire) == 0 {
        core::arch::asm!("pause", options(nomem, nostack, preserves_flags));
    }
    core::arch::asm!("mov {}, cr3", in(reg) physical(role_pml4.as_ptr().cast()),
        options(nostack, preserves_flags));
    while STOPPED.load(Ordering::Acquire) == 0 {
        ap_idle(slot);
    }
    core::arch::asm!("cli", options(nostack));
    STOPPED.fetch_add(1, Ordering::AcqRel);
    halt()
}

// The fence's own generation word: an AP acknowledges the generation it saw.
static CACHE_TLB: crate::platform::mmio::fence::Rendezvous<MAX_CPUS> =
    crate::platform::mmio::fence::Rendezvous::new();
unsafe fn local_cache_tlb() {
    core::sync::atomic::fence(Ordering::SeqCst);
    // Flush global as well as ordinary translations, as Linux __flush_tlb_all.
    let cr4: u64;
    core::arch::asm!("mov {}, cr4",out(reg)cr4,options(nostack,preserves_flags));
    if cr4 & (1 << 7) != 0 {
        core::arch::asm!("mov cr4, {}",in(reg)(cr4&!(1<<7)),options(nostack,preserves_flags));
        core::arch::asm!("mov cr4, {}",in(reg)cr4,options(nostack,preserves_flags));
    }
    core::arch::asm!("mov cr3, {}",in(reg)physical(role_pml4.as_ptr().cast()),options(nostack,preserves_flags));
    // Primary Linux cpa_flush_all orders all-TLB invalidation then WBINVD.
    core::arch::asm!("wbinvd", options(nostack, preserves_flags));
    core::sync::atomic::fence(Ordering::SeqCst);
}
/// This core's slot in the published topology, if it belongs to that topology.
/// Slot zero records the real BSP APIC ID; an unknown ID names no slot.
pub fn core_slot() -> Option<u32> {
    let count = CPUS.load(Ordering::Acquire) as usize;
    let id = (unsafe { apic_read(LAPIC_ID) } >> 24) as u8;
    // Startup writes each AP entry before publishing CPUS and releases APs
    // after initializing the BSP entry. No published entry changes afterward.
    let ids =
        unsafe { core::slice::from_raw_parts(core::ptr::addr_of!(APIC_IDS).cast::<u8>(), count) };
    core_slot_in(ids, id)
}

fn core_slot_in(ids: &[u8], id: u8) -> Option<u32> {
    ids.iter()
        .position(|stored| *stored == id)
        .map(|slot| slot as u32)
}

/// Serve this core's cache/TLB request, if one is pending; true when it did.
///
/// # Safety
/// Called on `slot` itself, with the rendezvous generation intact.
pub unsafe fn serve_cache_tlb(slot: u32) -> bool {
    let Some(request) = CACHE_TLB.pending(slot as usize) else {
        return false;
    };
    local_cache_tlb();
    CACHE_TLB.acknowledge(slot as usize, request);
    true
}
/// Actual synchronous privileged cache/TLB rendezvous after CPU PTE writes.
/// No model/device completion is inferred. Timeout leaves ownership uncertain.
/// # Safety
/// BSP only, topology fixed, affected aliases/users quiescent and no concurrent
/// mapper. Caller retains every published table even if an AP fails to reply.
pub unsafe fn cache_tlb_fence() -> crate::resources::Result<()> {
    use crate::resources::Error;
    let count = CPUS.load(Ordering::Acquire) as usize;
    let hz = envelope::ticks_per_second();
    let request = CACHE_TLB.begin(count);
    core::sync::atomic::fence(Ordering::SeqCst);
    local_cache_tlb();
    CACHE_TLB.acknowledge(0, request);
    let deadline = envelope::tsc().checked_add(hz).ok_or(Error::Uncertain)?;
    for i in 1..count {
        send_ipi(APIC_IDS[i], 0xf1, deadline)?;
    }
    while !CACHE_TLB.ready(count) {
        if envelope::tsc() >= deadline {
            return Err(Error::Uncertain);
        }
        core::hint::spin_loop();
    }
    Ok(())
}

/// Serve cache/TLB work and registered CPU rings. Idle workers wait on their
/// descriptor word; an unassigned AP waits on the next rendezvous request.
/// Both waits are bounded so publication and stop need no matching store.
unsafe fn ap_idle(slot: u32) {
    if serve_cache_tlb(slot) {
        return;
    }
    if crate::engine::cpu::dispatch::poll(slot) {
        return;
    }
    let request = CACHE_TLB.request.load(Ordering::Acquire);
    if CACHE_TLB.pending(slot as usize).is_none() {
        crate::platform::wait::mos_role_wait_word(
            CACHE_TLB.request.as_ptr(), request.wrapping_add(1), 4096,
        );
    }
}

/// Send the role's wake vector to an AP after publishing its first ring.
/// # Safety
/// The boot/owner core, after the APs are up. `core` is an online AP slot.
pub unsafe fn wake(core: u32) -> crate::resources::Result<()> {
    use crate::resources::Error;
    let hz = envelope::ticks_per_second();
    let deadline = envelope::tsc()
        .checked_add(hz.max(1))
        .ok_or(Error::Uncertain)?;
    send_ipi((*core::ptr::addr_of!(APIC_IDS))[core as usize], 0xf1, deadline)
}

/// Stop this core with interrupts off.
pub fn halt() -> ! {
    loop {
        // Safety: `cli`/`hlt` in ring 0, and the loop has no exit.
        unsafe {
            core::arch::asm!("cli", "hlt", options(nomem, nostack, preserves_flags));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::core_slot_in;

    #[test]
    fn an_unassigned_ap_waits_on_the_rendezvous_address() {
        use crate::platform::wait::arch;
        arch::reset(0, 0);
        unsafe { super::ap_idle(31) };
        let first = arch::snapshot();
        assert_eq!((first.monitors, first.sleeps), (1, 1));
        assert_eq!(first.watched, super::CACHE_TLB.request.as_ptr().cast_const());
        arch::set_available(false);
        unsafe { super::ap_idle(31) };
        assert_eq!(arch::snapshot().pauses, 1);
        assert_eq!(arch::snapshot().sleeps, 1);
    }

    #[test]
    fn nonzero_boot_id_and_zero_ap_id_keep_their_distinct_slots() {
        let topology = [7, 0, 44];
        assert_eq!(core_slot_in(&topology, 7), Some(0));
        assert_eq!(core_slot_in(&topology, 0), Some(1));
        assert_eq!(core_slot_in(&topology, 44), Some(2));
    }

    #[test]
    fn unknown_core_never_names_the_boot_cores_acknowledgement() {
        assert_eq!(core_slot_in(&[7, 0, 44], 99), None);
        assert_eq!(core_slot_in(&[], 0), None);
    }
}
