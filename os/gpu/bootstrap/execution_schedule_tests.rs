// SPDX-License-Identifier: MIT
//! Same retained tape and an emulated live Hardware queue, not firmware.
extern crate std;
use super::*;
use crate::gpu::{rm, runlist::Runlists};
use std::{boxed::Box, collections::VecDeque, fs, vec::Vec};
mod paths {
    extern crate std;
    include!("../../../tests/support/paths.rs");
}

#[derive(Default)]
struct Recorder {
    posted: Vec<Vec<u8>>,
    replies: VecDeque<(u8, Vec<u8>)>,
}
// Host-only emulation: all accepted frames and supplied replies stay owned by
// this fixture. No method maps, publishes to, or releases a physical device.
unsafe impl Hardware for Recorder {
    fn read32(&mut self, _: u64) -> Result<u32> { Ok(0) }
    fn write32(&mut self, _: u64, _: u32) -> Result<()> { Ok(()) }
    fn read(&mut self, _: Space, _: u64, out: &mut [u8]) -> Result<()> {
        out.fill(0);
        Ok(())
    }
    fn write(&mut self, _: Space, _: u64, _: &[u8]) -> Result<()> { Ok(()) }
    fn flush(&mut self, _: u64, _: u64) -> Result<()> { Ok(()) }
    fn pci_write(&mut self, _: u64, _: u64, _: u64, _: u64) -> Result<()> { Ok(()) }
    fn realtime_ns(&mut self) -> Result<u64> { Ok(1) }
    fn gsp_post(&mut self, _: u64, frame: Frame<'_>) -> Result<()> {
        self.posted.push(frame.bytes().to_vec());
        Ok(())
    }
    fn gsp_receive(&mut self, _: u64, out: &mut [u8]) -> Result<Option<Received>> {
        let Some((kind, p)) = self.replies.pop_front() else {
            return Ok(None);
        };
        out[..p.len()].copy_from_slice(&p);
        Ok(Some(Received { kind, bytes: p.len() }))
    }
}
fn booted() -> Booted<'static, Recorder> {
    let tape = Box::leak(
        fs::read(paths::present(paths::boot_asset("compiled/plan.bin")))
            .unwrap()
            .into_boxed_slice(),
    );
    let program = Program::parse(tape).unwrap();
    let mut scheduling = super::super::schedule::Trace::default();
    let mut preemption = super::super::preemption::Trace::default();
    let mut at = 0;
    while at < tape.len() {
        let (kind, address, _, bytes, next) = record(tape, at).unwrap();
        at = next;
        if address != 0x25 {
            continue;
        }
        match kind {
            4 | 10 => {
                let mut storage = [0; 8192];
                let frame = if kind == 10 {
                    Frame::parse(bytes).unwrap()
                } else {
                    Frame::encode(0x25, bytes, &mut storage).unwrap()
                };
                scheduling.request(frame, &program.contexts);
                preemption.request(frame);
            }
            5 => {
                scheduling.reply(bytes);
                preemption.reply(bytes);
            }
            _ => {}
        }
    }
    let [tx, rx, copy] = Box::leak(Box::new([[0; 8192]; 3]));
    Booted {
        ring: program.domain.root().0,
        program,
        hardware: Recorder::default(),
        compute: None,
        identities: super::super::identity::Trace::default(),
        scheduling,
        preemption,
        posting: None,
        cache: None,
        tx,
        rx,
        copy,
        next_sequence: 700,
    }
}
mod bar {
    use crate as modelos_core;
    include!("../../../tests/support/gpu_bar.rs");
}
fn put(p: &mut [u8], at: usize, value: u32) {
    p[at..at + 4].copy_from_slice(&value.to_le_bytes());
}
fn success(b: &Booted<'_, Recorder>) -> Vec<u8> {
    let mut p = Frame::parse(b.hardware.posted.last().unwrap())
        .unwrap()
        .payload()
        .to_vec();
    put(&mut p, 16, 0);
    put(&mut p, 20, 0);
    p
}
fn acknowledge(b: &mut Booted<'_, Recorder>) {
    let p = success(b);
    b.hardware.replies.push_back((0x25, p));
}
fn finish(b: &mut Booted<'_, Recorder>, lists: &Runlists) {
    // Five posts and five replies, plus no-op completion calls.
    for _ in 0..12 {
        if b.schedule_ready() {
            break;
        }
        if b.posting.as_ref().is_some_and(|p| p.waiting) {
            acknowledge(b);
        }
        b.post_schedule(lists).unwrap();
    }
    assert!(b.schedule_ready());
}

#[test]
fn original_handles_and_wire_headers_reach_the_live_queue_once() {
    let mut b = booted();
    let handles = b.scheduling.handles();
    let lists = b.runlists();
    assert!(!b.schedule_ready());
    finish(&mut b, &lists);
    assert_eq!(b.hardware.posted.len(), 5);
    assert_eq!(b.next_sequence(), 705);
    let expected = [
        rm::CMD_FIFO_RUNLIST_SET_SCHED_POLICY,
        rm::CMD_SET_INTERLEAVE_LEVEL,
        rm::CMD_GR_SET_CTXSW_PREEMPTION_MODE,
        rm::CMD_SET_INTERLEAVE_LEVEL,
        rm::CMD_GR_SET_CTXSW_PREEMPTION_MODE,
    ];
    // Independent ABI evidence: the retained producer's original controls,
    // read by the bootstrap's existing readers. Only live sequence differs.
    let mut original = Vec::new();
    let mut at = 0;
    while at < b.program.tape.len() {
        let (kind, address, _, bytes, next) = record(b.program.tape, at).unwrap();
        at = next;
        if kind != 10 || address != 0x25 {
            continue;
        }
        let frame = Frame::parse(bytes).unwrap();
        let p = frame.payload();
        if p.len() >= rm::CONTROL_HEAD
            && word(p, 12) == rm::FUNCTION_RM_CONTROL
            && expected.contains(&word(p, 40))
        {
            original.push(p.to_vec());
        }
    }
    assert_eq!(original.len(), 5);
    for (i, bytes) in b.hardware.posted.iter().enumerate() {
        let frame = Frame::parse(bytes).unwrap();
        let p = frame.payload();
        put(&mut original[i], 24, 700 + i as u32);
        assert_eq!(p, original[i], "original RM control {i}");
        assert_eq!(word(p, 0), 0x03000000);
        assert_eq!(word(p, 4), 0x43505256);
        assert_eq!(word(p, 8) as usize, p.len());
        assert_eq!(word(p, 12), rm::FUNCTION_RM_CONTROL);
        assert_eq!(word(p, 16), u32::MAX);
        assert_eq!(word(p, 20), u32::MAX);
        assert_eq!(word(p, 24), 700 + i as u32);
        assert_eq!(word(p, 32), handles.client().unwrap());
        assert_eq!(word(p, 40), expected[i]);
        assert_eq!(
            word(p, 36),
            if i == 1 || i == 3 {
                handles.group((i - 1) / 2).unwrap()
            } else {
                handles.subdevice().unwrap()
            }
        );
        if i == 2 || i == 4 {
            let at = (i - 2) / 2;
            assert_eq!(word(p, 76), handles.channel(at).unwrap());
            assert_eq!(
                b.preemption.mode(handles.channel(at).unwrap()),
                Some(crate::gpu::runlist::Preemption::Cta)
            );
        }
    }
    for _ in 0..2 {
        assert_eq!(b.post_schedule(&lists), Ok(true));
    }
    assert_eq!(b.hardware.posted.len(), 5);
    assert!(b.hardware.replies.is_empty());
}
#[test]
fn resumed_queue_preserves_positions_and_drains_every_control() {
    use crate::{disk::PeerDma, gpu::bootstrap::{ports::{Bar, Clock, Mapped, Pci}, Ram}, memory::{Kind, Location, ObjectMemory, Range, Tier}};
    use std::cell::{RefCell, UnsafeCell};
    let mut tape = [tape_record(29, &owner_words()), tape_record(31, &words(&[0; 9]))].concat();
    let mut state = GpuResume { ring: 0x200000, client: 1, subdevice: 3, next_sequence: 700, ..Default::default() };
    for i in 0..2 {
        let mut w = [0u64; 36];
        w[..10].copy_from_slice(&[2, 1, 2, 3, 4, 7 + i as u64, 0xcec0, 29, 0x10000, 65536]);
        w[12] = state.ring + 0x31000 + 4096 * i as u64;
        w[27..].copy_from_slice(&[1024, 8192, 0, 4096, 4096, 65536, 65536, 0xcab5, 1]);
        tape.extend(tape_record(30, &words(&w)));
        state.groups[i] = 10 + i as u32;
        state.channels[i] = [7 + i as u32, state.groups[i]];
        state.modes[i] = [7 + i as u32, 2];
    }
    let program = Program::parse(&tape).unwrap();
    let mut memory = ObjectMemory::<8, 16>::new(82);
    memory.add_range(Tier::Ram, Range { address: state.ring, bytes: crate::gpu::gsp::RING_BYTES as u64 }).unwrap();
    let id = memory.allocate(Kind::Program, Tier::Ram, crate::gpu::gsp::RING_BYTES as u64, 4096).unwrap();
    let lease = memory.pin(id).unwrap();
    let cells = |n| (0..n / 8).map(|_| UnsafeCell::new(0u64)).collect::<Vec<_>>();
    let (ring, registers) = (cells(crate::gpu::gsp::RING_BYTES), cells(0x111000));
    let bytes = |w: &Vec<UnsafeCell<u64>>| unsafe { std::slice::from_raw_parts(w.as_ptr().cast::<UnsafeCell<u8>>(), w.len() * 8) };
    let rams = [unsafe { Ram::after_mapping(&memory, &lease, bytes(&ring)) }.unwrap()];
    let bars = [unsafe { Bar::after_mapping(0x80000000, bytes(&registers)) }];
    let mmio = RefCell::new(bars[0].mmio().unwrap());
    struct Port;
    unsafe impl Clock for Port { fn realtime_ns(&mut self) -> Result<u64> { Ok(1) } }
    unsafe impl Pci for Port {
        fn admit(&self, _: u64, _: u64, _: u64) -> Result<()> { Ok(()) }
        fn write(&mut self, _: u64, _: u64, _: u64, _: u64) -> Result<()> { Ok(()) }
    }
    let mut owners = [(); 2].map(|_| (Port, Port, [[0u8; 8192]; 3]));
    let mut owners = owners.iter_mut();
    let (clock, pci, [tx, rx, copy]) = owners.next().unwrap();
    let hardware = unsafe { Mapped::after_resources(&mmio, &bars, &rams, clock, pci) };
    let mut b = unsafe { Booted::resume(program, hardware, tx, rx, copy, &state) }.unwrap();
    let reg = |at: usize| unsafe { registers.as_ptr().cast::<u32>().cast_mut().add(at / 4) };
    use crate::gpu::runlist::Priority::{High, Low};
    let swapped = b.runlists().with_priority(|at| if at == 0 { High } else { Low });
    for i in 0..15 {
        if i == 5 {
            let mut saved = b.record((5, 5), &[Cursor::FRESH; 2]).unwrap();
            assert_eq!((saved.tx, saved.rx, saved.next_sequence), (5, 5, 705));
            assert_eq!(b.checkpoint(&[Cursor::FRESH]), Err(Error::Invalid));
            let used = Cursor { put: 1, ..Cursor::FRESH };
            assert_eq!(b.record((5, 5), &[used; 2]), Err(Error::Invalid));
            assert_eq!(b.checkpoint(&[Cursor { put: 1024, ..used }; 2]), Err(Error::Invalid));
            unsafe { reg(0x110c00).write_volatile(4) };
            assert_eq!(b.begin_handoff(false), Err(Error::Busy));
            assert!(b.schedule_ready());
            unsafe { reg(0x110c00).write_volatile(5) };
            drop(b);
            let (clock, pci, [tx, rx, copy]) = owners.next().unwrap();
            let ports = unsafe { Mapped::after_resources(&mmio, &bars, &rams, clock, pci).resume_at(saved.tx, saved.rx) };
            let program = Program::parse(&tape).unwrap();
            saved.cursors[0] = used;
            let check = || unsafe { program.contexts()[0].check_drained(&rams, used) };
            assert_eq!(check(), Err(Error::Invalid));
            rams[0].write_bytes(0x3108c, &used.put.to_le_bytes()).unwrap();
            assert_eq!(check(), Ok(()));
            b = unsafe { Booted::resume_drained(program, ports, tx, rx, copy, &saved) }.unwrap();
            assert_eq!(b.hardware.positions(saved.ring), Ok((5, 5)));
        }
        if i == 10 {
            assert_eq!(b.checkpoint(&[Cursor::FRESH; 2]).unwrap().tx, 10);
            b.begin_handoff(false).unwrap();
            assert!(!b.schedule_ready());
        }
        assert_eq!(b.post_schedule(&swapped), Ok(false));
        assert_eq!(b.begin_handoff(false), Err(Error::Busy));
        let mut frame = [0; 4096];
        rams[0].read_bytes(0x2000 + i * 4096, &mut frame).unwrap();
        let mut payload = Frame::parse(&frame).unwrap().payload().to_vec();
        assert_eq!(word(&payload, 24), 700 + i as u32);
        if matches!(i, 2 | 4 | 7 | 9) { assert_eq!(word(&payload, 84), rm::COMPUTE_CTA); }
        if i == 12 || i == 14 { assert_eq!(word(&payload, 84), rm::COMPUTE_WFI); }
        put(&mut payload, 16, 0);
        put(&mut payload, 20, 0);
        let ack = Frame::encode(0x25, &payload, &mut frame).unwrap();
        rams[0].write_bytes(0x42000 + i * 4096, ack.bytes()).unwrap();
        unsafe { reg(0x110c80).write_volatile(i as u32 + 1) };
        assert_eq!(b.post_schedule(&swapped), Ok(i % 5 == 4));
    }
    assert_eq!(unsafe { reg(0x110c84).read_volatile() }, 15);
    let lists = b.runlists();
    assert_eq!((lists.get(0).unwrap().priority, lists.get(1).unwrap().priority), (High, Low));
    b.next_sequence = u32::MAX;
    assert_eq!(b.peer_fence((0, 4096, true, true)), Err(Error::Bounds));
    assert!(b.cache.is_none());
    b.next_sequence = 715;
    let mut memory = bar::memory();
    let mut tables = bar::tables(4 << 20);
    let mut hw = bar::Mmu { ready: true, ..bar::Mmu::default() };
    let pending = unsafe { tables.prepare_bar(&mut hw, Tier::Vram, Range { address: 0, bytes: 4 << 20 }) }.unwrap();
    let window = bar::finish(pending, &mut memory, &mut tables, &mut hw);
    let mut peer = PeerDma::new();
    unsafe { peer.bind(&window, 0xc000000000, &mut b) };
    let vram = Location { tier: Tier::Vram, address: 0x3000 };
    let ram = Location { tier: Tier::Ram, address: 0x3000 };
    assert_eq!(peer.bus(ram, 4096, true), Ok(0x3000));
    assert_eq!(peer.bus(vram, 4096, true), Ok(0xc000003000));
    unsafe { reg(0x110c04).write_volatile(15u32.wrapping_sub(63)) };
    assert_eq!(peer.visibility(vram, 4096, true, true), Ok(false));
    assert_eq!(b.next_sequence(), 715);
    assert_eq!(b.begin_handoff(false), Err(Error::Busy));
    unsafe { reg(0x110c04).write_volatile(0) };
    assert_eq!(peer.visibility(vram, 4096, true, true), Ok(false));
    assert_eq!(peer.visibility(vram, 4096, true, false), Ok(false));
    assert!(!b.replace_schedule(&lists).unwrap());
    let reply = |b: &Booted<'_, Mapped<'_>>, index: usize, failed: bool| {
        let mut payload = b.copy[..rm::CONTROL_HEAD + rm::CACHE_FLUSH_BYTES].to_vec();
        assert_eq!((word(&payload, 40), word(&payload, 48), word(&payload, 4088)), (0x2080130e, 4024, 0x78));
        for (at, value) in [(16, 0), (20, 0), (44, u32::from(failed))] { put(&mut payload, at, value); }
        let mut storage = [0; 8192];
        let frame = Frame::encode(0x25, &payload, &mut storage).unwrap();
        rams[0].write_bytes(0x42000 + 15 * 4096 + index * 8192, frame.bytes()).unwrap();
        unsafe { reg(0x110c80).write_volatile(15 + (index as u32 + 1) * 2) };
    };
    reply(&b, 0, false);
    assert_eq!(peer.visibility(vram, 4096, true, true), Ok(true));
    assert_eq!(peer.visibility(vram, 4096, true, false), Ok(false));
    assert_eq!(peer.visibility(vram, 4096, true, false), Ok(false));
    reply(&b, 1, false);
    assert_eq!(peer.visibility(vram, 4096, true, false), Ok(true));
    assert_eq!(peer.visibility(ram, 4096, true, true), Ok(true));
    assert_eq!(peer.visibility(ram, 4096, true, false), Ok(true));
    assert!(b.replace_schedule(&lists).unwrap());
    assert_eq!(peer.visibility(vram, 4096, false, true), Ok(false));
    reply(&b, 2, true);
    assert_eq!(peer.visibility(vram, 4096, false, true), Err(crate::Error::Engine));
    assert_eq!(peer.visibility(vram, 4096, false, true), Err(crate::Error::Engine));
    assert!(b.cache.is_some());
    assert_eq!(b.begin_handoff(false), Err(Error::Invalid));
}
#[test]
fn disabling_preemption_posts_wfi_and_reports_only_collected_modes() {
    let mut b = booted();
    let handles = b.scheduling.handles();
    // The initial policy is frozen before any new control is accepted.
    assert_eq!(b.post_initial_schedule(false), Ok(false));
    for _ in 0..12 {
        if b.schedule_ready() {
            break;
        }
        if b.posting.as_ref().is_some_and(|p| p.waiting) {
            acknowledge(&mut b);
        }
        // A later policy refresh cannot change the accepted initial plan.
        b.post_initial_schedule(true).unwrap();
    }
    assert!(b.schedule_ready());
    for i in [2, 4] {
        let p = Frame::parse(&b.hardware.posted[i]).unwrap();
        assert_eq!(word(p.payload(), 84), rm::COMPUTE_WFI);
        let at = (i - 2) / 2;
        assert_eq!(
            b.preemption.mode(handles.channel(at).unwrap()),
            Some(crate::gpu::runlist::Preemption::Fence)
        );
        assert_eq!(
            b.runlists().get(at).unwrap().preemption,
            crate::gpu::runlist::Preemption::Fence
        );
    }
}

fn tape_record(kind: u32, payload: &[u8]) -> Vec<u8> {
    let mut r = Vec::new();
    r.extend_from_slice(&kind.to_le_bytes());
    r.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    r.extend_from_slice(&[0; 16]);
    r.extend_from_slice(payload);
    r
}
fn words(w: &[u64]) -> Vec<u8> {
    w.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn owner_words() -> Vec<u8> {
    words(&[0, 0x4000, 0x8000, 0, 0, 0, 0, 7])
}
#[test]
fn program_parse_reads_scratch_sizes_owner_and_domain() {
    let mut tape = tape_record(4, &[0; 5000]);
    tape.extend(tape_record(10, &[0; 100]));
    tape.extend(tape_record(5, &[0; 300]));
    tape.extend(tape_record(5, &[0; 200]));
    tape.extend(tape_record(29, &owner_words()));
    tape.extend(tape_record(31, &words(&[0; 9])));
    let program = Program::parse(&tape).unwrap();
    // Kind 4 rounds payload plus its 24-byte header up to a page; the largest
    // reply wins for the receive side.
    assert_eq!(program.scratch(), (8192, 300));
    let vram = program.owner.vram();
    assert_eq!((vram.address, vram.bytes), (0x4000, 0x8000));
    assert_eq!(program.owner.channel(), 7);
    assert!(program.contexts().is_empty());
    assert!(program.hardware().is_none());
}
#[test]
fn program_parse_rejects_missing_owner_or_domain_and_bad_records() {
    let owner = tape_record(29, &owner_words());
    let domain = tape_record(31, &words(&[0; 9]));
    assert_eq!(Program::parse(&domain).err(), Some(Error::Missing));
    assert_eq!(Program::parse(&owner).err(), Some(Error::Missing));
    let short_owner = [tape_record(29, &[0; 56]), domain.clone()].concat();
    assert_eq!(Program::parse(&short_owner).err(), Some(Error::Invalid));
    let short_domain = [owner.clone(), tape_record(31, &[0; 64])].concat();
    assert_eq!(Program::parse(&short_domain).err(), Some(Error::Invalid));
    let mut truncated = [owner, domain].concat();
    truncated.pop();
    assert_eq!(Program::parse(&truncated).err(), Some(Error::Bounds));
}
