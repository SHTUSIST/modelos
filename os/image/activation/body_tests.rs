// SPDX-License-Identifier: MIT
//! Body read, upload and backing ownership with emulated device completions.
use super::*;
extern crate std;

mod paths {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../tests/support/paths.rs"
    ));
    extern crate std;
}
use crate::image::FileRange;

#[test]
fn activation_returns_its_copy_loan_and_compute_context_only_after_the_final_fence() {
    use crate::gpu::{copy::tests::{pool, Registers, support}, channel::Engine,
        device::mover::Mover, program::CopyOperands};
    use crate::memory::state::transfer::MappedRange;
    use alloc::boxed::Box;
    use core::cell::UnsafeCell;
    struct NoReads;
    impl crate::disk::BlockQueue for NoReads {
        fn read_lanes(&self) -> usize { 4 }
        fn post(&mut self, _: u64, _: crate::memory::Location, _: u32) -> Result<crate::resources::Posted> { panic!("wake reads no disk") }
        fn poll(&mut self) -> Result<Option<Result<()>>> { panic!("wake reads no disk") }
    }
    let _host = objects::HostPool::new(1 << 20);
    let source = unsafe { MemoryRegion::allocate(crate::memory::Kind::Program, 4096, 4096).unwrap() };
    let pin = Box::leak(Box::new(unsafe { objects::with_memory(|m| m.pin(source.object())).unwrap() }));
    let mut owner = support::Owner::new();
    let mapping = Box::leak(Box::new(owner.map_in(Tier::Ram, 0x10000, 4096)));
    let list = Box::leak(Box::new([CopyOperands { source: 0x20000, destination: 0x30000, bytes: 1024 }]));
    let movement = Box::leak(Box::new(Move::EMPTY.listed(list.as_ptr() as u64, 1)));
    for independent in [true, false] { unsafe {
        let pool = pool(crate::gpu::copy::Table { independent });
        let push = MappedRange::new(mapping, 0, 192);
        let signal = MappedRange::new(mapping, 256, 4);
        let done = Box::leak(Box::new(UnsafeCell::new(0)));
        let mover = Mover::bind(Registers::channel(Engine::Compute, 0),
            (push, Box::leak(Box::new([0; 48]))), (signal, done));
        let reader = crate::disk::Reader::new(NoReads);
        let extent = crate::disk::SourceExtent { logical: 0, physical: 0, bytes: 4096 };
        let extents = Box::leak(Box::new([extent]));
        let mut body = Body::empty(SourceDisk::over(&reader, extents, extent), pin, 7, 1, 0);
        body.weight_disk = Some(SourceDisk::over(&reader, extents, extent));
        body.attach_gpu(mover, pool).ok().unwrap();
        for last in [false, true] {
            body.append_gpu(movement).unwrap();
            if last { body.seal_gpu().unwrap(); }
            let loans = [pool.take(true).unwrap(), pool.take(true).unwrap()];
            body.step_pass().unwrap();
            assert_eq!(body.gpu.as_ref().unwrap().in_flight(), !independent,
                "an occupied COPY pool must not queue activation behind compute");
            for loan in loans { loan.release().ok().unwrap(); }
            body.step_pass().unwrap();
            assert!(body.take_gpu_step().unwrap().is_none());
            if independent { assert!(pool.take_matching(true, |t| t.id == 2).is_none()); }
            done.get().write_volatile(1);
            body.step_pass().unwrap();
            if !last {
                assert!(body.take_gpu_step().unwrap().is_none(), "Upload cannot release an open activation");
                let idle = pool.take_matching(true, |t| t.id == 2).expect("a drained open activation must return its COPY context");
                idle.release().ok().unwrap();
            }
        }
        let (device, step) = body.take_gpu_step().unwrap().unwrap();
        assert_eq!((step.step.id(), device.channel().engine(), device.channel().put()), (7, Engine::Compute, if independent { 0 } else { 2 }));
        let returned = pool.take_matching(true, |t| t.id == 2).unwrap();
        returned.release().ok().unwrap();
    } }
    unsafe { objects::with_memory(|m| m.unpin(core::ptr::read(pin))); source.retire().ok().unwrap(); }
}

#[test]
fn streamed_reads_reuse_max_piece_backing_through_the_copy_fence() {
    let _pool = objects::HostPool::new(32 << 20);
    unsafe {
        let source = MemoryRegion::allocate(crate::memory::Kind::Program, 4096, 4096).unwrap();
        let lease = objects::with_memory(|m| m.pin(source.object())).unwrap();
        let lease = alloc::boxed::Box::into_raw(alloc::boxed::Box::new(lease));
        let mut body = Body::empty(SourceDisk::without_io_fixture(4096), &*lease, 1, 1, 0);
        body.arenas.resize_with(2, Arena::default);
        let mut reads = alloc::vec::Vec::new();
        for index in 0..3 {
            let buffer = MemoryRegion::allocate(crate::memory::Kind::Program, 4096, 4096).unwrap();
            let mut read = one_read(buffer, 21, 700, 1024);
            MemoryRegion::retire_slot(&mut read.buffer).unwrap();
            read.arena = 1;
            read.destination = BANK_ALIGN + 17 + index * 700;
            reads.push(read);
        }
        reads[2].plan.transfer = BANK_ALIGN + 1024;
        body.reads = reads.as_mut_ptr();
        body.count = reads.len();
        body.prepared = reads.len();
        assert!(body.prepare_streamed_read(0).unwrap());
        assert!(body.prepare_streamed_read(1).unwrap());
        assert!(!body.prepare_streamed_read(2).unwrap());
        assert!(body.read_source(0).is_none(), "an unfinished disk read has no upload source");
        let buffer = reads[0].buffer.as_ref().unwrap();
        assert_eq!(buffer.bytes(), 2 * BANK_ALIGN);
        ptr::write_bytes(buffer.pointer().add(21), 0x6b, 700);
        let id = buffer.object();
        let mapping_pin = objects::with_memory(|m| m.pin(id)).unwrap();
        reads[0].finished = true; // Emulated disk fence.
        let part = body.read_source(0).unwrap();
        assert_eq!(part.offset(), 21);
        assert_eq!(core::slice::from_raw_parts(part.payload.cpu(), part.payload.bytes() as usize), &[0x6b; 700]);
        assert_eq!(body.streamed_read(0), Some((1, 17)));
        assert!(!body.prepare_streamed_read(2).unwrap()); // COPY has not fenced.
        body.release_read(0); // Emulated COPY fence; the GPU mapping stays pinned.
        assert!(reads[0].buffer.is_none());
        assert!(body.prepare_streamed_read(2).unwrap());
        assert_eq!(reads[2].buffer.as_ref().unwrap().object(), id);
        objects::with_memory(|m| m.unpin(mapping_pin)); // Activation's final MMU retirement.
        for read in &mut reads { MemoryRegion::retire_slot(&mut read.buffer).unwrap(); }
        drop(body);
        objects::with_memory(|m| m.unpin(*alloc::boxed::Box::from_raw(lease)));
        source.retire().ok().unwrap();
    }
}

#[test]
fn retiring_a_graph_body_releases_unuploaded_read_buffers() {
    let _pool = objects::HostPool::new(32 << 20);
    unsafe {
        let source = MemoryRegion::allocate(crate::memory::Kind::Program, 4096, 4096).unwrap();
        let lease = alloc::boxed::Box::into_raw(alloc::boxed::Box::new(
            objects::with_memory(|m| m.pin(source.object())).unwrap()));
        let mut body = Body::empty(SourceDisk::without_io_fixture(4096), &*lease, 1, 1, 0);
        let buffer = MemoryRegion::allocate(crate::memory::Kind::Program, 4096, 4096).unwrap();
        let id = buffer.object();
        let mut read = one_read(buffer, 0, 700, 1024);
        body.reads = &mut read;
        body.count = 1;
        body.prepared = 1;
        // No native directory: a graph read may fail before Upload consumes it.
        assert!(!body.retire().unwrap());
        assert!(read.buffer.is_none());
        assert!(objects::with_memory(|m| m.get(id)).is_err());
        assert!(body.retire().unwrap());
        objects::with_memory(|m| m.unpin(*alloc::boxed::Box::from_raw(lease)));
        source.retire().ok().unwrap();
    }
}

#[test]
fn owned_pieces_and_alias_arenas_drain_only_their_exact_step_and_preserve_payload() {
    use crate::disk::{BlockQueue, Reader, SourceExtent};
    use crate::memory::{Location, Kind};
    use crate::resources::Posted;
    use std::{cell::{Cell, RefCell}, rc::Rc};
    type Pending = Rc<RefCell<[Option<(u64, Location, u32)>; 4]>>;
    struct Wire { pending: Pending, ready: Rc<Cell<u8>>, source: *const u8 }
    impl BlockQueue for Wire {
        fn read_lanes(&self) -> usize { 4 }
        fn post(&mut self, _: u64, _: Location, _: u32) -> Result<Posted> { panic!("use the admitted lane") }
        fn poll(&mut self) -> Result<Option<Result<()>>> { panic!("poll the admitted lane") }
        fn post_read_lane(&mut self, lane: usize, source: u64, to: Location, bytes: u32) -> Result<Posted> {
            let mut pending = self.pending.borrow_mut();
            if pending[lane].is_some() { return Ok(Posted::Busy); }
            pending[lane] = Some((source, to, bytes));
            Ok(Posted::Accepted)
        }
        fn poll_read_lane(&mut self, lane: usize) -> Result<Option<Result<()>>> {
            if self.ready.get() & (1 << lane) == 0 { return Ok(None); }
            Ok(self.pending.borrow_mut()[lane].take().map(|(offset, to, bytes)| {
                unsafe { ptr::copy_nonoverlapping(self.source.add(offset as usize),
                    (objects::map_base() + to.address) as *mut u8, bytes as usize); }
                Ok(())
            }))
        }
    }
    for (leading, logical) in [(0, 512), (0, 1), (21, 700), (511, 1), (511, 700)] {
      for (owned, weight) in [(true, false), (false, false), (true, true), (false, true)] { unsafe {
        let _pool = objects::HostPool::new(1 << 20);
        let source = MemoryRegion::allocate(Kind::Program, 4096, 512).unwrap();
        for i in 0..4096 { *source.pointer().add(i) = (i % 251 + 1) as u8; }
        let ready = Rc::new(Cell::new(0));
        let pending: Pending = Rc::new(RefCell::new([None; 4]));
        let wire = || Wire { pending: pending.clone(), ready: ready.clone(), source: source.pointer() };
        let extent = SourceExtent { logical: 0, physical: 0, bytes: 4096 };
        let table = MemoryRegion::allocate(Kind::Program, size_of::<SourceExtent>() as u64, 8).unwrap();
        table.pointer().cast::<SourceExtent>().write(extent);
        let extents = core::slice::from_raw_parts(table.pointer().cast::<SourceExtent>(), 1);
        let disk = SourceDisk::from_queue(wire(), table, 1, 4096).unwrap();
        assert_eq!(disk.devices.len(), 4, "Image pieces use every negotiated queue");
        let lease = alloc::boxed::Box::into_raw(alloc::boxed::Box::new(
            objects::with_memory(|m| m.pin(disk._pin.as_ref().unwrap().object())).unwrap()));
        let mut body = Body::empty(disk, &*lease, 29, 1, 0);
        if weight {
            let mut disk = SourceDisk::over(&Reader::new(wire()), extents, extent);
            disk._pin = Some(objects::with_memory(|m| m.pin((*lease).object())).unwrap());
            body.weight_disk = Some(disk);
        }
        body.arenas.resize_with(2, Arena::default);
        if !owned {
            let target = MemoryRegion::allocate(Kind::Program, 8192, 512).unwrap();
            ptr::write_bytes(target.pointer(), 0x5a, 8192);
            body.arenas[1].buffer = Some(target);
        }
        let mut reads = alloc::vec![Read { buffer: None, arena: 0, destination: 0,
            source: FileRange { offset: 0, bytes: 1 }, plan: Plan::of(FileRange { offset: 0, bytes: 1 }),
            zero: true, weight: false, finished: false }];
        for index in 0..4 {
            let range = FileRange { offset: index * 512 + leading, bytes: logical };
            let buffer = owned.then(|| {
                let target = MemoryRegion::allocate(Kind::Program, 4096, 512).unwrap();
                ptr::write_bytes(target.pointer(), 0x5a, 4096);
                target
            });
            reads.push(Read { buffer, arena: 1, destination: index * 2048 + 256 + leading,
                source: range, plan: Plan::of(range), zero: false, weight, finished: false });
        }
        body.reads = reads.as_mut_ptr();
        body.count = reads.len();
        body.prepared = reads.len();
        body.step = Some(StepTicket::new(Step::open(29, &[]), (), None));
        body.append_ready().unwrap();
        assert_eq!(body.appended, 0, "payload waits for Zero");
        reads[0].finished = true; // Zero COPY completion; exercised by the GPU mover fixtures.
        body.finish_fenced(5).unwrap();
        body.append_ready().unwrap();
        assert_eq!(body.appended, 5, "four pieces append before any disk fence");
        for _ in 0..2 { body.step_pass().unwrap(); }
        assert!(pending.borrow().iter().all(Option::is_some));
        assert!(body.disk_in_flight() || body.weight_disk.as_ref().unwrap().progress().1 == 4);
        assert_eq!(body.current, 1);
        ready.set(2); // Queue 1 completes before queue 0.
        body.step_pass().unwrap();
        body.finish_fenced(10).unwrap();
        assert!(reads[2].finished);
        assert!(!reads[1].finished);
        assert_eq!(body.current, 1, "Ready still requires the entire load prefix");
        ready.set(15);
        body.step_pass().unwrap();
        body.finish_fenced(20).unwrap();
        assert_eq!(body.current, 5);
        let bytes = reads[1..].iter().map(|r| r.plan.transfer).sum::<u64>();
        assert_eq!(body.read_bytes, bytes);
        body.finish_fenced(30).unwrap();
        assert_eq!(body.read_bytes, bytes, "consume each original fence once");
        assert!(body.take_gpu_step().unwrap().is_none());
        body.seal_gpu().unwrap();
        assert_eq!(body.step.as_ref().unwrap().step.status(), Status::Complete);
        for (index, read) in reads[1..].iter().enumerate() {
            let target = read.buffer.as_ref().or(body.arenas[1].buffer.as_ref()).unwrap();
            let payload = if owned { leading } else { read.destination } as usize;
            assert_eq!(core::slice::from_raw_parts(target.pointer().add(payload), logical as usize),
                core::slice::from_raw_parts(source.pointer().add(index * 512 + leading as usize), logical as usize));
            if owned { assert_eq!(body.read_source(index + 1).unwrap().payload.bytes(), logical); }
            else {
                let start = index * 2048;
                assert!(core::slice::from_raw_parts(target.pointer().add(start), payload - start).iter().all(|v| *v == 0x5a));
                assert!(core::slice::from_raw_parts(target.pointer().add(payload + logical as usize),
                    start + 2048 - payload - logical as usize).iter().all(|v| *v == 0x5a));
            }
        }
        body.step = None;
        for read in &mut reads[1..] { MemoryRegion::retire_slot(&mut read.buffer).unwrap(); }
        MemoryRegion::retire_slot(&mut body.arenas[1].buffer).unwrap();
        if let Some(disk) = body.weight_disk.as_mut() { disk.retire().unwrap(); }
        let object = (*lease).object();
        objects::with_memory(|m| m.unpin(*alloc::boxed::Box::from_raw(lease)));
        body.disk.retire().unwrap();
        objects::with_memory(|m| m.free(object)).unwrap();
        source.retire().ok().unwrap();
      } }
    }
}

#[test]
fn graph_cache_layout_survives_fragmented_ram_admission_retries() {
    use crate::memory::tier::resident::{CacheChunk, Resident};
    use crate::memory::{Kind, ObjectMemory, Range, Tier};
    const L: u64 = 2 << 20;
    const GAP: u64 = 0xe0000000;
    const FREE: u64 = 0x2a693ad00;
    let mut memory = ObjectMemory::<32, 64>::new(75);
    memory
        .add_range(
            Tier::Ram,
            Range { address: L, bytes: 2 * GAP + L },
        )
        .unwrap();
    let left = memory.allocate(Kind::Program, Tier::Ram, GAP, L).unwrap();
    let barrier = memory.allocate(Kind::Program, Tier::Ram, L, L).unwrap();
    memory.free(left).unwrap();
    memory
        .add_range(
            Tier::Ram,
            Range { address: 32 << 30, bytes: GAP },
        )
        .unwrap();
    memory
        .add_range(
            Tier::Ram,
            Range { address: 48 << 30, bytes: FREE - 3 * GAP },
        )
        .unwrap();
    let arenas = [Arena { bytes: 0x149c00000, ..Arena::default() }];
    let requests = || super::graph_ram_requests(&arenas, &[0], MetadataLayout::new(1083, 0, true).unwrap().layout);
    assert_eq!(
        requests().map(|(bytes, _)| bytes).sum::<u64>(),
        0x149c00000 + MetadataLayout::new(1083, 0, true).unwrap().layout.size() as u64
    );
    assert_eq!(memory.stats(Tier::Ram).free_bytes, FREE);
    assert_eq!(memory.largest_free_aligned(Tier::Ram, L).unwrap(), GAP);
    let mut resident = Resident::new();
    for index in 0..50 {
        resident.push(CacheChunk {
            first: index as u32,
            slots: 1,
            offset: index as u64 * L,
            bytes: L,
        });
    }
    let before = memory.stats(Tier::Ram);
    for _ in 0..3 {
        // The retained cache declaration precedes each RAM admission attempt.
        assert_eq!(resident.wanted_chunks(), 50);
        assert!(memory
            .room_query([Tier::Ram], None, 0, requests().map(|ask| Ok((Tier::Ram, ask.into()))))
            .unwrap().is_some());
        assert_eq!(
            memory.stats(Tier::Ram),
            before,
            "a wait allocates no partial targets"
        );
        for i in 0..50 {
            assert_eq!(resident.target(i), Some((L, i as u64 * L)));
        }
    }
    // Reclaim the original neighbour: coalescing creates the arena's extent.
    memory.free(barrier).unwrap();
    assert!(!memory
        .room_query([Tier::Ram], None, 0, requests().map(|ask| Ok((Tier::Ram, ask.into()))))
        .unwrap().is_some());
    let mut targets = alloc::vec::Vec::new();
    for (bytes, alignment) in requests() {
        if bytes != 0 {
            targets.push(
                memory
                    .allocate(Kind::Program, Tier::Ram, bytes, alignment)
                    .unwrap(),
            );
        }
    }
    assert_eq!(resident.wanted_chunks(), 50);
    for target in targets {
        memory.free(target).unwrap();
    }
    assert_eq!(memory.stats(Tier::Ram).free_bytes, FREE + L);
}

/// Shipped CUBIN bodies follow the prompt table's original payload origin.
#[test]
fn the_shipped_modules_are_elf_bodies_at_the_prompt_origin() {
    extern crate std;
    // The Flash parts disk: `MODELOS_FLASH_PARTS` when set, else where
    // this Workspace's build writes it. A host without the disk cannot
    // run this check, and says so rather than passing quietly.
    let path = paths::flash_parts();
    let Ok(data) = std::fs::read(&path) else {
        std::eprintln!("skipping: no Flash parts disk at {}", path.display());
        return;
    };
    // The graph Image inside the parts container, found through the
    // container's own header rather than a literals pair: a second build
    // puts its directory elsewhere (the r10 G2 build: 790,163,968 B).
    let u64at = |o: usize| u64::from_le_bytes(data[o..o + 8].try_into().unwrap());
    let (at, span) = (u64at(48) as usize, u64at(56) as usize);
    let Some(image) = data.get(at..at + span) else {
        return;
    };
    let Ok(directory) = crate::image::Directory::parse(image) else {
        return;
    };
    // Where this Image's prompt part begins, independently of capture size.
    let base = directory.prompt_offset();
    // No ELF anywhere in the programs part: the container is not code,
    // so `bank index -> module` is not a division.
    let root = crate::image::Directory::directory_range(image, image.len() as u64).unwrap().offset;
    let programs = unsafe { crate::image::record::<u64>(image, root + 48) }.unwrap() as usize;
    assert_eq!(
        image[..programs]
            .windows(4)
            .filter(|w| *w == b"\x7fELF")
            .count(),
        0,
        "the programs container holds no ELF, so a bank is not a module"
    );
    let prompt = directory.part(crate::image::Part::Prompt).unwrap().unwrap();
    let word = |at| u32::from_le_bytes(prompt[at..at + 4].try_into().unwrap());
    let (modules, module_at) = (word(24), word(40));
    let mut end = 0;
    for index in 0..modules {
        let [offset, bytes]: [u64; 2] =
            unsafe { crate::image::record(prompt, module_at as u64 + index as u64 * 16) }
                .unwrap();
        if index != 0 {
            assert_eq!(offset, end, "module {index} follows the preceding body");
        }
        let body = base + offset;
        let rest = image
            .get(body as usize..(body + bytes) as usize)
            .expect("the module's complete body is inside the Image");
        assert!(
            crate::gpu::Cubin::parse(rest).is_ok(),
            "module {index} parses at the prompt part's own origin"
        );
        end = offset + bytes.next_multiple_of(8);
    }
    assert_eq!(
        end,
        prompt.len() as u64,
        "the last module ends the prompt payload"
    );
}
/// One read with its own backing, as a metadata stage stages it: no bank,
/// no arena, one `Move` from the queue's source to this buffer.
unsafe fn one_read(buffer: MemoryRegion<CoherentRam>, leading: usize, logical: usize, transfer: u64) -> Read {
    Read {
        buffer: Some(buffer), arena: PROGRAM, destination: 0,
        source: FileRange { offset: leading as u64, bytes: logical as u64 },
        plan: Plan { leading, logical, transfer },
        zero: false,
        weight: false,
        finished: false,
    }
}

mod staging_reservation_tests {
    use super::*;
    #[test]
    fn native_staging_reserves_its_shape_or_returns_every_unposted_piece() {
        unsafe {
            const M: u64 = 1 << 20;
            let _pool = objects::HostPool::new(64 * M as usize);
            let [mut a, mut b, mut c, mut d] = [16, 16, 16, 8]
                .map(|n| Some(MemoryRegion::allocate(crate::memory::Kind::Program, n * M, 2 * M).unwrap()));
            MemoryRegion::retire_slot(&mut a).unwrap();
            MemoryRegion::retire_slot(&mut c).unwrap();
            let before = objects::with_memory(|m| m.stats(Tier::Ram));
            assert!(before.free_bytes >= 40 * M);
            assert!(objects::with_memory(|m| m.largest_free_aligned(Tier::Ram, 2 * M)).unwrap() < 24 * M);
            let mut reads = [const { MaybeUninit::<Read>::uninit() }; 2];
            let reads = reads.as_mut_ptr().cast::<Read>();
            let mut prepared = 0;
            let mut waiting = None;
            let sources = [16 * M, 24 * M].map(|bytes| (0, FileRange { offset: 0, bytes }));
            assert!(!Body::reserve_pieces(reads, &mut prepared, &mut waiting, sources).unwrap());
            assert_eq!(prepared, 0);
            assert_eq!(waiting.unwrap().size(), (24 * M) as usize);
            assert_eq!(objects::with_memory(|m| m.stats(Tier::Ram)), before,
                "the first admitted piece rolls back when the second cannot fit");
            MemoryRegion::retire_slot(&mut b).unwrap();
            assert!(Body::reserve_pieces(reads, &mut prepared, &mut waiting, sources).unwrap());
            assert!(waiting.is_none());
            assert_eq!(prepared, 2);
            let held = core::slice::from_raw_parts_mut(reads, prepared);
            assert_eq!(held.iter().map(|r| r.buffer.as_ref().unwrap().bytes()).sum::<u64>(), 40 * M);
            assert!(held.iter().all(|r| !r.finished && r.plan.logical as u64 == r.plan.transfer));
            let extra = objects::with_memory(|m| m.allocate(crate::memory::Kind::KvBlock, Tier::Ram, 24 * M, 2 * M));
            assert_eq!(extra, Err(crate::memory::Error::NoSpace));
            assert!(held.iter().all(|r| objects::with_memory(|m| m.get(r.buffer.as_ref().unwrap().object())).is_ok()));
            // Admission already built the exact ordered transfer targets.
            assert_eq!(held[0].source.bytes, 16 * M);
            assert_eq!(held[1].source.bytes, 24 * M);
            for read in held { MemoryRegion::retire_slot(&mut read.buffer).unwrap(); }
            MemoryRegion::retire_slot(&mut d).unwrap();
        }
    }
}

mod metadata_admission_tests {
    use super::*;
    #[test]
    fn a_cold_body_with_no_read_table_record_keeps_its_reader_and_retries_admission() {
        unsafe {
            let _host = objects::HostPool::new(64 << 20);
            let (directory, disk_bytes, _) = paths::image_directory(&paths::native_image("8b"));
            let source_id = objects::with_memory(|m| {
                m.add_range(Tier::Disk, crate::memory::Range { address: 0, bytes: disk_bytes }).unwrap();
                m.allocate(crate::memory::Kind::Tensor, Tier::Disk, disk_bytes, 512)
            }).unwrap();
            let pin = objects::with_memory(|memory| memory.pin(source_id)).unwrap();
            let source = alloc::boxed::Box::into_raw(alloc::boxed::Box::new(pin));
            let mut peers = alloc::vec::Vec::new();
            loop {
                match objects::with_memory(|memory| {
                    memory.allocate(crate::memory::Kind::Tensor, Tier::Ram, 4096, 4096)
                }) {
                    Ok(id) => peers.push(id),
                    Err(crate::memory::Error::Capacity) => break,
                    Err(error) => {
                        panic!("expected records, not physical bytes, to run out: {error:?}")
                    }
                }
            }
            let before = objects::with_memory(|m| (m.stats(Tier::Ram), m.occupancy()));
            assert!(before.0.free_bytes > 32 << 20);
            let parts = Parts {
                disk: crate::disk::weights::SourceDisk::without_io_fixture(disk_bytes),
                source: &*source,
                directory,
                segment: ModelSource::Native { image: crate::image::BootSegment { kind: 0, device: 1, physical: 0, sector: 0, bytes: disk_bytes, crc: 0, source_device: 0 } },
                model: None,
                next_step: 0x13c9,
                instance: 2,
            };
            let mut body=match Body::new(parts,10) {
                Ok(body)=>body,
                Err((error,_))=>panic!("read-table Capacity must wait with the original cold Body, not fail it: {error:?}"),
            };
            assert!(body.failed.is_none());
            assert!(body.metadata.is_none() && body.reads.is_null());
            assert_eq!(body.prepared, 0);
            assert!(body.step.is_none());
            assert_eq!(body.source.object(), source_id);
            assert_eq!(body.instance, 2);
            assert!(body.waiting_ram.is_some());
            assert!(!body.reserve_ram().unwrap());
            let asks: alloc::vec::Vec<_> = body.staging_room_asks().unwrap().collect();
            assert_eq!(asks.len(), body.count + 1, "the missing original read table is part of admission");
            assert!(asks.iter().all(|(tier, ask)| *tier == Tier::Ram && !ask.pieces));
            let query = objects::with_memory(|m| m.room_query([Tier::Ram], None, 0, asks.iter().copied().map(Ok)));
            assert!(query.unwrap().is_some());
            assert_eq!(objects::with_memory(|m| (m.stats(Tier::Ram), m.occupancy())), before);
            assert_eq!(body.poll(121_000_000_000), Ok(false),
                "unposted read-table admission does not quarantine device work");
            assert!(body.failed.is_none());
            // Return only the needed original neighbour record, then reserve
            // exactly the original read table. No disk lane can accept I/O.
            let peer = peers.pop().unwrap();
            objects::with_memory(|m| m.free(peer)).unwrap();
            assert!(
                !body.reserve_ram().unwrap(),
                "this small host fixture still cannot stage the real 16GB model"
            );
            let metadata = body.metadata.as_ref().unwrap();
            assert!(!body.reads.is_null());
            let programs = body.programs().unwrap();
            assert_eq!(body.directory().native.unwrap().metadata().key, directory.native.unwrap().metadata().key);
            assert_eq!(programs.len(), directory.native.unwrap().metadata().program_count as usize);
            assert_eq!(programs, directory.native.unwrap().programs().collect::<alloc::vec::Vec<_>>());
            let start = metadata.pointer() as usize;
            let end = start + metadata.bytes() as usize;
            assert!((programs.as_ptr() as usize) >= start + body.count * size_of::<Read>());
            assert!((programs.as_ptr() as usize) + core::mem::size_of_val(programs) <= end);
            assert_eq!(body.retained_ram(), metadata.bytes());
            let cached = core::mem::zeroed::<crate::image::modules::upload::Layout>();
            let table = body.programs.as_mut().unwrap();
            table.requests[0] = crate::memory::Ask::from((4096, 4096));
            table.code = Some((1, cached)); // No module payload is loaded in this fixture.
            let requests = table.requests.as_ptr();
            for _ in 0..2 {
                let (layout, asks, _) = body.code_requests().unwrap();
                assert_eq!((layout, asks.as_ptr(), asks.len()), (cached, requests, 1));
                assert_eq!(asks[0], crate::memory::Ask::from((4096, 4096)));
            }
            let no_vram = crate::image::activation::upload::Upload::room_asks(&mut body).unwrap();
            assert!(no_vram.iter().filter(|(tier, _)| *tier == Tier::Vram).all(|(_, ask)| ask.bytes == 0));
            let free = 2 * crate::gpu::page_tables::BACKING_SPAN;
            objects::with_memory(|m| m.add_range(Tier::Vram, crate::memory::Range { address: 2 << 20, bytes: free })).unwrap();
            let asks = crate::image::activation::upload::Upload::room_asks(&mut body).unwrap();
            let vram: u64 = asks.iter().filter(|(tier, _)| *tier == Tier::Vram).map(|(_, ask)| ask.bytes).sum();
            let local = crate::image::activation::resources::Resources::local_layout(cached.local_bytes).unwrap().1;
            assert!(vram != 0 && vram + local + 4096 <= free, "weights leave the real code and local demand free");
            assert!(objects::with_memory(|m| m.occupancy().0) == before.1.0,
                "the Program table shares the original read-table record");
            for peer in peers { objects::with_memory(|m| m.free(peer)).unwrap(); }
            use crate::engine::owner::registry;
            let image = crate::Image::declared(&body.directory().native.unwrap().envelope(), body.source(0).bytes).unwrap();
            body.instance = registry::prepare(image, crate::Policy::Deadline, false).unwrap();
            for (share, owner) in [(0, 0), (free, 0), (0, body.instance), (free, body.instance)] {
                registry::set_vram_share(body.instance, share).unwrap();
                let expected = crate::image::activation::upload::Upload::room_asks(&mut body).unwrap();
                objects::with_memory(|m| m.act_for(owner));
                let filler = objects::with_memory(|m| m.allocate(crate::memory::Kind::Tensor, Tier::Vram, free, 2 << 20)).unwrap();
                objects::with_memory(|m| m.act_for(0));
                let asks = crate::image::activation::upload::Upload::room_asks(&mut body).unwrap();
                assert_eq!(asks.map(|(_, a)| a.bytes), if owner == 0 { expected.map(|(_, a)| a.bytes) } else { [0; 4] }, "peer residency waits for reclaim; retained backing reduces the budget");
                assert_eq!(crate::image::activation::resources::resource_plan(&*objects::with_memory(|m| m as *const _), 0, None, asks.into_iter()).unwrap(), if owner == 0 { crate::image::activation::resources::ResourcePlan::NeedsRoom(Tier::Vram) } else { crate::image::activation::resources::ResourcePlan::Ready });
                objects::with_memory(|m| m.free(filler)).unwrap();
            }
            registry::tests::discard_unbound_fixture(body.instance).unwrap();
            assert!(body.next_step_id().is_ok());
            assert!(body.retire().unwrap());
            drop(body.disk);
            let source = *alloc::boxed::Box::from_raw(source);
            objects::with_memory(|m| m.unpin(source));
            objects::with_memory(|m| m.free(source_id)).unwrap();
            assert_eq!(objects::with_memory(|m| m.occupancy().0), 0);
        }
    }
}

mod program_tests {
    use super::*;
    #[test]
    fn program_layout_places_modules_and_requests_after_the_programs() {
        let layout = MetadataLayout::new(7, 3, true).unwrap();
        let graph = MetadataLayout::new(7, 3, false).unwrap();
        assert_eq!(graph.modules, graph.programs);
        assert!(graph.modules < layout.modules);
        assert!(layout.programs >= core::mem::size_of::<Read>() * 7);
        assert!(layout.modules >= layout.programs + core::mem::size_of::<crate::image::Program<'_>>() * 3);
        assert!(layout.requests >= layout.modules + core::mem::size_of::<crate::image::modules::upload::ModuleInfo<'_>>() * 3);
        assert_eq!(layout.requests % core::mem::align_of::<crate::memory::Ask>(), 0);
        // One code allocation per Program, four Resources asks and one workspace.
        assert_eq!(layout.request_count, 8);
        assert!(
            layout.layout.size()
                >= layout.requests + core::mem::size_of::<crate::memory::Ask>() * layout.request_count
        );
        assert_eq!(layout.layout.size() % layout.layout.align(), 0);
    }

    #[test]
    fn program_layout_refuses_a_count_that_overflows() {
        assert!(matches!(
            MetadataLayout::new(0, usize::MAX, true),
            Err(Error::Capacity)
        ));
    }
}

#[test]
fn warm_weights_admit_before_disk_reads_and_release_unmapped_grants() {
    use crate::{memory::{Kind, Range}, image::{BootSegment, NativeDirectory, Tensors, Directory, activation::retention}};
    use alloc::boxed::Box;
    let _pool = objects::HostPool::new(1 << 20);
    let mut directory = Directory::graph_fixture();
    let disk = 24576;
    let schema = crate::image::tests::directory_bytes(|_, _, _| {});
    directory.native = Some(NativeDirectory::embedded(schema.leak(), disk).unwrap());
    // Two immutable payload banks, one span each, with the schema's original offsets.
    let mut raw = alloc::vec![0; 24];
    for v in [2u32, 2, 0, 48, 112, 176] { raw.extend(v.to_le_bytes()); }
    for (i, bytes) in [(0u32, 2048u64), (1, 512)] {
        raw.extend(bytes.to_le_bytes());
        for v in [i, 1, 0, 0, 1, 0] { raw.extend(v.to_le_bytes()); }
    }
    for v in [0u64,2048,4096,1,0,512,8192,1] { raw.extend(v.to_le_bytes()); }
    directory.tensors = Tensors::parse(raw.leak(), 0).unwrap();
    unsafe {
        let mut words = [0; 22];
        retention::export(&mut words, &[]);
        assert_eq!(words[1], 0);
        words[1..].copy_from_slice(&[2, 1, 0, disk, 0, 4096, 2048, 0, 1, BANK_ALIGN, BANK_ALIGN,
            1, 0, disk, 1, 8192, 512, 0, 1, 2 * BANK_ALIGN, BANK_ALIGN]);
        retention::import(&words);
        let pin = objects::with_memory(|m| {
            m.add_range(Tier::Vram, Range { address: BANK_ALIGN, bytes: 64 * BANK_ALIGN }).unwrap();
            m.add_range(Tier::Disk, Range { address: 0, bytes: disk }).unwrap();
            let id = m.allocate(Kind::Tensor,Tier::Disk,disk,512).unwrap();
            m.pin(id).unwrap()
        });
        let source = Box::into_raw(Box::new(pin));
        let segment = ModelSource::Native { image: BootSegment {kind:0,device:1,physical:0,bytes:disk,sector:0,crc:0,source_device:0} };
        let parts = Parts { source: &*source, disk: SourceDisk::without_io_fixture(disk), directory, segment,
            model: None, instance: 3, next_step: 4 };
        let mut body = Body::new(parts, 0).ok().unwrap();
        body.programs.as_mut().unwrap().code = Some((0, core::mem::zeroed()));
        assert!(body.reserve_ram().unwrap() && body.poll(1).unwrap());
        assert!(body.staging_missing() && !body.disk_in_flight());
        assert_eq!((body.inherited.len(), body.count, retention::bytes()), (2, 0, (2560, 0)));
        assert!(super::super::upload::Upload::room_asks(&mut body).unwrap().iter().all(|(_, ask)| ask.bytes == 0));
        assert!(body.retire().unwrap());
        assert_eq!(objects::with_memory(|m| m.stats(Tier::Vram).allocated_bytes), 0);
        drop(body);
        let pin = *Box::from_raw(source);
        let id = pin.object();
        objects::with_memory(|m| { m.unpin(pin); m.free(id).unwrap(); });
    }
}
