// SPDX-License-Identifier: MIT
//! Original bootstrap metadata + actual ObjectMemory/PTE/Channel protocol.
//! CPU aliases/MMU/bootstrap/device DMA/release are explicitly simulated.
use modelos_core::{
    gpu::{
        bootstrap::{execution::{Cursor, Program}, ports::Bar, Context, Ram},
        channel::{Aliases, Channel, Engine, Pending},
        execution::{GpuDevice, Submission},
    },
    memory::{self, Kind, Tier},
    step::{Device, Node, Op, Step, Ticket},
};
use std::cell::UnsafeCell;
#[path = "support/paths.rs"]
mod paths;
#[path = "support/gpu_program.rs"]
mod support;
/// The boot base's compiled plan, from `paths.toml`.
fn plan() -> String {
    paths::present(paths::boot_asset("compiled/plan.bin"))
}
fn first(tape: &[u8]) -> Vec<u8> {
    let mut at = 0;
    while at < tape.len() {
        let k = u32::from_le_bytes(tape[at..at + 4].try_into().unwrap());
        let n = u32::from_le_bytes(tape[at + 4..at + 8].try_into().unwrap()) as usize;
        if k == 30 {
            return tape[at + 24..at + 24 + n].to_vec();
        }
        at += 24 + n;
    }
    panic!("original bootstrap has no native context")
}
fn set(w: &mut [u8], i: usize, n: u64) {
    w[i * 8..i * 8 + 8].copy_from_slice(&n.to_le_bytes());
}
#[test]
fn original_bootstrap_records_decode_native_identities() {
    let tape = std::fs::read(plan()).unwrap();
    let program = Program::parse(&tape).unwrap();
    let views = program.contexts();
    assert_eq!(views.get(0).unwrap().role(), Engine::Compute);
    let mut channels = Vec::new();
    for i in 0..views.len() {
        let c = views.get(i).unwrap();
        assert!(!channels.contains(&c.channel()));
        channels.push(c.channel());
        assert_eq!(c.arena().bytes, 65536);
    }
    let wire = first(&tape);
    assert!(Context::parse(&wire[..287]).is_err());
    let mut duplicated = tape.clone();
    duplicated.extend_from_slice(&30u32.to_le_bytes());
    duplicated.extend_from_slice(&288u32.to_le_bytes());
    duplicated.extend_from_slice(&[0; 16]);
    duplicated.extend_from_slice(&wire);
    assert!(Program::parse(&duplicated).is_err());
    for (index, value) in [(0, 1), (34, 0)] {
        let mut malformed = wire.clone();
        set(&mut malformed, index, value);
        assert!(Context::parse(&malformed).is_err());
    }
    assert!(Program::parse(&tape[..tape.len() - 1]).is_err());
    println!(
        "actual original bootstrap {} bytes/{} context records; metadata only",
        tape.len(),
        views.len()
    );
}
unsafe fn bytes(words: &[UnsafeCell<u64>]) -> &[UnsafeCell<u8>] {
    std::slice::from_raw_parts(words.as_ptr().cast(), words.len() * 8)
}
#[test]
fn same_memory_pins_reach_existing_channel_and_device_with_original_ce_packet() {
    let tape = std::fs::read(plan()).unwrap();
    let mut at = 0;
    let mut wire = loop {
        let kind = u32::from_le_bytes(tape[at..at + 4].try_into().unwrap());
        let n = u32::from_le_bytes(tape[at + 4..at + 8].try_into().unwrap()) as usize;
        let payload = &tape[at + 24..at + 24 + n];
        if kind == 30 && Context::parse(payload).unwrap().role() == Engine::Copy {
            break payload.to_vec();
        }
        at += 24 + n;
    };
    let mut owner = support::Owner::new();
    let arena = owner
        .memory
        .allocate(Kind::Program, Tier::Ram, 65536, 4096)
        .unwrap();
    let error = owner
        .memory
        .allocate(Kind::Program, Tier::Ram, 4096, 4096)
        .unwrap();
    let physical = owner.memory.get(arena).unwrap().location.address;
    let error_pa = owner.memory.get(error).unwrap().location.address;
    for i in 0..16 {
        set(&mut wire, 10 + i, physical + i as u64 * 4096);
    }
    set(&mut wire, 31, error_pa);
    let context = Context::parse(&wire).unwrap();
    let arena_map = owner.map_object(arena, context.arena().address);
    let arena_lease = owner.memory.pin(arena).unwrap();
    let error_lease = owner.memory.pin(error).unwrap();
    let pending_object = owner
        .memory
        .allocate(
            Kind::Program,
            Tier::Ram,
            (1023 * std::mem::size_of::<Pending>()) as u64,
            64,
        )
        .unwrap();
    let pending_lease = owner.memory.pin(pending_object).unwrap();
    let arena_cpu: Vec<_> = (0..8192).map(|_| UnsafeCell::new(0u64)).collect();
    let error_cpu: Vec<_> = (0..512).map(|_| UnsafeCell::new(0u64)).collect();
    let arena_bytes = unsafe { bytes(&arena_cpu) };
    let error_bytes = unsafe { bytes(&error_cpu) };
    // Exact actual Memory leases; physical aliases and all initialization/MMU
    // fences are SIMULATED, as for the existing native module/Image fixtures.
    let arena_ram =
        unsafe { Ram::after_mapping(&owner.memory, &arena_lease, arena_bytes) }.unwrap();
    let error_ram =
        unsafe { Ram::after_mapping(&owner.memory, &error_lease, error_bytes) }.unwrap();
    assert_eq!(arena_ram.object(), arena);
    let mut pending = vec![Pending::FREE; 1023];
    pending[0].ticket = Ticket { step: 55, op: 0 };
    let mut bell = vec![0u32; 16384];
    let doorbell =
        unsafe { Bar::after_mapping(context.doorbell().address, std::slice::from_raw_parts(bell.as_mut_ptr().cast::<UnsafeCell<u8>>(), bell.len() * 4)) };
    let table = (&pending_lease, pending.as_mut_slice());
    let ram = [
        arena_ram,
        error_ram,
    ];
    let userd = unsafe {
        arena_bytes
            .as_ptr()
            .cast::<u8>()
            .add(8192)
            .cast::<u32>()
            .cast_mut()
    };
    unsafe { std::ptr::write_volatile(userd.add(35), 1) };
    let (error_code, doorbell, table) = unsafe { context.inherit(&ram, doorbell, table, Cursor::FRESH) }
        .err()
        .unwrap();
    assert_eq!(error_code, modelos_core::gpu::Error::Busy);
    assert_eq!(table.1[0].ticket, Ticket { step: 55, op: 0 });
    unsafe { std::ptr::write_volatile(userd.add(35), 0) };
    let channel = unsafe { context.inherit(&ram, doorbell, table, Cursor::FRESH) }
        .ok()
        .unwrap();
    assert_eq!(channel.depth(), 1023);
    assert_eq!(channel.engine(), Engine::Copy);
    let release = unsafe {
        &*arena_bytes
            .as_ptr()
            .cast::<u8>()
            .add(16384)
            .cast::<UnsafeCell<u32>>()
    };
    let mut packet = [0u32; 17];
    modelos_core::gpu::dma::encode_batch(
        [modelos_core::gpu::dma::DmaCopy {
        source: context.arena().address + 20480,
        destination: context.arena().address + 24576,
        bytes: 4,
        release: context.arena().address + 16384,
        value: 17,
        }].into_iter(),
        false,
        &mut packet,
    );
    unsafe {
        std::ptr::copy_nonoverlapping(
            packet.as_ptr(),
            arena_bytes
                .as_ptr()
                .cast::<u8>()
                .add(12288)
                .cast::<u32>()
                .cast_mut(),
            packet.len(),
        );
    }
    let mappings = [&arena_map];
    let submission = unsafe {
        Submission::new(
            modelos_core::memory::state::transfer::MappedRange::new(&arena_map, 12288, (packet.len() as u64) * 4),
            release,
            17,
            &mappings,
        )
    };
    let mut device = GpuDevice::new(channel);
    device.prepare(submission);
    let mut step = Step::new(
        7,
        &[Node {
            device: 0,
            op: Op::Gpu,
            after: 0,
        }],
        &[],
    );
    assert_eq!(step.post_ready(&mut [&mut device]), Ok(1));
    assert_eq!(device.poll(), Ok(None));
    assert_eq!(owner.memory.free(arena), Err(memory::Error::Busy));
    assert_eq!(owner.memory.free(pending_object), Err(memory::Error::Busy));
    unsafe { std::ptr::write_volatile(release.get(), 17) };
    step.complete(device.poll().unwrap().unwrap()).unwrap();
    assert_eq!(step.status(), modelos_core::step::Status::Complete);
    let channel = device.into_channel().ok().unwrap();
    assert_eq!(channel.put(), 1);
    assert_eq!(channel.count(), 0);
    // Reuse the same actual retained Mapping, FIFO and release pin for the
    // original HOST-only counter clear. Only the final release completes it.
    let clear =
        modelos_core::gpu::access::clear_program(context.arena().address + 16384, 23);
    unsafe {
        std::ptr::write_volatile(release.get(), 0);
        std::ptr::copy_nonoverlapping(
            clear.as_ptr(),
            arena_bytes
                .as_ptr()
                .cast::<u8>()
                .add(12288)
                .cast::<u32>()
                .cast_mut(),
            clear.len(),
        );
    }
    let mut clear_device = GpuDevice::new(channel);
    clear_device
        .prepare(
            unsafe {
                Submission::new(
                    modelos_core::memory::state::transfer::MappedRange::new(&arena_map, 12288, (clear.len() as u64) * 4),
                    release,
                    23,
                    &mappings,
                )
            },
        );
    let mut clear_step = Step::new(
        8,
        &[Node {
            device: 0,
            op: Op::Gpu,
            after: 0,
        }],
        &[],
    );
    assert_eq!(clear_step.post_ready(&mut [&mut clear_device]), Ok(1));
    assert_eq!(clear_device.poll(), Ok(None));
    assert_eq!(owner.memory.free(arena), Err(memory::Error::Busy));
    clear_step.cancel();
    assert!(!clear_step.is_drained());
    unsafe { std::ptr::write_volatile(release.get(), 23) };
    clear_step
        .complete(clear_device.poll().unwrap().unwrap())
        .unwrap();
    assert!(clear_step.is_drained());
    assert_eq!(clear_step.status(), modelos_core::step::Status::Cancelled);
    clear_device.clear_prepared();
    let copy = clear_device.into_channel().ok().unwrap();
    assert_eq!(copy.put(), 2);
    // Lend this SAME inherited copy context to a model Device, retaining its
    // original compute context and charged flight metadata. MMU and releases
    // remain CPU-emulated; no physical GPU overlap is asserted here.
    let mut compute_fifo = [0u64; 4];
    let mut compute_userd = [0u32; 36];
    let mut compute_bell = [0u32; 37];
    let mut compute_pending = [Pending::FREE; 3];
    let compute = unsafe {
        Channel::inherit_engine(
            Aliases {
                fifo: compute_fifo.as_mut_ptr(),
                entries: 4,
                userd: compute_userd.as_mut_ptr(),
                userd_bytes: 144,
                doorbell: compute_bell.as_mut_ptr(),
                doorbell_bytes: 148,
                token: 29,
            },
            core::slice::from_raw_parts_mut(compute_pending.as_mut_ptr(), 3),
            modelos_core::gpu::channel::Engine::Compute,
        )
    }
    .unwrap();
    let mut model = GpuDevice::new(compute);
    let publish = || unsafe {
        Submission::new(
            modelos_core::memory::state::transfer::MappedRange::new(&arena_map, 12288, (clear.len() as u64) * 4),
            release,
            23,
            &mappings,
        )
    };
    model.prepare(publish());
    let mut copy = copy;
    unsafe { std::ptr::write_volatile(release.get(), 0) };
    let prior = Ticket { step: 6, op: 0 };
    unsafe {
        copy.post(
            prior,
            context.arena().address + 12288,
            clear.len() as u32,
            release.get(),
            23,
        )
    }
    .unwrap();
    let mut copy_device = GpuDevice::new(copy).into_channel().err().unwrap();
    assert_eq!(copy_device.channel().put(), 3);
    assert_eq!(copy_device.poll(), Ok(None));
    assert_eq!(unsafe { release.get().read_volatile() }, !23u32);
    assert_eq!(model.channel().engine(), Engine::Compute);
    unsafe { std::ptr::write_volatile(release.get(), 23) };
    assert_eq!(copy_device.poll().unwrap().unwrap().ticket, prior);
    let copy = copy_device.into_channel().ok().unwrap();
    let compute = model.into_channel().ok().unwrap();
    let mut model = GpuDevice::new(copy);
    assert_eq!(compute.put(), 0);
    assert_eq!(model.channel().engine(), Engine::Copy);
    // With no owner-prepared submission, posting after the loan writes no
    // FIFO/USERD/doorbell entry.
    let ticket = modelos_core::step::Ticket { step: 9, op: 0 };
    assert_eq!(
        model.post(
            ticket,
            &Op::Gpu,
            &[]
        ),
        Err(modelos_core::Error::Invalid)
    );
    assert_eq!(model.channel().put(), 3);
    model.prepare(publish());
    unsafe { std::ptr::write_volatile(release.get(), 0) };
    let mut loan_step = Step::new(
        9,
        &[Node {
            device: 0,
            op: Op::Gpu,
            after: 0,
        }],
        &[],
    );
    assert_eq!(loan_step.post_ready(&mut [&mut model]), Ok(1));
    assert_eq!(model.poll(), Ok(None));
    loan_step.cancel();
    model = model.into_channel().err().unwrap();
    assert_eq!(compute.put(), 0);
    assert_eq!(model.channel().engine(), Engine::Copy);
    assert!(!loan_step.is_drained());
    assert_eq!(owner.memory.free(arena), Err(memory::Error::Busy));
    unsafe { std::ptr::write_volatile(release.get(), 23) };
    loan_step
        .complete(model.poll().unwrap().unwrap())
        .unwrap();
    assert_eq!(loan_step.status(), modelos_core::step::Status::Cancelled);
    model.clear_prepared();
    let copy = model.into_channel().ok().unwrap();
    let model = GpuDevice::new(compute);
    assert_eq!(copy.engine(), Engine::Copy);
    assert_eq!(copy.put(), 4);
    assert_eq!(copy.count(), 0);
    assert_eq!(model.channel().engine(), Engine::Compute);
    assert_eq!(model.channel().put(), 0);
    drop(copy);
    drop(model.into_channel().ok().unwrap());
    drop(ram);
    owner.memory.unpin(arena_lease);
    owner.memory.unpin(error_lease);
    owner.memory.unpin(pending_lease);
    owner.unmap(arena_map);
    owner.memory.free(arena).unwrap();
    owner.memory.free(error).unwrap();
    owner.memory.free(pending_object).unwrap();
    println!("native handoff actual Object/pin/Channel/GpuDevice: original1024 FIFO/1023 charged pending/one CAB5 post; simulated bootstrap/MMU/DMA/final SYS release");
}
