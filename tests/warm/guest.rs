// SPDX-License-Identifier: MIT
//! Boot the real memory, clock, handoff and ELF paths without model or GPU inputs.
#![no_std]
use modelos_core::{net::stack, platform::{entry, envelope, handoff, processor, update::{stop_io, Update}}};

#[no_mangle]
unsafe extern "C" fn warm_test(page: u64, begin: u64, end: u64, marker: u64) -> ! {
    if cfg!(role_head) { processor::role_core_init(0); }
    entry::admit_memory(page, begin, end).unwrap();
    if cfg!(role_head) { processor::role_start_aps(); } else { processor::init_clock(); }
    let generation = handoff::incoming().map_or(0, |r| r.generation());
    assert_eq!(marker, generation);
    let mut update = Update::discover().expect("missing update device");
    use modelos_core::{disk::{nvme_device::Disk, BlockQueue}, memory::{Kind, Location, MemoryRegion, Tier}, step::Posted::Accepted};
    let data = MemoryRegion::allocate_ram(Kind::Program, 8192, 4096).unwrap();
    let mut cache = modelos_core::disk::virtio_blk::ModelDisk::appended_cache(0).unwrap().unwrap();
    let done = |queue: &mut dyn BlockQueue| queue.poll().unwrap().map(Result::unwrap).is_some();
    let valid = |at| core::slice::from_raw_parts(data.pointer().add(at), 4096).iter().all(|&v| v == generation as u8 + 1);
    let read = |queue: &mut dyn BlockQueue, source, at: usize| {
        core::ptr::write_bytes(data.pointer().add(at), 0, 4096);
        let dest = Location { tier: Tier::Ram, address: data.address() + at as u64 };
        assert_eq!(queue.post(source, dest, 4096).unwrap(), Accepted);
    };
    let mut startup = Disk::begin(envelope::role_now_ns()).unwrap();
    let mut disk = loop {
        if let Some(disk) = startup.poll(envelope::role_now_ns()).unwrap() { break disk; }
    };
    read(&mut disk, generation * 4096, 0);
    while !done(&mut disk) {}
    assert!(valid(0));
    if cfg!(checkpoint) {
        assert_eq!(cfg!(split_cache), generation % 2 == 1);
        let chunk = if cfg!(split_cache) { 2048 } else { 4096 };
        for offset in (0..4096).step_by(chunk) {
            assert_eq!(cache.post_write(data.address()+offset, offset, chunk as u32).unwrap(), Accepted);
            while !done(&mut cache) {}
        }
        assert_eq!(cache.post_flush().unwrap(), Accepted);
        while !done(&mut cache) {}
        read(&mut disk, generation * 4096, 4096);
    }
    assert_eq!(modelos_core::net::bring_up(if cfg!(split_cache) { 8 } else { 4 }, envelope::role_now_ns()), 0);
    update.ready(generation, 0, 0);
    for value in [generation, begin, page, envelope::ticks_per_second(), envelope::role_now_ns(),
                  processor::execution_counts().0.unwrap() as u64] {
        for byte in value.to_le_bytes() { core::arch::asm!("out 0xe9, al", in("al") byte); }
    }
    if generation == 20 && !cfg!(checkpoint) {
        core::arch::asm!("out 0xf4, eax", in("eax") 0x10, options(noreturn));
    }
    let image = loop {
        if let Some(image) = update.poll() { break image; }
        stack::poll(envelope::role_now_ns()).unwrap();
        // Keep one NVMe read outstanding across every checkpoint.
        if cfg!(checkpoint) && done(&mut disk) {
            assert!(valid(4096));
            read(&mut disk, generation * 4096, 4096);
        }
        if let Some(id) = stack::accept() {
            assert_eq!(stack::write(id, &[generation as u8]).unwrap(), 1);
            stack::close(id).unwrap();
        }
    };
    if cfg!(checkpoint) {
        // Reuse the restored queues, with no device discovery or reinitialization.
        while !done(&mut disk) {}
        assert!(valid(0) && valid(4096));
        for (queue, source) in [(&mut cache as &mut dyn BlockQueue, 0), (&mut disk, generation * 4096)] {
            read(queue, source, 0);
            while !done(queue) {}
            assert!(valid(0));
        }
        modelos_core::log::note(b"WARM_CACHE_VERIFIED generation=", &[(b"", generation)]);
    }
    let next = handoff::prepare(None).unwrap().boot_params();
    update.transferring();
    stop_io().unwrap();
    processor::stop_aps().unwrap();
    update.sealed();
    image.enter(next)
}
