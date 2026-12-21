// SPDX-License-Identifier: MIT
//! Boot the real memory, clock, handoff and ELF paths without model or GPU inputs.
#![no_std]
use modelos_core::platform::{entry, envelope, handoff, processor, update::Update};

#[no_mangle]
unsafe extern "C" fn warm_test(page: u64, begin: u64, end: u64, marker: u64) -> ! {
    if cfg!(role_head) { processor::role_core_init(0); }
    entry::admit_memory(page, begin, end).unwrap();
    if cfg!(role_head) { processor::role_start_aps(); } else { processor::init_clock(); }
    let generation = handoff::incoming().map_or(0, |r| r.generation());
    assert_eq!(marker, generation);
    let mut update = Update::discover().expect("missing update device");
    use modelos_core::{disk::nvme_device::Disk, step::Posted::Accepted};
    use modelos_core::{disk::BlockQueue, memory::{Kind, Location, MemoryRegion, Tier}};
    let data = MemoryRegion::allocate_ram(Kind::Program, 4096, 4096).unwrap();
    let dest = Location { tier: Tier::Ram, address: data.address() };
    let mut cache = modelos_core::disk::virtio_blk::ModelDisk::appended_cache(0).unwrap().unwrap();
    let fence = |queue: &mut dyn BlockQueue| loop {
        if let Some(result) = queue.poll().unwrap() { break result.unwrap(); }
    };
    let valid = || core::slice::from_raw_parts(data.pointer(), 4096).iter().all(|&v| v == generation as u8 + 1);
    let _disk = if cfg!(checkpoint) {
        core::ptr::write_bytes(data.pointer(), generation as u8 + 1, 4096);
        assert_eq!(cfg!(split_cache), generation % 2 == 1);
        let chunk = if cfg!(split_cache) { 2048 } else { 4096 };
        for offset in (0..4096).step_by(chunk) {
            assert_eq!(cache.post_write(data.address()+offset, offset, chunk as u32).unwrap(), Accepted);
            fence(&mut cache);
        }
        assert_eq!(cache.post_flush().unwrap(), Accepted);
        fence(&mut cache);
        None
    } else {
        let mut startup = Disk::begin(envelope::role_now_ns()).unwrap();
        let mut disk = loop {
            if let Some(disk) = startup.poll(envelope::role_now_ns()).unwrap() { break disk; }
        };
        assert_eq!(disk.post(generation * 4096, dest, 4096).unwrap(), Accepted);
        fence(&mut disk);
        assert!(valid());
        Some(disk)
    };
    let slots = if cfg!(split_cache) { 8 } else { 4 };
    assert_eq!(modelos_core::net::bring_up(slots, envelope::role_now_ns()), 0);
    use modelos_core::net::stack;
    update.ready(generation, 0, 0);
    let hz = envelope::ticks_per_second();
    let now = envelope::role_now_ns();
    for value in [generation, begin, page, hz, now, processor::execution_counts().0.unwrap() as u64] {
        for byte in value.to_le_bytes() { core::arch::asm!("out 0xe9, al", in("al") byte); }
    }
    if generation == 20 && !cfg!(checkpoint) {
        core::arch::asm!("out 0xf4, eax", in("eax") 0x10, options(noreturn));
    }
    let image = loop {
        if let Some(image) = update.poll() { break image; }
        stack::poll(envelope::role_now_ns()).unwrap();
        if let Some(id) = stack::accept() {
            assert_eq!(stack::write(id, &[generation as u8]).unwrap(), 1);
            stack::close(id).unwrap();
        }
    };
    if cfg!(checkpoint) {
        // Reuse the restored queue, with no device discovery or reinitialization.
        assert!(valid());
        core::ptr::write_bytes(data.pointer(), 0, 4096);
        assert_eq!(cache.post(0, dest, 4096).unwrap(), Accepted);
        fence(&mut cache);
        assert!(valid());
        core::ptr::write_bytes(data.pointer(), 0, 4096);
        modelos_core::log::note(b"WARM_CACHE_VERIFIED generation=", &[(b"", generation)]);
    }
    let next = handoff::prepare(None).unwrap().boot_params();
    update.transferring();
    use modelos_core::platform::update::{stop_io, stop_virtio};
    if cfg!(checkpoint) { stop_virtio() } else { stop_io() }.unwrap();
    processor::stop_aps().unwrap();
    update.sealed();
    image.enter(next)
}
