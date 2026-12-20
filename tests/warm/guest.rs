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
    use modelos_core::{disk::{nvme_device::Disk, BlockQueue}, memory::{Kind, Location, MemoryRegion, Tier}};
    let mut startup = Disk::begin(envelope::role_now_ns()).unwrap();
    let mut disk = loop {
        if let Some(disk) = startup.poll(envelope::role_now_ns()).unwrap() { break disk; }
    };
    let data = MemoryRegion::allocate_ram(Kind::Program, 4096, 4096).unwrap();
    let dest = Location { tier: Tier::Ram, address: data.address() };
    assert_eq!(disk.post(generation * 4096, dest, 4096).unwrap(), modelos_core::step::Posted::Accepted);
    loop { if let Some(result) = disk.poll().unwrap() { result.unwrap(); break; } }
    assert!(core::slice::from_raw_parts(data.pointer(), 4096).iter().all(|&v| v == generation as u8 + 1));
    let _cache = modelos_core::disk::virtio_blk::ModelDisk::appended_cache(0).unwrap().unwrap();
    modelos_core::nic::init(&mut [0; 6]).unwrap();
    update.ready(generation, 0, 0);
    let hz = envelope::ticks_per_second();
    let now = envelope::role_now_ns();
    for value in [generation, begin, page, hz, now, processor::execution_counts().0.unwrap() as u64] {
        for byte in value.to_le_bytes() {
            core::arch::asm!("out 0xe9, al", in("al") byte);
        }
    }
    if generation == 20 {
        core::arch::asm!("out 0xf4, eax", in("eax") 0x10, options(noreturn));
    }
    let image = loop {
        if let Some(image) = update.poll() { break image; }
        core::hint::spin_loop();
    };
    let next = handoff::prepare(None).unwrap().boot_params();
    update.transferring();
    modelos_core::platform::update::stop_io().unwrap();
    processor::stop_aps().unwrap();
    update.sealed();
    image.enter(next)
}
