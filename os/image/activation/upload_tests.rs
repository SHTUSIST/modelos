// SPDX-License-Identifier: MIT
//! Tensor placement and retained upload ownership.
extern crate std;
use super::*;
mod paths {
    extern crate std;
    include!(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/support/paths.rs"));
}

#[test]
fn native_weights_keep_one_va_across_fragmented_and_mixed_tiers_on_wake() {
    use crate::gpu::{page_tables::{PageTables, Quiescent}, simulated::Mmu};
    use crate::memory::state::transfer::MappedRange;
    use crate::memory::{AddressReservations, Location, Range};
    use std::collections::BTreeMap;
    for share in [0, 4_219_469_824] {
        let (image, _, _) = paths::image_directory(&paths::native_image("8b"));
        let directory = image.native.unwrap();
        let [weight_source, rotary_source] = [0, 1].map(|i| image.tensors.extent(i).unwrap());
        let targets = [weight_source, rotary_source].map(|r| super::super::large(r.bytes).unwrap());
        assert_eq!(targets[0], 0x3d0800000);
        let (total, free, largest) = (0x7dc000000u64, 0x6f26c5000u64, 0x38ce00000u64);
        let mut memory = memory::ObjectMemory::<128, 256>::new(181);
        memory.add_range(Tier::Vram, Range { address: LARGE, bytes: total }).unwrap();
        memory.add_range(Tier::Ram, Range { address: 1 << 30, bytes: 64 << 30 }).unwrap();
        let first = memory.allocate(Kind::Tensor, Tier::Vram, largest, LARGE).unwrap();
        let neighbor = memory.allocate(Kind::Tensor, Tier::Vram, total - free, 4096).unwrap();
        memory.free(first).unwrap();
        let stats = memory.stats(Tier::Vram);
        assert_eq!((stats.free_bytes, stats.largest_free), (free, largest));
        let [metadata, command] = [(); 2].map(|_| memory.allocate(Kind::Program, Tier::Ram, 4096, 4096).unwrap());
        let asks = Upload::part_targets(targets, if share == 0 { u64::MAX } else { share }, [true; 2]);
        let vram = asks[0].1.bytes;
        let (weights, count) = memory::state::kv::reserve_extents(&mut memory, Tier::Vram, Kind::Tensor, vram, LARGE).unwrap();
        let ids = if vram == targets[0] {
            assert_eq!(count, 2);
            [weights[0].unwrap(), weights[1].unwrap()]
        } else {
            assert_eq!((count, vram), (1, 7 * crate::gpu::page_tables::BACKING_SPAN));
            [weights[0].unwrap(), memory.allocate(Kind::Tensor, Tier::Ram, targets[0] - vram, LARGE).unwrap()]
        };
        let seam = memory.get(ids[0]).unwrap().bytes;
        assert_eq!(seam, if share == 0 { largest } else { vram });
        assert!(ids.iter().all(|&id| memory.get(id).unwrap().kind == Kind::Tensor));
        let (rotary, count) = memory::state::kv::reserve_extents(&mut memory, Tier::Vram, Kind::Tensor, targets[1], LARGE).unwrap();
        assert_eq!(count, 1);
        let rotary = rotary[0].unwrap();
        let managed = Range { address: 1 << 30, bytes: 64 << 30 };
        let root = Location { tier: Tier::Ram, address: 0x1000 };
        let mut tables = PageTables::<128>::new_in(root, managed, Tier::Ram);
        let mut addresses = AddressReservations::<128>::new(managed).unwrap();
        let mut hw = Mmu::default();
        let objects = ids.map(|id| memory.get(id).unwrap());
        let quiet = unsafe { Quiescent::after_work_fence() };
        for _wake in 0..2 {
            let mut leases = [None; 2];
            crate::gpu::device::space::reserve_run(
                &mut addresses, &mut tables, &mut memory, &mut hw, &objects, LARGE, &mut leases,
            ).unwrap();
            let mut maps = std::vec::Vec::new();
            for (id, lease) in ids.into_iter().zip(leases) {
                let lease = lease.unwrap();
                let mapping = tables.map(&mut memory, &mut hw, id, lease.range.address, &quiet)
                    .unwrap().finish(&mut tables, &mut hw).ok().unwrap();
                assert_eq!(memory.free(id), Err(memory::Error::Busy), "original mapping pin holds its extent");
                maps.push(mapping);
            }
            let rotary_va = addresses.reserve(targets[1], LARGE).unwrap();
            maps.push(tables.map(&mut memory, &mut hw, rotary, rotary_va.range.address, &quiet)
                .unwrap().finish(&mut tables, &mut hw).ok().unwrap());
            let more = [&maps[1]];
            assert_eq!(maps[1].virtual_address(), maps[0].virtual_address() + maps[0].bytes());
            let parts = [
                MappedPart { source: weight_source, mapping: &maps[0], more: &more },
                MappedPart { source: rotary_source, mapping: &maps[2], more: &[] },
            ];
            let binding = crate::image::NativeBinding::new(directory, &parts);
            assert_eq!(binding.mappings().count(), 3);
            for tensor in (0..directory.metadata().tensor_count).map(|i| directory.tensor(i)) {
                assert_eq!(binding.mapped(tensor).unwrap().bytes(), tensor.bytes);
            }
            // Emulate CE bytes across the seam using the actual Copy plans and PTE walk.
            let source = memory.allocate(Kind::Tensor, Tier::Ram, 12288, 4096).unwrap();
            let source_address = memory.get(source).unwrap().location.address + 4096;
            let [source_map, alias] = [(); 2].map(|_| {
                let va = addresses.reserve(12288, 4096).unwrap().range.address;
                tables.map(&mut memory, &mut hw, source, va, &quiet).unwrap().finish(&mut tables, &mut hw).ok().unwrap()
            });
            assert!(target_spans(MemoryRegion::mapped(&source_map, 4096, 8192), &[&alias], 4096)
                .all(|(source, mut target)| {
                    let movement = unsafe { memory.copy_range(&source, &mut target) };
                    movement.object().location == movement.destination()
                }));
            tables.unmap(&mut memory, &mut hw, alias, &quiet).ok().unwrap()
                .finish(&mut tables, &mut hw).ok().unwrap().release(&mut memory);
            let targets = [&maps[0], &maps[1]];
            let mut moves = target_spans(MemoryRegion::mapped(&source_map, 4096, 8192), &targets, seam - 4096)
                .map(|(source, mut target)| (unsafe { memory.copy_range(&source, &mut target) },
                    CopyOperands::chunks(source.address(), target.address(), source.bytes(), u32::MAX as u64)))
                .collect::<alloc::vec::Vec<_>>();
            assert_eq!(moves.len(), 2);
            assert_eq!(moves.iter().map(|m| m.0.object().bytes).sum::<u64>(), 8192);
            let input: std::vec::Vec<u8> = (0..8192).map(|i| (i % 251) as u8).collect();
            let mut device_bytes = BTreeMap::new();
            for (movement, copies) in &mut moves {
                let copy = copies.next().unwrap();
                assert_eq!(copy.bytes as u64, movement.object().bytes);
                assert!(copies.next().is_none());
                assert_eq!(hw.translate(root, copy.source).unwrap(), movement.object().location);
                assert_eq!(hw.translate(root, copy.destination).unwrap(), movement.destination());
                let from = (movement.object().location.address - source_address) as usize;
                for i in 0..movement.object().bytes as usize {
                    device_bytes.insert(movement.destination().address + i as u64, input[from + i]);
                }
            }
            let range = MappedRange::over(&maps[0], &more, seam - 4096, 8192);
            for (i, byte) in input.iter().enumerate() {
                let physical = hw.translate(root, range.address() + i as u64).unwrap();
                assert_eq!(physical.tier, if i < 4096 { Tier::Vram } else { objects[1].location.tier });
                assert_eq!(device_bytes[&physical.address], *byte);
            }
            assert_eq!(memory.get(neighbor).unwrap().bytes, total - free);
            tables.unmap(&mut memory, &mut hw, source_map, &quiet).ok().unwrap()
                .finish(&mut tables, &mut hw).ok().unwrap().release(&mut memory);
            memory.free(source).unwrap();
            drop(binding);
            for mapping in maps.into_iter().rev() {
                tables.unmap(&mut memory, &mut hw, mapping, &quiet).ok().unwrap()
                    .finish(&mut tables, &mut hw).ok().unwrap().release(&mut memory);
            }
            assert_eq!(ids.map(|id| memory.get(id).unwrap()), objects, "park keeps the original backing until its owner releases it");
        }
        for id in ids.into_iter().chain([rotary, metadata, command, neighbor]) {
            memory.free(id).unwrap();
        }
    }
}

#[test]
fn parts_go_to_vram_while_the_share_leaves_room_and_to_ram_after() {
    let chunk = crate::gpu::page_tables::BACKING_SPAN;
    let (a, b) = (4 * chunk, 2 * LARGE);
    for (share, vram) in [(0, [0, 0]), (u64::MAX, [a, b]), (a+b, [a, b]), (a+b-1, [a, 0]),
        (a-1, [3 * chunk, b]), (chunk, [chunk, 0]), (chunk-1, [0, b]), (b-1, [0, 0])] {
        for aligned in [true, false] {
            let asks = Upload::part_targets([a, b], share, [aligned; 2]);
            assert_eq!(asks.map(|(tier, _)| tier), [Tier::Vram, Tier::Ram, Tier::Vram, Tier::Ram]);
            assert_eq!(asks.map(|(_, ask)| ask.bytes),
                [vram[0], if aligned { 0 } else { a-vram[0] }, vram[1], if aligned { 0 } else { b-vram[1] }]);
        }
    }
}
