// SPDX-License-Identifier: MIT
//! Native weights survive an uninterrupted GPU handoff only while their
//! original physical bytes are intact. No old object ids or mappings cross.
use super::{body::Body, upload::Upload};
use crate::{
    engine::image_activation::Resident,
    memory::{state::kv::{reserve_extents, KV_EXTENTS}, Kind, ObjectId, ObjectMemory, Range, Tier},
    platform::objects,
};
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

const LARGE: u64 = 2 << 20;
const VERSION: u64 = u64::from_le_bytes(*b"MOSWGT01");
const WORDS: usize = 10;
// A submitted training program may write any bound parameter. Its output
// no longer has an immutable disk origin, even if the job was cancelled.
static TRAINED: AtomicBool = AtomicBool::new(false);
pub(crate) fn training_submitted() { TRAINED.store(true, Relaxed); }
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

static REUSED_BYTES: AtomicU64 = AtomicU64::new(0);
static READ_BYTES: AtomicU64 = AtomicU64::new(0);

pub(crate) fn bytes() -> (u64, u64) {
    (REUSED_BYTES.load(Relaxed), READ_BYTES.load(Relaxed))
}

// A reservation can be retried many times. Count a miss only once the
// native Body has actually fenced its final disk transfer.
pub(super) unsafe fn loaded(bytes: u64) {
    if objects::with_memory(|m| m.preserved_vram.is_some()) {
        MISSES.fetch_add(1, Relaxed);
        READ_BYTES.fetch_add(bytes, Relaxed);
    }
}

/// Native admissions satisfied by retained VRAM and those falling back to disk.
pub(crate) fn stats() -> (u64, u64) {
    (HITS.load(Relaxed), MISSES.load(Relaxed))
}

// Version one has exactly two immutable payload banks and only VRAM targets.
// Program bytes come from the new metadata, never from this record.
fn identity(body: &Body) -> Option<[[u64; 6]; 2]> {
    let d = body.directory();
    let crate::image::ModelSource::Native { image } = body.segment else { return None };
    if !body.is_native() || d.tensors.banks() != 2 || d.program_banks() != 0
        || d.controls().banks() != 0 { return None; }
    let mut source = [[0; 6]; 2];
    for (i, key) in source.iter_mut().enumerate() {
        let bank = d.tensors.bank(i as u32);
        if bank.tier != 1 || bank.count != 1 || d.tensors.span(bank.first).offset != 0 { return None; }
        let range = d.tensors.extent(i as u32).ok()?;
        if range.bytes != bank.bytes { return None; }
        *key = [image.device.into(), image.sector, image.bytes, i as u64, range.offset, range.bytes];
    }
    Some(source)
}

/// Export only completed, still-mapped pairs. The caller has drained every
/// reader, halted placement, and keeps the same read-only disks attached.
pub(crate) unsafe fn export(words: &mut [u64], owners: &[Resident]) {
    if words.len() < 2 { return; }
    words[..2].copy_from_slice(&[VERSION, 0]);
    if TRAINED.load(Relaxed) { return; }
    let mut used = 2;
    'owner: for owner in owners {
        let (Some(body), Some(upload)) = (&owner.body, &owner.upload) else { continue };
        let Some(source) = identity(body) else { continue };
        if upload.completed_step().is_err() || upload.target_counts.iter().any(|&n| n == 0 || n > KV_EXTENTS) {
            continue;
        }
        let mut at = used;
        for (part, tensor) in upload.tensor_parts().iter().enumerate() {
            let mut offset = 0;
            for mapping in core::iter::once(tensor.mapping).chain(tensor.more.iter().copied()) {
                let Ok(obj) = objects::with_memory(|m| m.get(mapping.object())) else { continue 'owner };
                if obj.kind != Kind::Tensor || obj.location.tier != Tier::Vram
                    || mapping.object_offset() != 0 || mapping.bytes() != obj.bytes {
                    continue 'owner;
                }
                let Some(row) = words.get_mut(at..at + WORDS) else { break 'owner };
                row[..6].copy_from_slice(&source[part]);
                row[6..].copy_from_slice(&[offset, owner.instance, obj.location.address, obj.bytes]);
                offset += obj.bytes;
                at += WORDS;
            }
            if super::large(source[part][5]) != Ok(offset) { continue 'owner; }
        }
        used = at;
    }
    words[1] = ((used - 2) / WORDS) as u64;
}

fn decode(words: &[u64]) -> Option<Vec<(Range, [u64; 8])>> {
    let [VERSION, count, data @ ..] = words else { return None };
    let rows = data.get(..usize::try_from(*count).ok()?.checked_mul(WORDS)?)?;
    let mut result = Vec::new();
    result.try_reserve_exact(rows.len() / WORDS).ok()?;
    for row in rows.chunks_exact(WORDS) {
        let range = Range { address: row[8], bytes: row[9] };
        range.end().ok()?;
        if range.address % LARGE != 0 || range.bytes % LARGE != 0
            || row[3] > 1 || row[4].checked_add(row[5])? > row[2]
            || row[6].checked_add(range.bytes)? > super::large(row[5]).ok()? {
            return None;
        }
        result.push((range, row[..8].try_into().ok()?));
    }
    Some(result)
}

/// After heap setup, before the new image writes any VRAM. Only import from
/// a trusted predecessor with unchanged read-only disks and GPU ownership.
pub(crate) unsafe fn import(words: &[u64]) {
    let saved = Some(decode(words).unwrap_or_default());
    let old = objects::with_memory(|m| core::mem::replace(&mut m.preserved_vram, saved));
    drop(old);
}

// Snapshot the candidate before reserving. The allocator invalidates provenance
// even for a grant that is later returned or a Move that is eventually aborted.
fn claim<const O: usize, const R: usize>(
    m: &mut ObjectMemory<O, R>, source: [[u64; 6]; 2], bytes: [u64; 2], held: &mut Vec<(usize, ObjectId)>,
) -> bool {
    let Some(saved) = &m.preserved_vram else { return false };
    let mut plan = [[Range::EMPTY; KV_EXTENTS]; 2];
    let mut counts = [0; 2];
    let Some((_, first)) = saved.iter().find(|(_, key)| key[..6] == source[0] && key[6] == 0)
        else { return false };
    for part in 0..2 {
        let mut offset = 0;
        for &(range, key) in saved.iter().filter(|(_, key)| key[7] == first[7] && key[..6] == source[part]) {
            if counts[part] == KV_EXTENTS || offset != key[6] { return false; }
            plan[part][counts[part]] = range;
            counts[part] += 1;
            offset += range.bytes;
        }
        if offset != bytes[part] || super::large(source[part][5]) != Ok(offset) { return false; }
    }
    for part in 0..2 {
        if let Ok((ids, count)) = reserve_extents(m, Tier::Vram, Kind::Tensor, bytes[part], LARGE) {
            held.extend(ids.into_iter().flatten().map(|id| (part, id)));
            if count == counts[part] && ids.iter().flatten().enumerate().all(|(i, &id)| {
                let expected = plan[part][i];
                m.get(id).is_ok_and(|o| o.location.address == expected.address && o.bytes == expected.bytes)
            }) { continue; }
        }
        // These fresh grants have no pins, mappings or work yet.
        for (_, id) in held.drain(..) { m.free(id).unwrap(); }
        return false;
    }
    true
}

/// Decide before any weight read is issued. A hit already owns both targets,
/// so Upload only needs fresh mappings and a channel for the new Code stage.
pub(super) unsafe fn reuse(body: &mut Body) -> bool {
    let Some(empty) = objects::with_memory(|m| m.preserved_vram.as_ref().map(Vec::is_empty)) else {
        return false;
    };
    let retained = (|| {
        if empty { return None; }
        let source = identity(body)?;
        let asks = Upload::room_asks(body).ok()?;
        let bytes = [asks[0].1.bytes, asks[2].1.bytes];
        body.inherited.try_reserve_exact(2 * KV_EXTENTS).ok()?;
        objects::with_memory(|m| claim(m, source, bytes, &mut body.inherited))
            .then_some(source[0][5] + source[1][5])
    })();
    let Some(bytes) = retained else { return false };
    REUSED_BYTES.fetch_add(bytes, Relaxed);
    HITS.fetch_add(1, Relaxed);
    true
}

#[cfg(test)]
#[test]
fn warm_weights_need_intact_exact_disk_placement_and_two_fenced_parts() {
    let mut memory = ObjectMemory::<16, 16>::new(3);
    memory.add_range(Tier::Vram, Range { address: LARGE, bytes: 8 * LARGE }).unwrap();
    let source = [[9, 17, 8*LARGE, 0, 513, LARGE-3], [9, 17, 8*LARGE, 1, LARGE+513, 8]];
    let rows = [VERSION, 2, 9,17,8*LARGE,0,513,LARGE-3,0,2,LARGE,LARGE,
        9,17,8*LARGE,1,LARGE+513,8,0,2,2*LARGE,LARGE];
    let take = |m: &mut ObjectMemory<16,16>, s, b| {
        let mut held = Vec::with_capacity(32);
        claim(m, s, b, &mut held).then_some(held)
    };
    for bad in [0,1,2,3,4,5] {
        let mut other = source;
        other[0][bad] += 1;
        memory.preserved_vram = decode(&rows);
        assert!(take(&mut memory, other, [LARGE; 2]).is_none());
    }
    assert!(take(&mut memory, source, [LARGE, 0]).is_none());
    for bad in [0, 1, 8, 10, 11, 19, 20, 21, 22] {
        let mut changed = rows;
        if bad == 22 { changed[20] += LARGE; } else { changed[bad] += 1; }
        memory.preserved_vram = decode(&changed);
        assert!(take(&mut memory, source, [LARGE; 2]).is_none());
        assert_eq!(memory.stats(Tier::Vram).allocated_bytes, 0);
    }
    memory.preserved_vram = decode(&rows);
    let claim = take(&mut memory, source, [LARGE; 2]).unwrap();
    assert_eq!(memory.stats(Tier::Vram).allocated_bytes, 2*LARGE);
    for (_, id) in claim { memory.free(id).unwrap(); }
    assert!(take(&mut memory, source, [LARGE; 2]).is_none());
    memory.preserved_vram = decode(&rows);
    memory.add_range(Tier::Ram, Range { address: LARGE, bytes: LARGE }).unwrap();
    let ram = memory.allocate(Kind::Tensor, Tier::Ram, LARGE, LARGE).unwrap();
    let movement = memory.begin_move(ram, Tier::Vram, LARGE).unwrap();
    memory.abort_move(movement).ok().unwrap();
    assert!(take(&mut memory, source, [LARGE; 2]).is_none());
    memory.preserved_vram = decode(&rows);
    let other = memory.allocate(Kind::Program, Tier::Vram, 1, 1).unwrap();
    memory.free(other).unwrap();
    assert!(take(&mut memory, source, [LARGE; 2]).is_none());
}
