// SPDX-License-Identifier: MIT
//! The prefix tier's one disk medium: the Image owner probes and admits the
//! cache disk appended after the catalogue's devices, and the engine sizes
//! each registered Store's RAM from its Instance's RAM share
//! and rotates that one medium among the Stores that ask for it. Memory
//! keeps every disk Object.
use super::*;
use crate::{disk::virtio_blk::ModelDisk, memory::{tier::Medium, Tier}};

impl Owner {
    /// Probe the appended cache once, then rotate its original medium among
    /// enabled Stores. Disk Objects remain owned by ObjectMemory.
    pub(in crate::engine) unsafe fn poll_prefix(&mut self) {
        if !self.cache_probed && self.retained_activations.is_some() && !self.system_ptr.is_null() {
            let catalogue = (&*self.system_ptr).catalogue();
            let mut after = 0;
            for index in 0..catalogue.segment_count() {
                if let Ok(segment) = catalogue.segment(index) {
                    after = after.max(segment.device).max(segment.source_device);
                }
            }
            self.cache_probed = true;
            let cache = match u16::try_from(after)
                .map_err(|_| crate::Error::Invalid)
                .and_then(|ordinal| ModelDisk::appended_cache(ordinal))
            {
                Ok(cache) => cache,
                Err(error) => {
                    crate::log::note(b"ROLE_PREFIX_CACHE probe_failed code=", &[(b"", error as u64)]);
                    None
                }
            };
            if let Some(queue) = cache {
                let bytes = queue.bytes();
                match crate::platform::objects::with_memory(|memory| {
                    Medium::admit(
                        queue,
                        crate::memory::Range {
                            address: 2 << 48,
                            bytes,
                        },
                        memory,
                        4 << 20,
                    )
                }) {
                    Ok(medium) => {
                        crate::log::note(b"ROLE_PREFIX_CACHE admitted bytes=", &[(b"", bytes as u64)]);
                        self.prefix_bytes = medium.namespace_bytes();
                        self.prefix_medium = Some(medium);
                    }
                    Err(error) => {
                        crate::log::note(b"ROLE_PREFIX_CACHE refused code=", &[(b"", error as u64)]);
                    }
                }
            }
        }
        for (info, _, instance) in crate::engine::owner::registry::entries() {
            let Some(instance) = instance else {
                continue;
            };
            if !instance.engine.prefix.enabled() {
                continue;
            }
            if instance.state() == crate::InstanceState::Ready {
                // Size this Store from its Instance's ledger share; every
                // frame still reserves the original ObjectMemory bytes.
                let id = info.id;
                let store = instance.engine.prefix.ram_bytes();
                let room = crate::platform::objects::with_memory(|m| {
                    m.ram_share(id).map_or(0, |_| m.cache_room(id, 0, store))
                }).min(instance.limits.prefix_bytes);
                instance.engine.prefix.share(room);
                let shed = if store > room {
                    instance.shed_prefix(room)
                } else {
                    Ok(0)
                };
                instance.set_prefix_ram(room);
                if shed.is_err() || matches!(shed, Ok(freed) if freed != 0) {
                    // The serial line is the guest's; a host test has none.
                    #[cfg(all(target_os = "none", not(test)))]
                    {
                        let (name, value): (&[u8], u64) = match shed {
                            Ok(freed) => (b" shed=", freed),
                            Err(error) => (b" shed_refused=", error as u64),
                        };
                        crate::log::note(
                            b"ROLE_PREFIX_RAM share instance=",
                            &[(b"", id), (b" bytes=", room), (b" held=", store), (name, value)],
                        );
                    }
                }
            }
            instance.engine.prefix.set_capacity(Tier::Disk, self.prefix_bytes);
            if self.prefix_medium.is_none() {
                self.prefix_medium = instance.engine.prefix.lend_cache();
            }
        }
        let Some(medium) = self.prefix_medium.as_ref() else {
            return;
        };
        // Round-robin only among Stores asking for this medium. A Store can
        // retain disk Snapshots while another uses the same admitted namespace;
        // the canonical ObjectMemory still owns every distinct disk extent.
        // Save the first waiter before the cursor for wraparound; the cursor
        // itself comes last, regardless of numeric ID or prepended entries.
        let mut first = None;
        let mut after = medium.instance == 0;
        let mut selected = None;
        for (info, _, instance) in crate::engine::owner::registry::entries() {
            if let Some(instance) = instance.filter(|instance| instance.engine.prefix.needs_cache()) {
                if after {
                    selected = Some((info.id, instance));
                    break;
                }
                if first.is_none() { first = Some((info.id, instance)); }
            }
            after |= info.id == medium.instance;
        }
        if let Some((id, instance)) = selected.or(first) {
            let Some(medium) = self.prefix_medium.take() else {
                return;
            };
            match instance.engine.prefix.bind_cache(medium, id) {
                Ok(()) => {
                    crate::log::note(b"ROLE_PREFIX_CACHE bound instance=", &[(b"", id as u64)]);
                }
                Err((_, medium)) => self.prefix_medium = Some(medium),
            }
        }
    }
}
