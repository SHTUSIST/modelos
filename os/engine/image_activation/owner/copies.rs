// SPDX-License-Identifier: MIT
//! Original copy contexts shared by model transfers, prefix migration,
//! and counter epochs on the same owner pass.
use crate::{
    gpu::{
        copy::{Lease, Pool, Taken},
        device::{channels::Channels, counter_clear::Clear, space::Space},
    },
    Error, Result,
};
use alloc::{boxed::Box, vec::Vec};

pub(crate) struct Copies {
    pub(crate) pool: Box<Pool<'static>>,
    pending: Vec<Taken<'static>>,
    clear: Option<Box<Clear>>,
    pub(super) clear_lease: Option<Lease<'static>>,
    pub(super) block: Option<Box<crate::gpu::device::kv_move::BlockMove>>,
    pub(super) block_request: Option<u64>,
    // Remember observation time, so a shorter half-life also shortens an
    // existing wait. An absolute deadline can outlive a restored setting.
    last_scan: Option<u64>,
}
impl Copies {
    pub(super) fn new() -> Self {
        Self {
            pool: Box::new(Pool::serving()),
            pending: Vec::new(),
            clear: None,
            clear_lease: None,
            block: None,
            block_request: None,
            last_scan: None,
        }
    }
    /// # Safety
    /// The startup owner retains this immovable Box for every registered
    /// Instance, including failed users, through reset.
    pub(super) unsafe fn pool(&self) -> &'static Pool<'static> {
        &*(&*self.pool as *const Pool<'static>)
    }

    /// # Safety
    /// Serialized with the actual retained registry and private Space. No
    /// nominal role or replay flag supplies the private address-space proof.
    pub(super) unsafe fn collect(
        &mut self,
        channels: &mut Channels<'static>,
        space: &mut Space<'_>,
    ) {
        for _ in 0..channels.len() {
            let Ok(taken) = channels.take_copy() else {
                break;
            };
            self.pending.push(taken);
        }
        let pool = self.pool();
        let mut at = 0;
        while at < self.pending.len() {
            if !space
                .channel_shares_root(self.pending[at].rm_handle)
                .unwrap_or(false)
            {
                at += 1;
                continue;
            }
            let taken = self.pending.remove(at);
            let id = taken.id;
            pool.install(taken);
            crate::log::note(b"ROLE_COPY_POOL channel=", &[(b"", id as u64)]);
        }
    }
    pub(super) unsafe fn counter(&mut self, space: &mut Space<'_>) -> Result<bool> {
        if self
            .clear
            .as_ref()
            .is_some_and(|clear| clear.failed().is_some())
        {
            return Ok(false);
        }
        // A later block request cannot suspend an accepted clear's drainage.
        if self.clear_lease.is_none() {
            if self.block.is_some() || self.block_request.is_some() || space.counter_armed() {
                return Ok(false);
            }
            let clear = &self.clear;
            let Some(mut lease) = self.pool().take_matching(true, |taken| {
                clear.as_ref().is_none_or(|clear| clear.can_bind())
                    && space
                        .channel_allocation(taken.rm_handle)
                        .is_some_and(|a| a.privileged_methods())
            }) else {
                return Ok(false);
            };
            let taken = lease.take().ok_or(Error::State)?;
            self.clear_lease = Some(lease);
            if let Some(clear) = self.clear.as_mut() {
                clear.bind(taken);
            } else {
                self.clear = Some(Box::new(Clear::new(taken)));
            }
        }
        let clear = self.clear.as_mut().ok_or(Error::State)?;
        let progress = clear.poll(space)?;
        if let Some(taken) = clear.take_idle() {
            // A Clear is bound only after storing its pool lease above.
            let mut held = self.clear_lease.take().unwrap();
            held.restore(taken.channel);
            if let Err(held) = held.release() { self.clear_lease = Some(held); return Err(Error::State) }
        }
        Ok(progress)
    }
    pub(super) unsafe fn place_blocks(
        &mut self, images: &mut super::super::Retained,
    ) -> Result<bool> {
        if self.block.is_some() { return Ok(false) }
        let now = crate::platform::envelope::now_ns();
        let kv = crate::tuning::KV_PLACEMENT.get() == 1 && self.last_scan.is_none_or(|last| {
            now.saturating_sub(last) >= crate::memory::access::half_life_ns()
        });
        if self.block_request.is_none() {
            self.block_request = images.block_placement(None, kv).map(|row| row.0);
            if kv { self.last_scan = Some(now); }
        }
        let Some(id) = self.block_request else { return Ok(false) };
        let instance = crate::engine::owner::registry::get(id)?;
        instance.kv_placement = true;
        instance.engine.planned_slot = None;
        if instance.step_in_flight() || instance.needs_poll() || !instance.engine.prefix.is_idle()
            || instance.engine.native.as_ref().is_some_and(|native| !native.is_idle()) { return Ok(false) }
        // Only this fenced publication consumes the table. Samples observed
        // while the predecessor drained can change both heat and the choice.
        let Some((_, mapping, tier)) = images.block_placement(Some(id), crate::tuning::KV_PLACEMENT.get() == 1) else {
            instance.kv_placement = false;
            self.block_request = None;
            return Ok(false);
        };
        let previous = unsafe { crate::platform::objects::with_memory(|memory| memory.act_for(id)) };
        let result = crate::gpu::device::kv_move::BlockMove::begin(id, mapping, tier, self.pool());
        unsafe { crate::platform::objects::with_memory(|memory| memory.act_for(previous)) };
        self.block_request = None;
        match result {
            Ok(Some(block)) => { self.block = Some(block); self.last_scan = None; Ok(true) }
            Ok(None) => { instance.kv_placement = false; Ok(false) }
            Err(error) => { instance.kv_placement = false; Err(error) }
        }
    }
}
