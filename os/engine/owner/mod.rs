// SPDX-License-Identifier: MIT
//! Serialized Instance ports over the one runtime registry.
use crate::engine::{objects::*, policy::batch::ReadySnapshot};
/// The step engine a registered Instance drives.
pub use crate::step::Gpu;
impl<'a> Gpu<'a> {
    pub fn set_placement(&mut self, table: crate::engine::policy::abi::Placement) {
        self.planned_slot = None;
        self.table = table;
        if let Some(native) = self.native.as_mut() {
            native.set_placement(table)
        }
    }
    pub fn prepare_step(
        &mut self,
        mut slot: crate::model::program::SlotLease<'a, 'a>,
        order: crate::engine::policy::batch::RowPolicy,
        work: &mut [Work], ready: &mut [crate::engine::policy::batch::ReadyRequest],
        policy: &mut crate::engine::policy::loaded::Policy,
        inputs: &crate::engine::policy::loaded::Inputs,
    ) -> Result<()> {
        let native = self.native.as_mut().unwrap();
        let Some(batch) = policy.order(ready, work, order)? else { return Ok(()) };
        let (phase, count, first) = (if ready[..batch.len as usize].iter().any(|r| r.work.position < r.work.count) { Phase::Prefill } else { Phase::Decode }, batch.len as usize, batch.first as usize);
        self.program_planner.as_mut().unwrap().row_limits = [batch.order.budget.decode_batch, batch.order.budget.prefill_batch, batch.order.max_batch];
        let ready = &mut ready[..count];
        policy.draft(&mut **native, ready, inputs);
        let (demand_count, budget) = native
            .program_facts(phase, ready, &mut self.program_demands, &mut self.program_limits)?;
        let snapshot = ReadySnapshot {
            ready_requests: ready,
            pass_demands: &self.program_demands[..demand_count],
        };
        let selected = self.program_planner.as_mut().unwrap().plan_next(&snapshot, budget)?.select(work, ready);
        if selected == 0 { return Ok(()); }
        let first = if work[..selected].iter().any(|w| w.handle.slot as usize == first) {
            first
        } else { work[0].handle.slot as usize };
        native.prepare_program_step(phase, &work[..selected], self.program_planner.as_ref().unwrap().intent(), &mut slot)?;
        self.planned_slot = Some((phase, first, slot));
        Ok(())
    }
    pub fn channel(&self) -> i32 {
        self.native
            .as_ref()
            .map_or(-1, |native| native.queue_id() as i32)
    }
    pub fn start_prefix_restore(
        &mut self,
        w: Work,
        prompt: &[u32],
        scope: u64,
    ) -> Result<PrefixRestore> {
        let ticket = self.serial + 1;
        let result = self.prefix.start_restore(w, prompt, scope, ticket)?;
        if matches!(result, PrefixRestore::Pending(_)) {
            self.serial = ticket;
        }
        Ok(result)
    }


}
pub(crate) mod loading;
pub use registry::instance_name;
/// Instance-lifetime registry, serialized by the model owner.
pub mod registry;


/// The first live Instance, or `None` while none is registered.
///
/// A caller serving the boot's Image uses the registry's existing order.
pub unsafe fn first_instance() -> Option<u64> {
    registry::entries().next().map(|(info, _, _)| info.id)
}

/// Create an Instance from the Image alone: no C context, no source copy.
///
/// The boot knows three things about the Image - its header, its directory
/// and the bytes its weights occupy - and those are every word the envelope,
/// the identity and the name need. `weights` is what the model's weights
/// occupy in each tier; a caller that has parsed the model knows it.
///
/// # Safety
/// Serialized owner; a fresh registry entry is Activating until its own
/// activation completes. Runtime creation uses this same registration path.
pub unsafe fn create_from_image(
    envelope: &crate::image::Envelope,
    name: &[u8],
    weights: u64,
    policy: Policy,
    copy: bool,
) -> Result<u64> {
    let image = Image::declared(envelope, weights)?.named(name)?;
    registry::prepare(image, policy, copy)
}


/// Retire the Instance; `State` while any request is still live.
pub unsafe fn stop_for(instance: u64) -> Result<()> {
    let s = registry::get(instance)?;
    if s.accounting().live != 0 {
        return Err(Error::State);
    }
    if s.state() == InstanceState::Ready {
        s.quiesce()?;
    }
    s.retire()
}
/// Flush every registered Instance's cached prefixes, which is what the
/// SGLang dialect's `POST /flush_cache` means to a single-service boot.
///
/// A C-era build served exactly one Instance and flushed it. A registry with
/// several Instances is flushed across all of them, so a client that resets
/// the cache before a batch gets one answer covering what it can address. An
/// Instance that is not `Ready` has nothing cached to hide and is skipped;
/// any other refusal is the caller's error.
pub unsafe fn flush_all_prefixes() -> Result<()> {
    for (_, _, instance) in registry::entries() {
        match instance.map_or(Ok(()), |instance| instance.flush_prefix()) {
            Ok(()) | Err(Error::State) => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

/// Catalogue source geometry published for control clients.
pub use crate::image::activation::registration::Source;

/// The sources whose Instance has been associated, in catalogue order.
pub fn sources() -> impl Iterator<Item = &'static Source> {
    unsafe { (&*core::ptr::addr_of!(loading::QUEUE)).images.iter().filter_map(|image| image.geometry.as_ref()) }
}

/// Existing Instance lifecycle commands, serialized by the serving owner.
#[derive(Clone, Copy)]
pub enum Management {
    State,
    Park,
    Activate,
    FlushPrefix,
}
/// Issue or inspect a placement operation. Success reports its CURRENT state;
/// accepting a command never reports an outstanding MMU/disk copy as complete.
pub fn manage(id: u64, action: Management) -> Result<registry::Info> {
    unsafe {
        let instance = registry::get(id)?;
        match action {
            Management::State => (),
            Management::FlushPrefix => instance.flush_prefix()?,
            Management::Park => match instance.state() {
                InstanceState::Ready => {
                    if !instance.park_idle()? {
                        crate::log::note(b"ROLE_PARK refused instance=", &[(b"", id),
                            (b" live=", instance.accounting().live), (b" step=", u64::from(instance.step_in_flight())),
                            (b" kv_move=", u64::from(instance.kv_placement)), (b" placement=", instance.placement_request().map_or(0, |p| p.ticket))]);
                        return Err(Error::State);
                    }
                }
                InstanceState::Drained => {
                    instance.park()?;
                }
                InstanceState::Parking | InstanceState::Retained => (),
                _ => return Err(Error::State),
            },
            Management::Activate => match instance.state() {
                InstanceState::Restoring | InstanceState::Ready => (),
                // An unloaded Instance keeps its entry, as the C's single
                // service did: its `0` state is "unloaded", not "gone", and the
                // scene reads that row before it loads again. `activate`
                // reloads it and posts the same resident placement a parked
                // model uses.
                InstanceState::Retained | InstanceState::Retired => instance.activate()?,
                _ => return Err(Error::State),
            },
        }
        Ok(registry::Info {
            id,
            image: instance.image().key(),
            state: instance.state() as u64,
            live: instance.accounting().live,
            copy: registry::is_copy(id),
        })
    }
}

#[cfg(test)]
#[path = "budget_tests.rs"]
mod budget_tests;
#[cfg(test)]
#[path = "loading_tests.rs"]
mod loading_tests;

/// Load, relocate and attach a policy shared object to a registered
/// Instance (`server::http::Route::PolicyObject`), between Steps.
///
/// The object is what the control port's body carried: built against
/// `policy::abi`, exporting `mos_policy_version` and `mos_policy`. While a
/// Flight holds the Instance's tables the object waits for that Step's fence
/// (the last element is false); a refusal retains nothing.
///
/// # Safety
/// The owner core runs this between two engine passes, so the registry entry
/// is live and no Flight is being posted for it on another core.
pub unsafe fn attach_policy(
    instance: u64,
    bytes: &[u8],
) -> crate::Result<(u64, u32, crate::engine::policy::abi::Placement, bool)> {
    let live = registry::get(instance)?;
    let object = match crate::engine::policy::loaded::Policy::new(bytes) {
        Ok(policy) => alloc::boxed::Box::new(policy),
        Err(error) => {
            live.updates.rejected()?;
            return Err(error);
        }
    };
    let size = object.bytes() as u64;
    let version = object.version();
    let installed = live.attach_policy(object)?;
    Ok((size, version, live.policy_table(), installed))
}
