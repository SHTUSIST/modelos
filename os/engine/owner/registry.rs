// SPDX-License-Identifier: MIT
//! Instance-lifetime metadata in ObjectMemory, serialized by the model owner.
use super::Gpu;
use crate::{
    memory::ObjectId, Error, Image, Instance, InstanceWorkspace,
    InstanceWorkspaceLayout, Policy, Result,
};
use core::{
    mem::{align_of, size_of, MaybeUninit},
    ptr::{addr_of, addr_of_mut, null_mut},
};
struct Entry {
    owner: ObjectId,
    workspace_owner: ObjectId,
    workspace_bytes: u64,
    id: u64,
    image: u64,
    /// Whether the boot made this Instance in its own catalogue order, or a
    /// `copies/post` made it from a source the catalogue already published.
    /// A copy is reported as `native-copy-<id>`, which is the row a scene
    /// that asked for one waits on: a copy carries no model name of its own.
    copy: bool,
    metadata: Metadata,
    next: *mut Entry,
    ready: bool,
    instance: MaybeUninit<Instance<'static>>,
}
/// Class and memory-share intent borrowed alongside the same entry's Instance.
pub struct Metadata {
    pub class: crate::engine::policy::schedule::Class,
    /// This Instance's VRAM share, the table a policy writes (0: none).
    pub vram_share: u64,
    /// Whether the operator set `vram_share`, through creation or the
    /// control route: then the policy leaves it.
    pub vram_share_set: bool,
    /// RAM ledger target in bytes. Live allocations still keep their backing.
    pub ram_share: u64,
    /// An explicit target survives an automatic share publication.
    pub ram_share_set: bool,
}
impl Metadata {
    /// Publish a policy share without overwriting the operator's intent.
    pub fn write_policy_vram_share(&mut self, bytes: u64) -> bool {
        if self.vram_share_set { return false; }
        self.vram_share = bytes;
        true
    }
}
static mut HEAD: *mut Entry = null_mut();
static mut NEXT: u64 = 0;
/// One Instance's identity and live accounting, as management reads it.
#[repr(C)]
pub struct Info {
    pub id: u64,
    pub image: u64,
    pub state: u64,
    pub live: u64,
    /// A `copies/post` Instance rather than one the boot registered.
    pub copy: bool,
}
unsafe fn find(id: u64) -> Result<*mut Entry> {
    let mut p = *addr_of!(HEAD);
    while !p.is_null() {
        if (*p).id == id {
            return Ok(p);
        }
        p = (*p).next;
    }
    Err(Error::Invalid)
}
/// The registered Instance `id` names; `State` if it is not ready.
pub unsafe fn get(id: u64) -> Result<&'static mut Instance<'static>> {
    let p = find(id)?;
    if (*p).ready {
        Ok((*p).instance.assume_init_mut())
    } else {
        Err(Error::State)
    }
}
/// Original logical Instance metadata Object, retained through park/rebind.
/// # Safety
/// The single registry owner excludes concurrent retirement of this entry.
pub(crate) unsafe fn object(id: u64) -> Result<ObjectId> {
    Ok((*find(id)?).owner)
}
/// The model name borrowed from the logical Instance's retained Image.
/// It stays readable after retirement.
pub unsafe fn instance_name(id: u64) -> Result<&'static str> {
    core::str::from_utf8(get(id)?.image().name()).map_err(|_| Error::State)
}
/// Whether `id` is a `copies/post` Instance. `false` for an absent id: a
/// unknown number is not a copy, and the caller's own lookup reports it.
/// # Safety
/// The single registry owner excludes concurrent retirement of the entry.
pub unsafe fn is_copy(id: u64) -> bool {
    match find(id) {
        Ok(p) => (*p).copy,
        Err(_) => false,
    }
}
/// Explicit intent for this logical Instance's next newly assigned channel.
/// The caller is the same serialized registry owner; no channel is replaced.
pub unsafe fn workload_class(id: u64) -> Result<crate::engine::policy::schedule::Class> {
    Ok((*find(id)?).metadata.class)
}
pub unsafe fn set_workload_class(
    id: u64,
    class: crate::engine::policy::schedule::Class,
) -> Result<()> {
    crate::tuning::assign(&mut (*find(id)?).metadata, class, None, None);
    Ok(())
}
/// This Instance's VRAM share (design.md 6, quote 186: each Instance has its
/// own VRAM budget), the table a policy writes; 0 names none. Graph
/// residency reads it before each placement beyond the activation's demand.
pub unsafe fn vram_share(id: u64) -> Result<u64> {
    Ok((*find(id)?).metadata.vram_share)
}
/// The operator's share, set through creation or the control route; it
/// stays his, and the policy never writes over it.
pub unsafe fn set_vram_share(id: u64, bytes: u64) -> Result<()> {
    let meta = &mut (*find(id)?).metadata;
    crate::tuning::assign(meta, meta.class, Some(bytes), None);
    Ok(())
}
/// The share the operator set, if he set one (an explicit 0, no cap,
/// included); `None` while the policy writes it.
#[cfg_attr(not(feature = "kernel"), allow(dead_code))]
pub unsafe fn explicit_vram_share(id: u64) -> Result<Option<u64>> {
    let p = find(id)?;
    Ok((*p).metadata.vram_share_set.then_some((*p).metadata.vram_share))
}
unsafe fn workspace(entry: *mut Entry, image: &Image) -> Result<InstanceWorkspace<'static>> {
    let layout = InstanceWorkspaceLayout::for_image(image)?;
    let id = crate::platform::objects::with_memory(|memory| memory.allocate(crate::memory::Kind::Program, crate::memory::Tier::Ram, layout.bytes as u64, 8))
        .map_err(|_| Error::Engine)?;
    // Publish ownership before binding the workspace; failed admission keeps it reachable.
    (*entry).workspace_owner = id;
    (*entry).workspace_bytes = layout.bytes as u64;
    let raw = crate::platform::objects::ram_cpu_address(id);
    Ok(InstanceWorkspace::bind(layout, raw))
}
unsafe fn free_workspace(p: *mut Entry) -> Result<()> {
    if (*p).workspace_bytes != 0 {
        crate::platform::objects::with_memory(|memory| memory.free((*p).workspace_owner)).map_err(|_| Error::Engine)?;
        (*p).workspace_bytes = 0;
    }
    Ok(())
}
/// Allocate and publish one Instance: metadata, GPU engine and workspace.
/// `copy` marks the Instance a copy of a published source. The flag only
/// decides the name the snapshot reports, so a scene can find the copy it
/// asked for: a copy binds the same Image, and the Image's own name is
/// already the row of the Instance the boot made from it.
pub unsafe fn prepare(
    image: Image,
    policy: Policy,
    copy: bool,
) -> Result<u64> {
    let id = *addr_of!(NEXT) + 1;
    let owner = crate::platform::objects::with_memory(|memory| memory.allocate(crate::memory::Kind::Program, crate::memory::Tier::Ram, size_of::<Entry>() as u64, align_of::<Entry>() as u64))
        .map_err(|_| Error::Engine)?;
    let p = crate::platform::objects::ram_cpu_address(owner).cast::<Entry>();
    addr_of_mut!((*p).owner).write(owner);
    addr_of_mut!((*p).id).write(id);
    addr_of_mut!((*p).workspace_owner).write(ObjectId {
        namespace: 0,
        slot: 0,
    });
    addr_of_mut!((*p).workspace_bytes).write(0);
    addr_of_mut!((*p).image).write(image.key());
    addr_of_mut!((*p).next).write(*addr_of!(HEAD));
    addr_of_mut!((*p).copy).write(copy);
    addr_of_mut!((*p).metadata.class).write(crate::engine::policy::schedule::Class::default());
    addr_of_mut!((*p).metadata.vram_share).write(0);
    addr_of_mut!((*p).metadata.vram_share_set).write(false);
    addr_of_mut!((*p).metadata.ram_share).write(0);
    addr_of_mut!((*p).metadata.ram_share_set).write(false);
    addr_of_mut!((*p).ready).write(false);
    addr_of_mut!(NEXT).write(id);
    let prepared = (|| {
        let storage = workspace(p, &image)?;
        let loaded = alloc::boxed::Box::new(crate::engine::policy::loaded::Policy::new(
            crate::engine::policy::loaded::DEFAULT,
        )?);
        Ok((storage, loaded))
    })();
    let (storage, loaded) = match prepared {
        Ok(prepared) => prepared,
        Err(error) => {
            if free_workspace(p).is_ok() && crate::platform::objects::with_memory(|memory| memory.free(owner)).is_ok() {
                return Err(error);
            }
            // A refused free keeps the same metadata and workspace reachable.
            addr_of_mut!(HEAD).write(p);
            return Err(Error::Engine);
        }
    };
    Instance::loaded_into(
        (*p).instance.as_mut_ptr(),
        id,
        image,
        Gpu::new(),
        policy,
        loaded,
        storage,
    );
    addr_of_mut!((*p).ready).write(true);
    addr_of_mut!(HEAD).write(p);
    Ok(id)
}
/// The Instance whose model name is exactly `name`; `Invalid` when there is
/// none. A scene names its Instance by model (`/modelos/control/park/<name>`)
/// because the number is the registry's, not the scene's.
/// # Safety
/// The single registry owner excludes concurrent retirement of each entry.
pub unsafe fn id_by_name(name: &[u8]) -> Result<u64> {
    let mut p = *addr_of!(HEAD);
    while !p.is_null() {
        let at = (*p).next;
        if (*p).ready {
            if (*p).copy {
                if let Some(digits) = name.strip_prefix(b"native-copy-") {
                    let parsed = digits.iter().try_fold(0u64, |id, byte| {
                        if !byte.is_ascii_digit() {
                            return None;
                        }
                        id.checked_mul(10)?.checked_add(u64::from(*byte - b'0'))
                    });
                    if !digits.is_empty() && parsed == Some((*p).id) {
                        return Ok((*p).id);
                    }
                }
            }
            if (*p).instance.assume_init_ref().image().name() == name {
                return Ok((*p).id);
            }
        }
        p = at;
    }
    Err(Error::Invalid)
}
unsafe fn info(p: *mut Entry) -> Info {
    let (state, live) = if (*p).ready {
        let s = (*p).instance.assume_init_ref();
        (s.state() as u64, s.accounting().live)
    } else {
        (4, 0)
    };
    Info {
        id: (*p).id,
        image: (*p).image,
        state,
        live,
        copy: (*p).copy,
    }
}
/// Every entry in registry order, lending its disjoint metadata and Instance.
pub unsafe fn entries() -> impl Iterator<
    Item = (
        Info,
        &'static mut Metadata,
        Option<&'static mut Instance<'static>>,
    ),
> {
    let mut p = *addr_of!(HEAD);
    core::iter::from_fn(move || {
        if p.is_null() {
            return None;
        }
        let at = p;
        p = (*at).next;
        let info = info(at);
        let instance = (*at).ready.then(|| (*at).instance.assume_init_mut());
        Some((info, &mut (*at).metadata, instance))
    })
}
#[cfg(test)]
#[path = "registry_tests.rs"]
pub(crate) mod tests;
