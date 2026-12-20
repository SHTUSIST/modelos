// SPDX-License-Identifier: MIT
//! The serving owner validates a whole tuning request before publishing any
//! change. Only the fixed-size scalar values are staged, never a Step or a device.
use crate::{
    disk::weights::LANES,
    engine::{
        owner::registry::{self, Metadata},
        policy::{abi::tuning::EXTENDED_PARAMETERS, knobs, schedule::Class},
    },
    server::http::{ordinal, Buffer},
    Error, Instance, Policy, Result, StepBudget,
};
use core::{
    fmt::{self, Write},
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
};

pub(crate) static READ_LANES: AtomicUsize = AtomicUsize::new(LANES);
pub(crate) static INGRESS: AtomicUsize = AtomicUsize::new(32);
pub(crate) static EGRESS: AtomicUsize = AtomicUsize::new(32);

/// Consumers can only read the controls. Every writable cell, its descriptor,
/// and its allowed interval appear together in the shared table below.
pub(crate) struct Setting(AtomicUsize);
impl Setting {
    pub(crate) fn get(&self) -> usize { self.0.load(Relaxed) }
}

const PER_PASS: usize = crate::gpu::device::events::PER_PASS;
const MILLIS: usize = (u64::MAX / 1_000_000) as usize;
pub(crate) static ADMISSION: Setting = Setting(AtomicUsize::new(1));
pub(crate) static WAKE: Setting = Setting(AtomicUsize::new(1));
pub(crate) static RECLAIM: Setting = Setting(AtomicUsize::new(1));
pub(crate) static RAM: Setting = Setting(AtomicUsize::new(1));
pub(crate) static VRAM: Setting = Setting(AtomicUsize::new(1));
pub(crate) static HALF_LIFE: Setting = Setting(AtomicUsize::new(
    (crate::memory::access::HALF_LIFE_NS / 1_000_000) as usize,
));
pub(crate) static FAULT_BATCH: Setting = Setting(AtomicUsize::new(PER_PASS));

pub(crate) static POOL_RESERVE: Setting = Setting(AtomicUsize::new(crate::memory::tier::POOL_RESERVE as usize));
pub(crate) static RECORD_RESERVE: Setting = Setting(AtomicUsize::new(64));

pub(crate) static NAGLE: Setting = Setting(AtomicUsize::new(0));
pub(crate) static ACK_DELAY: Setting = Setting(AtomicUsize::new(0));
pub(crate) static CONGESTION: Setting = Setting(AtomicUsize::new(1));
pub(crate) static KV_PLACEMENT: Setting = Setting(AtomicUsize::new(
    if cfg!(feature = "no-counter-placement") { 2 } else { 1 },
));
pub(crate) static COPY: Setting = Setting(AtomicUsize::new(
    if crate::gpu::copy::Table::configured().independent { 1 } else { 2 },
));

struct Shared {
    name: &'static str,
    cell: &'static AtomicUsize,
    min: usize,
    max: usize,
    applies: &'static str,
    choices: &'static [&'static str],
}
impl Shared {
    const fn limit(name: &'static str, cell: &'static AtomicUsize, max: usize, applies: &'static str) -> Self {
        Self { name, cell, min: 1, max, applies, choices: &[] }
    }
    const fn policy(name: &'static str, setting: &'static Setting, choices: &'static [&'static str], applies: &'static str) -> Self {
        Self { name, cell: &setting.0, min: 1, max: choices.len(), applies, choices }
    }
    fn read(&self) -> Field {
        Field::new(self.name, self.cell.load(Relaxed) as i128, self.min as i128, self.max as i128, self.applies)
            .choices(self.choices)
    }
}

const SHARED: [Shared; 17] = [
    Shared::limit("disk.read_lanes", &READ_LANES, LANES, "new-read"),
    Shared::limit("net.ingress", &INGRESS, 32, "next-poll"),
    Shared::limit("net.egress", &EGRESS, 32, "next-poll"),
    Shared { min: 0, ..Shared::limit("net.nagle", &NAGLE.0, 1, "next-connection") },
    Shared { min: 0, ..Shared::limit("net.ack_delay_ms", &ACK_DELAY.0, 500, "next-connection") },
    Shared::policy("net.congestion", &CONGESTION, &["reno", "cubic"], "next-connection"),
    Shared::policy("kv.placement", &KV_PLACEMENT, &["counters", "disabled"], "block-selection"),
    Shared::policy("gpu.copy", &COPY, &["independent", "compute"], "new-lease"),
    Shared::policy("admission.policy", &ADMISSION, &["deadline", "slot"], "next-admission"),
    Shared::policy("wake.policy", &WAKE, &["defer", "eager"], "next-admission"),
    Shared::policy("reclaim.policy", &RECLAIM, &["prefixes_first", "pool_first"], "ram-reclaim"),
    Shared::policy("budget.ram", &RAM, &["measured", "equal"], "share-publication"),
    Shared::policy("budget.vram", &VRAM, &["measured", "equal"], "share-publication"),
    Shared { min: 0, ..Shared::limit("budget.pool_reserve_bytes", &POOL_RESERVE.0, usize::MAX, "expert-sizing") },
    Shared { min: 0, ..Shared::limit("reclaim.record_reserve", &RECORD_RESERVE.0, crate::platform::objects::OBJECTS, "idle-reclaim") },
    Shared::limit("kv.half_life_ms", &HALF_LIFE.0, MILLIS, "heat-read"),
    Shared::limit("gpu.fault_batch", &FAULT_BATCH.0, PER_PASS, "fault-retry"),
];

/// Defaults for new admissions and the next planning pass of one Instance.
#[derive(Clone, Copy)]
pub(crate) struct Limits {
    pub step: StepBudget,
    pub deadline_ms: u64,
    pub interval_ms: u64,
    pub prefix_bytes: u64,
}

impl Limits {
    pub fn new(bounds: crate::Envelope) -> Self {
        Self {
            step: StepBudget {
                prefill_tokens: bounds.prefill_quantum,
                prefill_batch: bounds.max_batch,
                decode_batch: bounds.max_batch,
            },
            deadline_ms: 1000,
            interval_ms: 50,
            prefix_bytes: u64::MAX,
        }
    }
}

// Numeric choices belong to this protocol, independent of Rust discriminants
// and the zero-based policy ABI.
const POLICIES: [Policy; 3] = [Policy::RoundRobin, Policy::Deadline, Policy::Lru];
const CLASSES: [Class; 2] = [Class::Latency, Class::Batch];

struct Field {
    name: &'static str,
    value: i128,
    min: i128,
    max: i128,
    applies: &'static str,
    choices: &'static [&'static str],
    changed: bool,
}
impl Field {
    fn new(name: &'static str, value: i128, min: i128, max: i128, applies: &'static str) -> Self {
        Self { name, value, min, max, applies, choices: &[], changed: false }
    }

    fn choices(mut self, choices: &'static [&'static str]) -> Self {
        self.choices = choices;
        self
    }

    fn stage(&mut self, raw: &str) -> Result<()> {
        let value = if raw == "-1" { -1 } else { ordinal(raw.as_bytes()).ok_or(Error::Invalid)? as i128 };
        if self.changed || !(self.min..=self.max).contains(&value) {
            return Err(Error::Invalid);
        }
        self.value = value;
        self.changed = true;
        Ok(())
    }

    fn write(&self, out: &mut Buffer<'_>, scope: &str) -> fmt::Result {
        write!(
            out,
            "\"{}\":{{\"value\":{},\"min\":{},\"max\":{},\"scope\":\"{}\",\"applies\":\"{}\"",
            self.name, self.value, self.min, self.max, scope, self.applies
        )?;
        match self.name {
            "policy" => {
                out.write_str(",\"choices\":{")?;
                for (i, policy) in POLICIES.iter().enumerate() {
                    if i != 0 {
                        out.write_char(',')?;
                    }
                    write!(out, "\"{}\":\"{}\"", i + 1, policy.name().to_str().unwrap())?;
                }
                out.write_char('}')?;
            }
            "class" => {
                write!(out, ",\"choices\":{{\"1\":\"{}\",\"2\":\"{}\"}}", CLASSES[0].name(), CLASSES[1].name())?
            }
            _ if !self.choices.is_empty() => {
                out.write_str(",\"choices\":{")?;
                for (i, label) in self.choices.iter().enumerate() {
                    if i != 0 { out.write_char(',')?; }
                    write!(out, r#""{}":"{}""#, i + 1, label)?;
                }
                out.write_char('}')?;
            }
            _ => {}
        }
        out.write_char('}')
    }
}

// A 24-byte name, three signed decimal i64s, four 16-byte labels and
// framing fit in 320 bytes. Two mappings share the response with the built-ins and live table.
const _: () = assert!(crate::server::stage::OUTPUT_BYTES >= 8192 + 2 * EXTENDED_PARAMETERS * 320);

fn write_registered(out: &mut Buffer<'_>, scope: &str, registered: &knobs::Knobs) -> fmt::Result {
    for field in registered.fields() {
        write!(out, r#","{scope}.{}":{{"value":{},"min":{},"max":{},"scope":"{scope}","applies":"next-hook""#,
            knobs::text(&field.name), field.value, field.min, field.max)?;
        if field.choices[0][0] != 0 {
            out.write_str(r#","choices":{"#)?;
            for (i, label) in field.choices.iter().take_while(|label| label[0] != 0).enumerate() {
                if i != 0 { out.write_char(',')?; }
                write!(out, r#""{}":"{}""#, i + 1, knobs::text(label))?;
            }
            out.write_char('}')?;
        }
        out.write_char('}')?;
    }
    Ok(())
}

type Target = (&'static mut Metadata, &'static mut Instance<'static>);

/// The management routes borrow metadata and engine from the same entry.
/// Safety: only the serialized owner may borrow the registry.
pub(crate) unsafe fn target(id: u64) -> Result<Target> {
    let (_, metadata, instance) = registry::entries().find(|(info, _, _)| info.id == id).ok_or(Error::Invalid)?;
    Ok((metadata, instance.ok_or(Error::State)?))
}

fn instance_fields((meta, instance): &Target) -> [Field; 16] {
    let table = instance.configured_placement;
    let limits = instance.limits;
    let bounds = instance.image().bounds();
    let policy = POLICIES.iter().position(|p| *p == instance.policy).unwrap() + 1;
    let class = CLASSES.iter().position(|c| *c == meta.class).unwrap() + 1;
    let ms = MILLIS as i128;
    [
        Field::new("policy", policy as i128, 1, POLICIES.len() as i128, "next-step"),
        Field::new("class", class as i128, 1, CLASSES.len() as i128, "schedule-and-new-channel"),
        Field::new("vram_share", meta.vram_share as i128, 0, u64::MAX as i128, "placement"),
        Field::new("vram_auto", (!meta.vram_share_set) as i128, 0, 1, "placement"),
        Field::new("ram_share", meta.ram_share as i128, 0, u64::MAX as i128, "share-publication"),
        Field::new("ram_auto", (!meta.ram_share_set) as i128, 0, 1, "share-publication"),
        Field::new("pcie_num", table.pcie_num as i128, -1, 256, "flash-step"),
        Field::new("ram_keep", table.ram_keep as i128, 0, 256, "flash-placement"),
        Field::new("prefill", table.prefill as i128, 0, 1, "flash-step"),
        Field::new("tail_skip", table.tail_skip as i128, 0, 8, "flash-single-decode"),
        Field::new(
            "prefill_tokens",
            limits.step.prefill_tokens as i128,
            1,
            bounds.prefill_quantum as i128,
            "next-step",
        ),
        Field::new("prefill_batch", limits.step.prefill_batch as i128, 1, bounds.max_batch as i128, "next-step"),
        Field::new("decode_batch", limits.step.decode_batch as i128, 1, bounds.max_batch as i128, "next-step"),
        Field::new("deadline_ms", limits.deadline_ms as i128, 1, ms, "new-request"),
        Field::new("interval_ms", limits.interval_ms as i128, 1, ms, "new-request"),
        Field::new("prefix_bytes", limits.prefix_bytes as i128, 0, u64::MAX as i128, "prefix-poll"),
    ]
}

/// Shared by the old named selector and the numeric control. A named selection
/// restores the policy defaults. A tuning patch preserves unrelated fields.
pub(crate) fn select(
    instance: &mut Instance<'_>,
    policy: Policy,
    table: crate::policy::abi::Placement,
) -> Result<()> {
    if instance.step_in_flight() {
        return Err(Error::State);
    }
    instance.engine.set_placement(table);
    instance.configured_placement = table;
    instance.updates.reconfigure(table);
    instance.policy = policy;
    Ok(())
}

/// Named compatibility routes use the same metadata publication as a patch.
pub(crate) fn assign(meta: &mut Metadata, class: Class, share: Option<u64>, auto: Option<bool>) {
    meta.class = class;
    if let Some(bytes) = share {
        meta.vram_share = bytes;
        meta.vram_share_set = true;
    }
    if let Some(enabled) = auto {
        meta.vram_share_set = !enabled;
    }
}

fn apply((meta, instance): &mut Target, fields: &[Field], patch: &knobs::Patch) -> Result<()> {
    let mut limits = instance.limits;
    let mut policy = instance.policy;
    let mut table = instance.configured_placement;
    let mut class = meta.class;
    let mut share = None;
    let mut auto = None;
    let mut ram_share = None;
    let mut ram_auto = None;
    let mut placement = false;
    for f in fields.iter().filter(|f| f.changed) {
        let v = f.value;
        match f.name {
            "policy" => {
                policy = POLICIES[v as usize - 1];
                table.lru = policy.placement().lru;
            }
            "class" => class = CLASSES[v as usize - 1],
            "vram_share" => share = Some(v as u64),
            "vram_auto" => auto = Some(v != 0),
            "ram_share" => ram_share = Some(v as u64),
            "ram_auto" => ram_auto = Some(v != 0),
            "pcie_num" => table.pcie_num = v as i32,
            "ram_keep" => table.ram_keep = v as u32,
            "prefill" => table.prefill = v as u32,
            "tail_skip" => table.tail_skip = v as u32,
            "prefill_tokens" => limits.step.prefill_tokens = v as u32,
            "prefill_batch" => limits.step.prefill_batch = v as usize,
            "decode_batch" => limits.step.decode_batch = v as usize,
            "deadline_ms" => limits.deadline_ms = v as u64,
            "interval_ms" => limits.interval_ms = v as u64,
            "prefix_bytes" => limits.prefix_bytes = v as u64,
            _ => return Err(Error::Invalid),
        }
        placement |= matches!(f.name, "policy" | "pcie_num" | "ram_keep" | "prefill" | "tail_skip");
    }
    if (auto == Some(true) && share.is_some()) || (ram_auto == Some(true) && ram_share.is_some()) {
        return Err(Error::Invalid);
    }
    let private = patch.iter().any(Option::is_some);
    if private && instance.updates.queued != 0 {
        return Err(Error::State);
    }
    if placement {
        select(instance, policy, table)?;
    } else if limits.step != instance.limits.step || private {
        if instance.step_in_flight() {
            return Err(Error::State);
        }
        // Discard a prepared successor without changing a loaded policy's table.
        instance.engine.set_placement(instance.policy_table());
    }
    // No fallible operation remains. Publish into the same mapping we validated.
    instance.loaded.knobs.publish(patch);
    instance.limits = limits;
    assign(meta, class, share, auto);
    if let Some(bytes) = ram_share {
        meta.ram_share = bytes;
        meta.ram_share_set = true;
    }
    if let Some(enabled) = ram_auto {
        meta.ram_share_set = !enabled;
    }
    Ok(())
}

/// Safety: the caller is the serving owner and holds no registry borrow.
pub(crate) unsafe fn control(
    out: &mut Buffer<'_>, id: Option<u64>, body: Option<&[u8]>, mut live: Option<&mut crate::engine::Live>,
) -> fmt::Result {
    let mut global = SHARED.each_ref().map(Shared::read);
    let mut priority = live.as_ref().map(|engine| {
        Field::new("schedule.priority", if engine.schedule_table.priority { 1 } else { 2 }, 1, 2,
                   "schedule-and-new-channel").choices(&["enabled", "low"])
    });
    let result = (|| -> Result<_> {
        let mut owner = id.map(|id| target(id)).transpose()?;
        let mut local = owner.as_ref().map(instance_fields);
        if let Some(body) = body {
            let text = core::str::from_utf8(body).map_err(|_| Error::Invalid)?;
            let mut patch = [None; EXTENDED_PARAMETERS];
            let mut scheduler = [None; EXTENDED_PARAMETERS];
            for pair in text.split('&') {
                let (name, raw) = pair.split_once('=').ok_or(Error::Invalid)?;
                if let Some(key) = name.strip_prefix("policy.") {
                    let (_, instance) = owner.as_ref().ok_or(Error::Invalid)?;
                    instance.loaded.knobs.stage(&mut patch, key, raw)?;
                    continue;
                }
                if let Some(key) = name.strip_prefix("owner.") {
                    let engine = live.as_ref().ok_or(Error::Invalid)?;
                    if engine.owner.replacing() { return Err(Error::State); }
                    engine.owner.knobs.stage(&mut scheduler, key, raw)?;
                    continue;
                }
                global
                    .iter_mut()
                    .chain(priority.iter_mut())
                    .chain(local.iter_mut().flatten())
                    .find(|f| f.name == name)
                    .ok_or(Error::Invalid)?
                    .stage(raw)?;
            }
            if let (Some(owner), Some(fields)) = (&mut owner, &local) {
                apply(owner, fields, &patch)?;
            }
            // No fallible operation remains. Publish the descriptor and its own
            // backing cell together, independent of the order of the request.
            if let Some(engine) = live.as_deref_mut() {
                engine.owner.knobs.publish(&scheduler);
                if let Some(field) = priority.as_ref().filter(|p| p.changed) {
                    engine.set_priority(field.value == 1);
                }
            }
            for (field, setting) in global.iter().zip(&SHARED) {
                if field.changed {
                    setting.cell.store(field.value as usize, Relaxed);
                }
            }
            local = owner.as_ref().map(instance_fields);
        }
        Ok((local, owner.map(|(_, instance)| instance)))
    })();
    let (local, state) = match result {
        Ok(fields) => fields,
        Err(error) => return write!(out, "{{\"accepted\":false,\"error\":{}}}", error as u32),
    };
    out.write_str("{\"accepted\":true,\"parameters\":{")?;
    for (i, field) in global.iter().chain(priority.iter()).chain(local.iter().flatten()).enumerate() {
        if i != 0 {
            out.write_char(',')?;
        }
        field.write(out, if i < global.len() + usize::from(priority.is_some()) { "global" } else { "instance" })?;
    }
    if let Some(engine) = live {
        write_registered(out, "owner", &engine.owner.knobs)?;
    }
    if let Some(instance) = &state {
        write_registered(out, "policy", &instance.loaded.knobs)?;
    }
    out.write_char('}')?;
    if let Some(instance) = state {
        let (table, busy) = (instance.policy_table(), instance.step_in_flight());
        write!(
            out,
            r#","step_in_flight":{busy},"placement":{{"lru":{},"pcie_num":{},"pcie_auto":{},"prefill":{},"tail_skip":{},"ram_keep":{}}}"#,
            table.lru, table.pcie_num, table.pcie_auto, table.prefill, table.tail_skip, table.ram_keep
        )?;
    }
    out.write_char('}')
}
