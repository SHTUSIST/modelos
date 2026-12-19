// SPDX-License-Identifier: MIT
//! The serving owner validates a whole tuning request before publishing any
//! change. Only the fixed-size scalar values are staged, never a Step or a device.
use crate::{
    disk::weights::LANES,
    engine::{
        owner::registry::{self, Metadata},
        policy::{abi::tuning::MAX_PARAMETERS, knobs, schedule::Class},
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
    changed: bool,
}
impl Field {
    fn new(name: &'static str, value: i128, min: i128, max: i128, applies: &'static str) -> Self {
        Self { name, value, min, max, applies, changed: false }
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
            _ => {}
        }
        out.write_char('}')
    }
}

// A 24-byte name, three signed decimal i64s, four 16-byte labels and
// framing fit in 320 bytes. Leave 4 KiB for built-ins and the live table.
const _: () = assert!(crate::server::stage::OUTPUT_BYTES >= 4096 + MAX_PARAMETERS * 320);

fn write_registered(out: &mut Buffer<'_>, registered: &knobs::Knobs) -> fmt::Result {
    for field in registered.fields() {
        write!(out, r#","policy.{}":{{"value":{},"min":{},"max":{},"scope":"policy","applies":"next-hook""#,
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

fn instance_fields((meta, instance): &Target) -> [Field; 14] {
    let table = instance.configured_placement;
    let limits = instance.limits;
    let bounds = instance.image().bounds();
    let policy = POLICIES.iter().position(|p| *p == instance.policy).unwrap() + 1;
    let class = CLASSES.iter().position(|c| *c == meta.class).unwrap() + 1;
    let ms = (u64::MAX / 1_000_000) as i128;
    [
        Field::new("policy", policy as i128, 1, POLICIES.len() as i128, "next-step"),
        Field::new("class", class as i128, 1, CLASSES.len() as i128, "schedule-and-new-channel"),
        Field::new("vram_share", meta.vram_share as i128, 0, u64::MAX as i128, "placement"),
        Field::new("vram_auto", (!meta.vram_share_set) as i128, 0, 1, "placement"),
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

fn apply((meta, instance): &mut Target, fields: &[Field], patch: &knobs::Patch) -> Result<()> {
    let mut limits = instance.limits;
    let mut policy = instance.policy;
    let mut table = instance.configured_placement;
    let mut class = meta.class;
    let mut share = None;
    let mut auto = None;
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
    if auto == Some(true) && share.is_some() {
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
    meta.class = class;
    if let Some(bytes) = share {
        meta.vram_share = bytes;
        meta.vram_share_set = true;
    }
    if let Some(enabled) = auto {
        meta.vram_share_set = !enabled;
    }
    Ok(())
}

/// Safety: the caller is the serving owner and holds no registry borrow.
pub(crate) unsafe fn control(out: &mut Buffer<'_>, id: Option<u64>, body: Option<&[u8]>) -> fmt::Result {
    let mut global = [
        Field::new("disk.read_lanes", READ_LANES.load(Relaxed) as i128, 1, LANES as i128, "new-read"),
        Field::new("net.ingress", INGRESS.load(Relaxed) as i128, 1, 32, "next-poll"),
        Field::new("net.egress", EGRESS.load(Relaxed) as i128, 1, 32, "next-poll"),
    ];
    let result = (|| -> Result<_> {
        let mut owner = id.map(|id| target(id)).transpose()?;
        let mut local = owner.as_ref().map(instance_fields);
        if let Some(body) = body {
            let text = core::str::from_utf8(body).map_err(|_| Error::Invalid)?;
            let mut patch = [None; MAX_PARAMETERS];
            for pair in text.split('&') {
                let (name, raw) = pair.split_once('=').ok_or(Error::Invalid)?;
                if let Some(key) = name.strip_prefix("policy.") {
                    let (_, instance) = owner.as_ref().ok_or(Error::Invalid)?;
                    instance.loaded.knobs.stage(&mut patch, key, raw)?;
                    continue;
                }
                global
                    .iter_mut()
                    .chain(local.iter_mut().flatten())
                    .find(|f| f.name == name)
                    .ok_or(Error::Invalid)?
                    .stage(raw)?;
            }
            if let (Some(owner), Some(fields)) = (&mut owner, &local) {
                apply(owner, fields, &patch)?;
            }
            for (field, setting) in global.iter().zip([&READ_LANES, &INGRESS, &EGRESS]) {
                if field.changed {
                    setting.store(field.value as usize, Relaxed);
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
    for (i, field) in global.iter().chain(local.iter().flatten()).enumerate() {
        if i != 0 {
            out.write_char(',')?;
        }
        field.write(out, if i < global.len() { "global" } else { "instance" })?;
    }
    if let Some(instance) = &state {
        write_registered(out, &instance.loaded.knobs)?;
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
