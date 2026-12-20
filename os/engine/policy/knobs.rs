// SPDX-License-Identifier: MIT
//! Validate an optional tuning export once per mapping. The control path
//! stages scalar values against an owner-held copy of the validated schema.
use super::abi::tuning::{self, Parameter, Registration, EXTENDED_PARAMETERS};
use crate::{Error, Result};
use alloc::boxed::Box;
use core::{mem::size_of, ptr};
use elf_loader::RelocatedDylib;

/// Require a single writable PT_LOAD segment as well as the mapped span.
/// Neither the address nor either end may wrap around the address space.
pub(super) fn writable(object: &RelocatedDylib<'static>, address: usize, bytes: usize) -> bool {
    let Some(offset) = address.checked_sub(object.base()) else { return false };
    let Some(end) = offset.checked_add(bytes) else { return false };
    bytes != 0 && address.checked_add(bytes).is_some() && end <= object.map_len()
        && object.phdrs().iter().any(|segment| {
            segment.p_type == 1 && segment.p_flags & 2 != 0 && offset >= segment.p_vaddr as usize
                && segment.p_vaddr.checked_add(segment.p_memsz).is_some_and(|limit| end <= limit as usize)
        })
}

/// Only validated names and labels enter the unescaped HTTP representation.
fn valid(bytes: &[u8]) -> bool {
    let n = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    n != 0 && bytes[..n].iter().all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
        && bytes[n..].iter().all(|&b| b == 0)
}

pub(crate) fn text(bytes: &[u8]) -> &str {
    let n = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    core::str::from_utf8(&bytes[..n]).unwrap()
}

fn validate(fields: &[Parameter]) -> Result<()> {
    for (i, field) in fields.iter().enumerate() {
        if !valid(&field.name) || fields[..i].iter().any(|f| f.name == field.name)
            || !(field.min..=field.max).contains(&field.value) {
            return Err(Error::Invalid);
        }
        let mut count = 0;
        for (index, label) in field.choices.iter().enumerate() {
            if *label == [0; 16] { continue; }
            if index != count || !valid(label) || field.choices[..index].contains(label) {
                return Err(Error::Invalid);
            }
            count += 1;
        }
        if count != 0 && (field.min != 1 || field.max != count as i64) {
            return Err(Error::Invalid);
        }
    }
    Ok(())
}

pub(crate) type Patch = [Option<i64>; EXTENDED_PARAMETERS];

pub(crate) struct Knobs {
    fields: Box<[Parameter]>,
    slots: *mut Parameter,
    start: usize,
    bytes: usize,
}

impl Knobs {
    /// # Safety
    /// The trusted object implements the versioned export contract. The owner
    /// keeps this mapping live until its Knobs are replaced or dropped and
    /// serializes all writes with calls into the object.
    pub(super) unsafe fn load(object: &RelocatedDylib<'static>, export: &str) -> Result<Self> {
        let extended = match export {
            tuning::SYMBOL => tuning::EXTENDED_SYMBOL,
            tuning::SCHEDULE_SYMBOL => tuning::EXTENDED_SCHEDULE_SYMBOL,
            _ => return Err(Error::Invalid),
        };
        if let Some(symbol) = object.get::<tuning::Export<EXTENDED_PARAMETERS>>(extended) {
            return Self::register(object, symbol());
        }
        if let Some(symbol) = object.get::<tuning::Export>(export) {
            return Self::register(object, symbol());
        }
        Ok(Self { fields: Box::default(), slots: ptr::null_mut(), start: 0, bytes: 0 })
    }

    unsafe fn register<const N: usize>(
        object: &RelocatedDylib<'static>, data: *mut Registration<N>,
    ) -> Result<Self> {
        let bytes = size_of::<Registration<N>>();
        if !data.is_aligned() || !writable(object, data as usize, bytes) {
            return Err(Error::Invalid);
        }
        let registration = &*data;
        if registration.bytes as usize != bytes { return Err(Error::Invalid); }
        let fields = registration.fields.get(..registration.count as usize).ok_or(Error::Invalid)?;
        validate(fields)?;
        Ok(Self {
            fields: fields.into(), slots: ptr::addr_of_mut!((*data).fields).cast(),
            start: data as usize, bytes,
        })
    }

    /// A policy must keep mutable migration state disjoint from tuning.
    /// The caller already checked that the state range lies in its mapping.
    pub(super) fn overlaps(&self, address: usize, bytes: usize) -> bool {
        self.bytes != 0 && address < self.start + self.bytes
            && self.start < address.saturating_add(bytes)
    }

    pub(crate) fn fields(&self) -> &[Parameter] {
        &self.fields
    }

    pub(crate) fn stage(&self, patch: &mut Patch, name: &str, raw: &str) -> Result<()> {
        let index = self.fields.iter().position(|f| text(&f.name) == name).ok_or(Error::Invalid)?;
        let field = &self.fields[index];
        let value = raw.parse::<i64>().map_err(|_| Error::Invalid)?;
        if raw.starts_with('+') || patch[index].is_some() || !(field.min..=field.max).contains(&value) {
            return Err(Error::Invalid);
        }
        patch[index] = Some(value);
        Ok(())
    }

    /// Called only after every field in the joint request passed validation.
    pub(crate) fn publish(&mut self, patch: &Patch) {
        for (i, field) in self.fields.iter_mut().enumerate() {
            if let Some(value) = patch[i] {
                field.value = value;
                // Safety: all slots are inline, in the checked writable export.
                unsafe { ptr::addr_of_mut!((*self.slots.add(i)).value).write(value) };
            }
        }
    }

    /// Rebinding the same object keeps its settings, never its old pointers.
    pub(super) fn copy_from(&mut self, previous: &Self) -> Result<()> {
        if self.fields.len() != previous.fields.len() { return Err(Error::Invalid); }
        let mut patch = [None; EXTENDED_PARAMETERS];
        for (i, (new, old)) in self.fields.iter().zip(previous.fields()).enumerate() {
            if (Parameter { value: old.value, ..*new }) != *old { return Err(Error::Invalid); }
            patch[i] = Some(old.value);
        }
        self.publish(&patch);
        Ok(())
    }
}
