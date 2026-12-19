// SPDX-License-Identifier: MIT
//! Optional, independently versioned C data export for trusted policy objects.
//! Export `mos_policy_tuning_v1` returning a private writable table. A policy
//! without that symbol manages all of its own settings. The loader validates
//! and snapshots the descriptors once. Only the owner writes the inline
//! `value` slots, between Steps. Hooks read them on entry. Keep these slots
//! separate from any state the policy migrates on replacement.

pub const SYMBOL: &str = "mos_policy_tuning_v1";
pub type Export = extern "C" fn() -> *mut Registration;
pub const MAX_PARAMETERS: usize = 8;

/// Strings are ASCII letters, digits, '-' or '_', zero-padded to their
/// declared width. A full-width string needs no terminator. Bounds are
/// inclusive. Nonempty choice labels give consecutive IDs starting at 1.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Parameter {
    pub name: [u8; 24],
    pub value: i64,
    pub min: i64,
    pub max: i64,
    pub choices: [[u8; 16]; 4],
}

const fn padded<const N: usize>(text: &str) -> [u8; N] {
    let mut bytes = [0; N];
    let mut i = 0;
    while i < text.len() {
        bytes[i] = text.as_bytes()[i];
        i += 1;
    }
    bytes
}

impl Parameter {
    pub const fn integer(name: &str, value: i64, min: i64, max: i64) -> Self {
        Self { name: padded(name), value, min, max, choices: [[0; 16]; 4] }
    }

    pub const fn choice(name: &str, value: i64, labels: &[&str]) -> Self {
        let mut field = Self::integer(name, value, 1, labels.len() as i64);
        let mut i = 0;
        while i < labels.len() {
            field.choices[i] = padded(labels[i]);
            i += 1;
        }
        field
    }
}

/// Fixed layout with no relocatable pointers. Only the first `count`
/// entries are exposed as `policy.<name>` on the Instance tuning route.
#[repr(C)]
pub struct Registration {
    pub bytes: u32,
    pub count: u32,
    pub fields: [Parameter; MAX_PARAMETERS],
}

impl Registration {
    pub const fn new(fields: &[Parameter]) -> Self {
        let mut registration = Self {
            bytes: core::mem::size_of::<Self>() as u32,
            count: fields.len() as u32,
            fields: [Parameter::integer("", 0, 0, 0); MAX_PARAMETERS],
        };
        let mut i = 0;
        while i < fields.len() {
            registration.fields[i] = fields[i];
            i += 1;
        }
        registration
    }
}
