// SPDX-License-Identifier: MIT
//! Compiled OS implementations and the host operations that reach them.
//!
//! Dependencies are conservative links between modules in a serving image,
//! including ABI calls, optional features and the tuning and warm boot paths.
//! They can be cyclic. A linked group stays in one image. The host orders
//! reversible changes by the adapters' own prerequisites in eval/units.py.
//! A patch changes registered inputs only. Replace targets a loaded hook,
//! never Rust module text. Check the live schema and rollback support before
//! each operation. Empty actions require rebuilding the image for a change.

pub use crate::OS_UNITS as ALL;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Action {
    Patch(&'static str),
    Replace(&'static str),
}

pub struct Unit {
    pub name: &'static str,
    pub dependencies: &'static [&'static str],
    pub actions: &'static [Action],
}

pub fn find(name: &str) -> Option<&'static Unit> {
    ALL.iter().find(|unit| unit.name == name)
}

// Generate the actual module bindings and the registry together. Resolving
// dependencies through the local enum rejects references to non-Units.
macro_rules! units {
    (@action patch($target:ident)) => { $crate::unit::Action::Patch(stringify!($target)) };
    (@action replace($target:ident)) => { $crate::unit::Action::Replace(stringify!($target)) };
    ($($(#[path = $path:tt])? $vis:vis mod $name:ident: [$($dep:ident),*] => [$($op:ident($target:ident)),*];)+) => {
        $($(#[path = $path])? $vis mod $name;)+
        pub static OS_UNITS: &[unit::Unit] = &[$(unit::Unit {
            name: stringify!($name),
            dependencies: &[$(stringify!($dep)),*],
            actions: &[$(unit::units!(@action $op($target))),*],
        }),+];
        const _: () = {
            #[allow(non_camel_case_types)]
            enum Module { $($name),+ }
            $(
                let ids = [Module::$name as usize, $(Module::$dep as usize),*];
                let mut i = 1;
                while i < ids.len() {
                    let mut j = 0;
                    while j < i {
                        assert!(ids[i] != ids[j], "duplicate or self dependency");
                        j += 1;
                    }
                    i += 1;
                }
            )+
        };
    };
}
pub(crate) use units;
