// SPDX-License-Identifier: MIT
//! Scheduling identities from the same posted RM allocations and live replies.
//! This observes original objects; it allocates/posts no firmware resource.
use super::Context;
use crate::gpu::{
    gsp::{word, Frame},
    runlist::Runlists,
};

#[derive(Clone, Copy)]
enum Allocation {
    Subdevice(u32),
    Group(u32),
    Channel { at: usize, handle: u32, group: u32 },
}
#[derive(Clone, Copy)]
struct Pending {
    sequence: u32,
    client: u32,
    allocation: Allocation,
}

/// Original channel namespace, private client, TSGs and subdevice. Nominal
/// context metadata alone cannot publish one of these allocation facts.
#[derive(Clone, Copy, Default)]
pub struct Handles {
    pub(super) client: Option<u32>,
    pub(super) subdevice: Option<u32>,
    pub(super) groups: [Option<u32>; Runlists::MAX],
    pub(super) channels: [Option<(u32, u32)>; Runlists::MAX],
}
impl Handles {
    pub fn client(&self) -> Option<u32> {
        self.client
    }
    pub fn subdevice(&self) -> Option<u32> {
        self.subdevice
    }
    pub fn channel(&self, at: usize) -> Option<u32> {
        self.channels.get(at).copied().flatten().map(|c| c.0)
    }
    pub fn group(&self, at: usize) -> Option<u32> {
        let (_, group) = self.channels.get(at).copied().flatten()?;
        self.groups.contains(&Some(group)).then_some(group)
    }
}
#[derive(Default)]
pub(super) struct Trace {
    pub(super) handles: Handles,
    pending: Option<Pending>,
}
impl Trace {
    /// Call only after the exact frame was accepted by the original GSP queue.
    pub(super) fn request(&mut self, frame: Frame<'_>, contexts: &[Context]) {
        let p = frame.payload();
        if p.len() < 64 || word(p, 12) != 0x67 {
            return;
        }
        let Some(first) = contexts.first() else {
            return;
        };
        let (client, parent, object, class) = (word(p, 32), word(p, 36), word(p, 40), word(p, 44));
        if client as u64 != first.words[1] || object == 0 {
            return;
        }
        let allocation = match class {
            0x2080 if parent as u64 == first.words[2] => {
                self.handles.subdevice = None;
                Allocation::Subdevice(object)
            }
            0xa06c if parent as u64 == first.words[2] => {
                for old in &mut self.handles.groups {
                    if *old == Some(object) {
                        *old = None;
                    }
                }
                Allocation::Group(object)
            }
            0xc96f => {
                let Some(at) = (0..contexts.len().min(Runlists::MAX)).find(|&at| {
                    contexts
                        .get(at)
                        .is_some_and(|c| c.channel() == object && c.words[1] == client as u64)
                }) else {
                    return;
                };
                self.handles.channels[at] = None;
                Allocation::Channel {
                    at,
                    handle: object,
                    group: parent,
                }
            }
            _ => return,
        };
        self.pending = Some(Pending {
            sequence: word(p, 24),
            client,
            allocation,
        });
    }
    /// Only the matching live success publishes metadata. The original
    /// Executor still decides bootstrap failure/progress, without a new gate.
    pub(super) fn reply(&mut self, p: &[u8]) {
        let Some(pending) = self.pending else {
            return;
        };
        if p.len() < 32 || word(p, 12) != 0x67 || word(p, 24) != pending.sequence {
            return;
        }
        self.pending = None;
        if word(p, 16) != 0 || word(p, 20) != 0 {
            return;
        }
        self.handles.client = Some(pending.client);
        match pending.allocation {
            Allocation::Subdevice(handle) => self.handles.subdevice = Some(handle),
            Allocation::Group(handle) => {
                if let Some(slot) = self.handles.groups.iter_mut().find(|s| s.is_none()) {
                    *slot = Some(handle);
                }
            }
            Allocation::Channel { at, handle, group } => {
                self.handles.channels[at] = Some((handle, group))
            }
        }
    }
    pub(super) fn handles(&self) -> Handles {
        self.handles
    }
}

#[cfg(test)]
#[path = "schedule_tests.rs"]
mod tests;
