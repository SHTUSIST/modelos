// SPDX-License-Identifier: MIT
//! One prepared RM schedule retained through actual queue acceptance/replies.
//! Encoding uses the original RM/Frame code; this supplies no transport loop.
use crate::gpu::gsp::word;
use crate::gpu::{gsp::Received, rm, runlist::Runlists, Error, Result};
pub(super) struct Posting {
    frames: [[u8; 128]; Runlists::MAX],
    lengths: [usize; Runlists::MAX],
    count: usize,
    at: usize,
    pub(super) waiting: bool,
    pub(super) failed: Option<Error>,
    /// The runlists this posting makes the device's schedule.
    pub(super) plan: Runlists,
    /// The schedule this one replaces (`Booted::replace_schedule`), whose
    /// levels hold until this one's replies are all in. None: the first.
    pub(super) settled: Option<Runlists>,
}
impl Posting {
    /// Encode the whole original control set before its first publication.
    pub(super) fn prepare(
        lists: &Runlists,
        client: u32,
        channel: impl Fn(usize) -> Option<u32>,
        group: impl Fn(usize) -> Option<u32>,
        subdevice: u32,
        sequence: u32,
    ) -> Result<Self> {
        // A missing channel must not silently drop its preemption control.
        for at in 0..Runlists::MAX {
            if lists
                .get(at)
                .is_some_and(|l| l.engine == crate::gpu::runlist::Engine::Compute)
                && channel(at).is_none()
            {
                return Err(Error::Missing);
            }
        }
        let (controls, count) = lists.controls(channel);
        sequence.checked_add(count as u32).ok_or(Error::Bounds)?;
        let mut posting = Self {
            frames: [[0; 128]; Runlists::MAX],
            lengths: [0; Runlists::MAX],
            count,
            at: 0,
            waiting: false,
            failed: None,
            plan: *lists,
            settled: None,
        };
        for (at, &control) in controls[..count].iter().enumerate() {
            let object = match control {
                rm::Control::Interleave { at, .. } => group(at).ok_or(Error::Missing)?,
                _ => subdevice,
            };
            posting.lengths[at] = unsafe {
                rm::control_params(
                    client,
                    object,
                    control,
                    sequence + at as u32,
                    0,
                    &mut posting.frames[at],
                )?
            };
        }
        Ok(posting)
    }
    pub(super) fn complete(&self) -> bool {
        self.at == self.count && self.failed.is_none()
    }
    pub(super) fn payload(&self) -> &[u8] {
        &self.frames[self.at][..self.lengths[self.at]]
    }
    pub(super) fn sequence(&self) -> u32 {
        word(self.payload(), 24)
    }
    /// A different event/reply is not this control's acknowledgement. A
    /// matching error keeps this cursor and its accepted resources retained.
    pub(super) fn reply(&mut self, received: Received, p: &[u8]) -> Result<bool> {
        if received.kind != 0x25 {
            return Ok(false);
        }
        if p.len() < 28 {
            return Err(Error::Invalid);
        }
        if word(p, 12) != rm::FUNCTION_RM_CONTROL || word(p, 24) != self.sequence() {
            return Ok(false);
        }
        if p.len() < self.payload().len()
            || word(p, 0) != word(self.payload(), 0)
            || word(p, 4) != word(self.payload(), 4)
            || word(p, 8) as usize != p.len()
            || word(p, 16) != 0
            || word(p, 20) != 0
            || word(p, 44) != 0
            || [word(p, 32), word(p, 36), word(p, 40)]
                != [
                    word(self.payload(), 32),
                    word(self.payload(), 36),
                    word(self.payload(), 40),
                ]
            || word(p, 48) != word(self.payload(), 48)
            || p[rm::CONTROL_HEAD..self.payload().len()] != self.payload()[rm::CONTROL_HEAD..]
        {
            return Err(Error::Invalid);
        }
        self.at += 1;
        self.waiting = false;
        Ok(true)
    }
}
