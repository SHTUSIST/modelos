// SPDX-License-Identifier: MIT
//! Preemption facts from already posted controls and their live replies.
//! No new RPC, parser format, hardware operation or bootstrap admission rule.
use crate::gpu::gsp::word;
use crate::gpu::{
    gsp::Frame,
    rm,
    runlist::{Preemption, Runlists},
};

#[derive(Clone, Copy)]
struct Pending {
    identity: [u32; 3],
    parameters: [u8; rm::PREEMPTION_MODE_BYTES],
    channel: u32,
    mode: Option<Preemption>,
}
#[derive(Default)]
pub(super) struct Trace {
    pending: Option<Pending>,
    pub(super) modes: [Option<(u32, Preemption)>; Runlists::MAX],
}
impl Trace {
    /// Call only after this exact request was accepted by the original ring.
    pub(super) fn request(&mut self, frame: Frame<'_>) {
        let p = frame.payload();
        if p.len() < rm::CONTROL_HEAD + rm::PREEMPTION_MODE_BYTES
            || word(p, 12) != rm::FUNCTION_RM_CONTROL
            || word(p, 40) != rm::CMD_GR_SET_CTXSW_PREEMPTION_MODE
            || word(p, 48) != rm::PREEMPTION_MODE_BYTES as u32
        {
            return;
        }
        let parameters: [u8; rm::PREEMPTION_MODE_BYTES] = p[72..104].try_into().unwrap();
        let channel = word(&parameters, 4);
        // A pending mode change cannot keep publishing the previous fact.
        for slot in &mut self.modes {
            if slot.is_some_and(|(id, _)| id == channel) {
                *slot = None;
            }
        }
        let mode = if word(&parameters, 0) & rm::PREEMPTION_FLAGS_CILP_SET != 0
            && word(&parameters, 16) == 0
        // single-GR route, as in the original bootstrap
        {
            match word(&parameters, 12) {
                rm::COMPUTE_WFI => Some(Preemption::Fence),
                rm::COMPUTE_CTA => Some(Preemption::Cta),
                _ => None,
            }
        } else {
            None
        };
        self.pending = Some(Pending {
            identity: [word(p, 24), word(p, 32), word(p, 36)],
            parameters,
            channel,
            mode,
        });
    }
    /// Metadata observation only. Missing/failed replies supply no fact; the
    /// original Executor's reply handling decides bootstrap progress.
    pub(super) fn reply(&mut self, p: &[u8]) {
        let Some(pending) = self.pending else { return };
        if p.len() < 32
            || word(p, 12) != rm::FUNCTION_RM_CONTROL
            || word(p, 24) != pending.identity[0]
        {
            return;
        }
        self.pending = None;
        if p.len() < 104
            || word(p, 16) != 0
            || word(p, 20) != 0
            || word(p, 44) != 0
            || [word(p, 32), word(p, 36)] != pending.identity[1..]
            || word(p, 40) != rm::CMD_GR_SET_CTXSW_PREEMPTION_MODE
            || word(p, 48) != rm::PREEMPTION_MODE_BYTES as u32
            || p[72..104] != pending.parameters
        {
            return;
        }
        if let (Some(mode), Some(slot)) = (
            pending.mode,
            self.modes.iter_mut().find(|slot| slot.is_none()),
        ) {
            *slot = Some((pending.channel, mode));
        }
    }
    pub(super) fn mode(&self, channel: u32) -> Option<Preemption> {
        self.modes
            .iter()
            .flatten()
            .find_map(|&(id, mode)| (id == channel).then_some(mode))
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    fn put(p: &mut [u8], at: usize, value: u32) {
        p[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    fn payload(channel: u32, mode: u32, seq: u32) -> [u8; 104] {
        let mut p = [0; 104];
        unsafe {
            rm::control_params(
                11,
                12,
                rm::Control::Preemption {
                    at: 0,
                    channel,
                    mode,
                },
                seq,
                0,
                &mut p,
            )
        }
        .unwrap();
        // Emulated successful firmware reply in this metadata-only fixture.
        put(&mut p, 16, 0);
        put(&mut p, 20, 0);
        p
    }
    fn request(t: &mut Trace, p: &[u8]) {
        let mut storage = [0; 4096];
        t.request(Frame::encode(0x25, p, &mut storage).unwrap());
    }
    #[test]
    fn live_acknowledgements_follow_rm_channel_identity_and_mode_changes() {
        let mut trace = Trace::default();
        let first = payload(0xcb00000a, rm::COMPUTE_CTA, 214);
        trace.reply(&first);
        assert_eq!(trace.mode(0xcb00000a), None);
        request(&mut trace, &first);
        assert_eq!(trace.mode(0xcb00000a), None);
        let unrelated = payload(0xcb000012, rm::COMPUTE_CTA, 216);
        trace.reply(&unrelated);
        assert_eq!(trace.mode(0xcb00000a), None);
        trace.reply(&first);
        assert_eq!(trace.mode(0xcb00000a), Some(Preemption::Cta));
        request(&mut trace, &unrelated);
        trace.reply(&unrelated);
        assert_eq!(trace.mode(0xcb000012), Some(Preemption::Cta));
        let changed = payload(0xcb00000a, rm::COMPUTE_WFI, 217);
        request(&mut trace, &changed);
        assert_eq!(trace.mode(0xcb00000a), None);
        trace.reply(&changed);
        assert_eq!(trace.mode(0xcb00000a), Some(Preemption::Fence));
        assert_eq!(trace.mode(0xcb000012), Some(Preemption::Cta));
    }
    #[test]
    fn failed_short_or_mismatched_replies_cannot_supply_preemption() {
        for (at, value) in [
            (16, 1),
            (20, 1),
            (44, 1),
            (32, 99),
            (36, 99),
            (40, 0),
            (48, 31),
            (76, 999),
            (84, 0),
        ] {
            let mut trace = Trace::default();
            let p = payload(10, rm::COMPUTE_CTA, 7);
            request(&mut trace, &p);
            let mut reply = p;
            put(&mut reply, at, value);
            trace.reply(&reply);
            assert_eq!(trace.mode(10), None, "field {at}");
        }
        let mut trace = Trace::default();
        let p = payload(10, rm::COMPUTE_CTA, 7);
        request(&mut trace, &p);
        trace.reply(&p[..80]);
        assert_eq!(trace.mode(10), None);
        let mut p = payload(10, rm::COMPUTE_CTA, 8);
        put(&mut p, 72, 0); // CILP_IGNORE does not set a compute mode.
        request(&mut trace, &p);
        trace.reply(&p);
        assert_eq!(trace.mode(10), None);
    }
}
