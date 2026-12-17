// SPDX-License-Identifier: MIT
//! Compute geometry from the already posted static-GR control and its live
//! GSP acknowledgement. No capture value, model constant or additional RPC.
//! Wire fields follow pinned rpcRmApiControl_GSP and ctrl2080internal.h;
//! the two info indices follow ctrl0080gr.h in the original NVIDIA source.
use crate::gpu::{
    gsp::{word, Frame},
    Error, Result,
};
const CONTROL: u32 = 76;
const STATIC_GR: u32 = 0x20800a2a;
const TPCS: usize = 0x09;
const SMS_PER_TPC: usize = 0x20;
/// Geometry observed from one acknowledged live static-GR response. The
/// bootstrap owner retains it with the same device and inherited Channels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Compute {
    pub(super) tpcs: u32,
    pub(super) sms_per_tpc: u32,
    pub(super) units: u32,
}
impl Compute {
    /// Enabled shader-pipe sub-count reported by the device.
    pub fn tpcs(self) -> u32 {
        self.tpcs
    }
    /// Number of SMs per TPC reported in that same response.
    pub fn sms_per_tpc(self) -> u32 {
        self.sms_per_tpc
    }
    /// Checked product consumed by original library and attention recipes.
    pub fn units(self) -> u32 {
        self.units
    }
}
#[derive(Default)]
pub(super) struct Trace {
    pending: Option<[u32; 3]>,
    compute: Option<Compute>,
}
impl Trace {
    /// Called only after this exact request was accepted by the original ring.
    pub(super) fn request(&mut self, frame: Frame<'_>) -> Result<()> {
        let p = frame.payload();
        if p.len() < 72 || word(p, 12) != CONTROL || word(p, 40) != STATIC_GR {
            return Ok(());
        }
        let identity = [word(p, 24), word(p, 32), word(p, 36)];
        if identity.contains(&0) || self.pending.is_some() {
            return Err(Error::Invalid);
        }
        self.pending = Some(identity);
        Ok(())
    }
    /// Actual received payload only. An unrelated reply cannot publish facts.
    pub(super) fn reply(&mut self, p: &[u8]) -> Result<()> {
        let Some(identity) = self.pending else {
            return Ok(());
        };
        if p.len() < 32 || word(p, 12) != CONTROL || word(p, 24) != identity[0] {
            return Ok(());
        }
        let result = (|| {
            if p.len() < 72
                || word(p, 16) != 0
                || word(p, 20) != 0
                || [word(p, 32), word(p, 36)] != identity[1..]
                || word(p, 40) != STATIC_GR
            {
                return Err(Error::Invalid);
            }
            let declared = word(p, 48) as usize;
            let info = p
                .get(72..72usize.checked_add(declared).ok_or(Error::Bounds)?)
                .filter(|b| b.len() >= 8 * (SMS_PER_TPC + 1))
                .ok_or(Error::Bounds)?;
            if word(info, TPCS * 8) != TPCS as u32
                || word(info, SMS_PER_TPC * 8) != SMS_PER_TPC as u32
            {
                return Err(Error::Invalid);
            }
            let tpcs = word(info, TPCS * 8 + 4);
            let sms_per_tpc = word(info, SMS_PER_TPC * 8 + 4);
            let units = tpcs
                .checked_mul(sms_per_tpc)
                .filter(|v| *v > 0 && *v <= i32::MAX as u32)
                .ok_or(Error::Bounds)?;
            let compute = Compute {
                tpcs,
                sms_per_tpc,
                units,
            };
            if self.compute.is_some_and(|old| old != compute) {
                return Err(Error::Invalid);
            }
            Ok(compute)
        })();
        match result {
            Ok(compute) => {
                self.compute = Some(compute);
                self.pending = None;
                Ok(())
            }
            Err(e) => {
                self.compute = None;
                Err(e)
            }
        }
    }
    /// Absence stays absence; metadata alone is no hardware default.
    pub(super) fn compute(&self) -> Option<Compute> {
        self.compute
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::vec;
    fn put(p: &mut [u8], at: usize, value: u32) {
        p[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    fn payload() -> std::vec::Vec<u8> {
        let mut p = vec![0; 72 + 8 * (SMS_PER_TPC + 1)];
        for (at, value) in [
            (12, CONTROL),
            (24, 7),
            (32, 11),
            (36, 12),
            (40, STATIC_GR),
            (48, (8 * (SMS_PER_TPC + 1)) as u32),
            (72 + 8 * TPCS, TPCS as u32),
            (72 + 8 * TPCS + 4, 13),
            (72 + 8 * SMS_PER_TPC, SMS_PER_TPC as u32),
            (72 + 8 * SMS_PER_TPC + 4, 2),
        ] {
            put(&mut p, at, value);
        }
        p
    }
    fn request(t: &mut Trace, p: &[u8]) {
        let mut b = vec![0; 8192];
        t.request(Frame::encode(0x25, p, &mut b).unwrap()).unwrap();
    }
    #[test]
    fn only_acknowledged_matching_live_reply_publishes_geometry() {
        let p = payload();
        let mut t = Trace::default();
        t.reply(&p).unwrap();
        assert_eq!(t.compute(), None);
        request(&mut t, &p);
        assert_eq!(t.compute(), None);
        let mut other = p.clone();
        put(&mut other, 24, 8);
        t.reply(&other).unwrap();
        assert_eq!(t.compute(), None);
        t.reply(&p).unwrap();
        let c = t.compute().unwrap();
        assert_eq!((c.tpcs(), c.sms_per_tpc(), c.units()), (13, 2, 26));
    }
    #[test]
    fn malformed_failed_or_wrong_identity_reply_never_supplies_units() {
        for (at, v) in [
            (16, 1),
            (20, 1),
            (32, 99),
            (36, 99),
            (40, 0),
            (48, u32::MAX),
            (72 + 8 * TPCS, 0),
            (72 + 8 * TPCS + 4, 0),
            (72 + 8 * TPCS + 4, u32::MAX),
        ] {
            let mut t = Trace::default();
            let mut p = payload();
            request(&mut t, &p);
            put(&mut p, at, v);
            assert!(t.reply(&p).is_err());
            assert_eq!(t.compute(), None);
        }
        let mut t = Trace::default();
        let p = payload();
        request(&mut t, &p);
        assert!(t.reply(&p[..80]).is_err());
        assert_eq!(t.compute(), None);
    }
    #[test]
    fn second_observation_cannot_change_same_boot_device_geometry() {
        let mut t = Trace::default();
        let mut p = payload();
        request(&mut t, &p);
        let mut b = vec![0; 8192];
        assert!(t.request(Frame::encode(0x25, &p, &mut b).unwrap()).is_err());
        t.reply(&p).unwrap();
        put(&mut p, 24, 8);
        request(&mut t, &p);
        put(&mut p, 72 + 8 * TPCS + 4, 14);
        assert!(t.reply(&p).is_err());
        assert_eq!(t.compute(), None);
    }
}
