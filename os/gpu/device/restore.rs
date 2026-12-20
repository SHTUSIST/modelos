// SPDX-License-Identifier: MIT
//! Concrete retained bootstrap resources over the SAME completed system
//! activation, actual PCI/UC mappings, RTC and original GSP/Executor. This is
//! one Device/Step driven by existing owner passes, not a second owner loop.
use super::{Claim, Failure, WarmGpu};
use crate::{
    disk::BlockQueue,
    engine::{Node, Op, Status, Step},
    gpu::{
        bootstrap::{
            execution::{Booted, Cursor, Executor, GpuResume},
            ports::Mapped,
        },
    },
    model::program::StepTicket,
    platform::{clock::Rtc, system::Initialized},
    Error, Result,
};
use alloc::{boxed::Box, vec, vec::Vec};
use core::cell::RefCell;
/// A local handoff borrows the retained registry's release proof. It cannot
/// be passed to Booted::resume or used to construct a fresh channel owner.
#[derive(Debug, PartialEq, Eq)]
pub struct Checkpoint(pub(super) GpuResume);

/// The actual original bootstrap activation. Partial construction, failed
/// post/poll and cancellation never release Claim, RAM, GSP or scratch owners.
#[must_use = "Retain every original bootstrap owner through actual drain/reset"]
pub struct Restore<'a, S: BlockQueue> {
    pub(super) initialized: Initialized<'a, S>,
    pub(super) claim: Option<&'a Claim>,
    claim_failure: Option<Failure>,
    pub(super) resumed: Option<[Cursor; crate::gpu::runlist::Runlists::MAX]>,
    flush_pending: bool,
    executor: Option<Executor<'a, Mapped<'a>>>,
    step: Option<StepTicket<'a, ()>>,
    pub(super) booted: Option<Box<Booted<'a, Mapped<'a>>>>,
}
impl<'a, S: BlockQueue> Restore<'a, S> {
    /// Construct only from completed original payload Steps/CRC/CPU aliases.
    /// Failure returns all original ownership, including partially claimed BARs.
    /// # Safety
    /// Serialized BSP owner; same actual Memory/direct-map/exclusivity as
    /// System::open/Initialize, actual prior GPU/firmware DMA drained, and no
    /// competing PCI/GPU/CMOS writer. Every original resource is held through
    /// all accepted readers, failures and actual reset. This constructor does
    /// NOT infer prior quiescence or IOMMU identity from PCI metadata.
    pub unsafe fn new(
        initialized: Initialized<'a, S>,
    ) -> core::result::Result<Self, (Error, Self)> {
        Self::from_boot(initialized, None)
    }
    /// Take over the retained function without a reset, BAR sizing or
    /// re-execution of the firmware bootstrap tape.
    /// # Safety
    /// Same exclusive owner and physical mappings as new. The trusted
    /// predecessor exported this exact record after all channel releases
    /// and MMU invalidations, and its arenas have stayed pinned since.
    pub unsafe fn resume(
        initialized: Initialized<'a, S>, warm: &WarmGpu,
    ) -> core::result::Result<Self, (Error, Self)> {
        Self::from_boot(initialized, Some(warm))
    }
    unsafe fn from_boot(
        initialized: Initialized<'a, S>, warm: Option<&WarmGpu>,
    ) -> core::result::Result<Self, (Error, Self)> {
        let mut owner = Self {
            initialized,
            claim: None,
            claim_failure: None,
            resumed: warm.map(|record| record.resume.cursors),
            flush_pending: warm.is_some(),
            executor: None,
            step: None,
            booted: None,
        };
        match owner.prepare(warm) {
            Ok(()) => Ok(owner),
            Err(e) => Err((e, owner)),
        }
    }
    unsafe fn prepare(&mut self, warm: Option<&WarmGpu>) -> Result<()> {
        if let Some(record) = warm {
            if self.bootstrap_id().map_err(|_| Error::Invalid)? != record.bootstrap {
                return Err(Error::Invalid);
            }
        }
        let program = self.initialized.program().map_err(|_| Error::Invalid)?;
        let (tx, rx) = program.scratch();
        let claim = match Claim::acquire(&program, warm) {
            Ok(c) => c,
            Err(f) => {
                self.claim_failure = Some(f);
                return Err(Error::Engine);
            }
        };
        // Bootstrap resources are permanent driver state. The normal heap is
        // charged to ObjectMemory; leaking keeps these aliases fixed through reset.
        let claim = Box::leak(Box::new(claim));
        self.claim = Some(claim);
        let clock = Box::leak(Box::new(Rtc::discover().map_err(|_| Error::Engine)?));
        let pci = Box::leak(Box::new(claim.configuration().map_err(|_| Error::Engine)?));
        let mut bars = Vec::new();
        for i in 0..6 {
            match claim.bar(i) {
                Ok(bar) => bars.push(bar),
                Err(crate::gpu::Error::Missing) => {}
                Err(_) => return Err(Error::Engine),
            }
        }
        let bars = Box::leak(bars.into_boxed_slice());
        let mmio = Box::leak(Box::new(RefCell::new(
            bars[0].mmio().map_err(|_| Error::Invalid)?,
        )));
        let hardware = Mapped::after_resources(
            mmio,
            bars,
            self.initialized.ram(),
            clock,
            pci,
        );
        let tx = Box::leak(vec![0; tx.max(2 * crate::gpu::gsp::PAGE)].into_boxed_slice());
        let rx = Box::leak(vec![0; rx.max(crate::gpu::rm::CONTROL_HEAD + crate::gpu::rm::CACHE_FLUSH_BYTES)].into_boxed_slice());
        let copy = Box::leak(vec![0; 4096].into_boxed_slice());
        if let Some(record) = warm {
            let saved = &record.resume;
            let hardware = hardware.resume_at(saved.tx, saved.rx);
            let booted = Booted::resume_drained(program, hardware, tx, rx, copy, saved)
                .map_err(|_| Error::Invalid)?;
            self.booted = Some(Box::new(booted));
            return Ok(());
        }
        let id = self.initialized.next_step_id();
        self.executor = Some(Executor::new(program, hardware, tx, rx, copy));
        self.step = Some(StepTicket::new(Step::new(
            id,
            &[Node {
                device: 0,
                op: Op::Gpu,
                after: 0,
            }],
            &[],
        ), (), None));
        Ok(())
    }
    /// Record a drained owner between passes. This in-guest checkpoint
    /// borrows proof from the retained channel registry: no release address
    /// is exported, since a collected Op may have already recycled its word.
    /// Keep the same registry and all mappings through begin_handoff.
    pub fn checkpoint(&self, channels: &super::channels::Channels<'a>) -> crate::gpu::Result<Checkpoint> {
        use crate::gpu::{Error, runlist::Runlists};
        let booted = self.booted().ok_or(Error::Busy)?;
        let count = booted.contexts().len();
        if count != channels.len() || count > Runlists::MAX { return Err(Error::Invalid); }
        let mut cursors = [Cursor::FRESH; Runlists::MAX];
        for (at, context) in booted.contexts().iter().enumerate() {
            cursors[at].put = channels.drained_put(at, context.channel())?;
        }
        booted.checkpoint(&cursors[..count]).map(Checkpoint)
    }
    /// Transfer scheduling to a new owner on this live GPU. No controls
    /// have been posted on refusal. After acceptance keep submissions
    /// stopped and advance poll_with_preemption until the last reply.
    /// # Safety
    /// The caller owns this Restore and its exact Channels between passes.
    /// Quiesce all users (including MMU, fault and peer work) for the
    /// transition. Keep leases and mappings even after a post/poll failure.
    pub unsafe fn begin_handoff(
        &mut self,
        channels: &super::channels::Channels<'a>,
        checkpoint: &Checkpoint,
        preemption: bool,
    ) -> crate::gpu::Result<()> {
        if self.checkpoint(channels)? != *checkpoint { return Err(crate::gpu::Error::Invalid); }
        self.booted.as_mut().unwrap().begin_handoff(preemption)
    }
    /// Initial schedule policy only; a published schedule is never replaced.
    pub fn poll_with_preemption(&mut self, preemption: bool) -> Result<bool> {
        if let Some(booted) = self.booted.as_mut() {
            if self.flush_pending && booted.schedule_ready() {
                if !booted.peer_fence((0, 0, false, false)).map_err(|_| Error::Engine)? {
                    return Ok(false);
                }
                booted.report_resumed();
                self.flush_pending = false;
                return Ok(true);
            }
            if self.flush_pending {
                use crate::gpu::runlist::Preemption::{Cta, Fence};
                let lists = booted.runlists().with_preemption(|_| Some(if preemption { Cta } else { Fence }));
                booted.post_schedule(&lists).map_err(|_| Error::Engine)?;
                return Ok(false);
            }
            return booted.post_initial_schedule(preemption).map_err(|_| Error::Engine);
        }
        let step = self.step.as_mut().ok_or(Error::State)?;
        let executor = self.executor.as_mut().ok_or(Error::State)?;
        unsafe { step.poll(&mut [executor])?; }
        match step.step.status() {
            Status::Failed(error) => return Err(error),
            Status::Complete => {
                self.booted = Some(Box::new(self.executor.take().unwrap().finish()));
            }
            _ => {}
        }
        Ok(false)
    }
    /// Original retained PCI/mapping refusal, for a serial failure diagnostic.
    /// Inspecting it neither releases resources nor completes activation.
    pub fn claim_failure(&self) -> Option<&Failure> {
        self.claim_failure.as_ref()
    }
    /// Only actual PCI absence before any claim distinguishes a no-GPU boot.
    /// A bad identity, failed map or missing clock cannot be called absent.
    pub fn gpu_absent(&self) -> bool {
        self.resumed.is_none() && self.claim_failure
            .as_ref()
            .is_some_and(|f| f.claim.is_none() && f.error == crate::gpu::Error::Missing)
    }
    /// Exact completed bootstrap, for the SAME GSP/channel/model resource owner.
    /// Neither its presence nor domain metadata means model weights/KV ready.
    pub fn booted(&self) -> Option<&Booted<'a, Mapped<'a>>> {
        self.booted.as_deref()
    }
    /// Firmware queue ownership stays here until the initial schedule replies
    /// are collected. A failed schedule cannot hand pending RPCs to the MMU.
    pub fn ready(&self) -> bool {
        !self.flush_pending && self.booted.as_ref().is_some_and(|b| b.schedule_ready())
    }
    /// ModelOS's own schedule replaces the initial one on the SAME GSP queue
    /// once that one is ready (`Booted::replace_schedule`); the caller checks `ready`.
    pub fn replace_schedule(&mut self, lists: &crate::gpu::runlist::Runlists) -> Result<bool> {
        self.booted
            .as_mut()
            .ok_or(Error::State)?
            .replace_schedule(lists)
            .map_err(|_| Error::Engine)
    }
}
