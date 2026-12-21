// SPDX-License-Identifier: MIT
//! Allocation-free model ownership; the caller serializes core entry.
pub use crate::memory::state::prefix::{PrefixPublish, PrefixReceipt, PrefixRestore};
pub use crate::resources::{execution::{Error, Result}, Work};
/// Instance lifecycle. Admission, Steps and placement are legal only in
/// `Ready`; every transition below is published by the core, never by an owner.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum InstanceState {
    /// Built from an Image and registered, but no activation Step has fenced
    /// yet: the weights, initial state and channel that Requests need are not
    /// proven. dev: `native=None` with a null context is not a fenced
    /// activation, so an Instance in this state admits nothing.
    Activating = 8,
    /// An activation or placement Step fenced: admission, Steps and placement
    /// are legal.
    Ready = 1,
    /// Admission is closed; the last acknowledged Request publishes `Drained`.
    Quiescing = 2,
    /// No Request is live; `retire` and `park` are legal here.
    Drained = 3,
    /// The engine unloaded the Image; `load` is the only way back.
    #[default]
    Retired = 0,
    /// Parked with its memory and channels intact; `activate` resumes it.
    Retained = 5,
    /// An activation, placement or restore Step owns the move into service.
    Restoring = 6,
    /// A placement Step is posting the device copy out; the Image owner
    /// publishes Retained at its actual retirement fence.
    Parking = 7,
}
impl InstanceState {
    pub fn name(self) -> &'static str {
        match self {
            Self::Retired => "unloaded",
            Self::Ready => "ready",
            Self::Quiescing => "quiescing",
            Self::Drained => "drained",
            Self::Retained => "retained",
            Self::Restoring => "restoring",
            Self::Parking => "parking",
            Self::Activating => "activating",
        }
    }
}
/// Per-Request progress; the owning Instance is the only writer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RequestState {
    /// Reserved for prompt or decode Steps once any prefix restore fences.
    Runnable,
    /// The output is written and waits on `acknowledge`.
    Completing,
    /// Every output was acknowledged; the reservation waits on transport
    /// release.
    Done,
    /// Cancellation was requested; device fences still own the reservation.
    Cancelling,
    /// Cancellation is fenced; the next `acknowledge` releases the reservation.
    Cancelled,
}
/// Which half of a Request a Step serves; a Step carries exactly one phase.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum Phase {
    /// Consume prompt tokens; `Work::count` is the row's prompt width.
    #[default]
    Prefill,
    /// Emit one token for a Request whose prompt is already consumed.
    Decode,
}
/// Order in which `submit_step` takes the eligible Requests of a Step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    /// Slot order from the rotation cursor; deadlines are ignored.
    RoundRobin,
    /// Earliest deadline first, with the deadline refreshed per token.
    Deadline,
    /// The same ordering as `round-robin`, with the Image's RAM tier reading the
    /// round's own entries in order instead of the mechanism's random draw.
    /// The tier holds a slot's clock, so a scan that follows the walk's
    /// order evicts the coldest key rather than a random one; the two-model
    /// scene posts this name to compare the two.
    Lru,
}
impl Policy {
    /// The policy's name, as the control port and the logs report it.
    pub const fn name(self) -> &'static core::ffi::CStr {
        match self {
            Self::RoundRobin => c"round-robin",
            Self::Deadline => c"deadline",
            Self::Lru => c"lru",
        }
    }
    /// The placement table this policy writes for the model's mechanism
    /// (design.md: "Policies produce tables ... the mechanism only reads
    /// it"). The control port reports it as the run's record.
    ///
    /// Every policy lets the owner run a Step's prompt rows on the prefill
    /// round when the Step's shape calls for it (one prompt, no decodes,
    /// longer than the window); the owner reads the
    /// bit for each Step (quote 377: "走 prefill 还是 window，由 owner 每个
    /// Step 选").
    ///
    /// Every policy keeps the Image's captured PCIe share (Strata's
    /// `pcie_num`, `docs/algorithms.md` F4) and Strata's route tail skip at
    /// its default rank, 7
    /// (`docs/algorithms.md` F5; quote 386: "strate 之类的算法必须基本上一直").
    ///
    /// Every policy lets the profile's ranked RAM seed keep a quarter of the
    /// pool (`policy::RAM_KEEP`, reasoned there; `docs/algorithms.md` F3).
    pub const fn placement(self) -> crate::engine::policy::abi::Placement {
        crate::engine::policy::abi::Placement {
            lru: matches!(self, Self::Lru) as u32,
            pcie_num: -1,
            pcie_auto: -1,
            prefill: 1,
            tail_skip: 7,
            ram_keep: crate::engine::policy::RAM_KEEP,
        }
    }
    /// The policy a control request names, or `None` for one this build does
    /// not run. Only names that exist above are accepted: a name accepted and
    /// then ignored would be recorded in a results line as a policy the run
    /// did not use.
    pub fn named(text: &[u8]) -> Option<Self> {
        match text {
            b"round-robin" | b"round_robin" => Some(Self::RoundRobin),
            b"deadline" => Some(Self::Deadline),
            b"lru" => Some(Self::Lru),
            _ => None,
        }
    }
}
/// One Request's reservation, as the C engine rounded it: a u32 prompt token
/// and a u32 KV-cell index per sequence token, to the actual RAM page.
pub const REQUEST_BYTES: u64 = 4096;
/// Capacity an Image declares: byte ceilings for host and device, the weights
/// those already hold, the per-Request charge, and the prompt, output,
/// sequence, vocabulary, batch and prefill-row limits admission checks.
#[derive(Clone, Copy, Debug)]
pub struct Envelope {
    pub host: u64,
    pub device: u64,
    pub weights_host: u64,
    pub weights_device: u64,
    pub request_host: u64,
    pub request_device: u64,
    pub max_prompt: u32,
    pub max_output: u32,
    pub max_sequence: u32,
    pub vocab: u32,
    pub max_batch: usize,
    pub prefill_quantum: u32,
}
impl Envelope {
    /// The Instance envelope an Image declares, for a model whose bytes the
    /// runtime holds. `weights` is what the model's own weights occupy in
    /// each tier; a Request reserves `REQUEST_BYTES` per declared batch slot.
    /// The C engine read exactly these words from the loaded source; here they
    /// come from the Image header, so no context has to be asked.
    pub fn declared(image: &crate::image::Envelope, weights: u64) -> Result<Self> {
        let request = u64::from(image.sequence)
            .checked_mul(8)
            .and_then(|n| n.checked_next_multiple_of(REQUEST_BYTES))
            .ok_or(Error::Capacity)?;
        let host = weights
            .checked_add(
                request
                    .checked_mul(u64::from(image.batch))
                    .ok_or(Error::Capacity)?,
            )
            .ok_or(Error::Capacity)?;
        Ok(Self {
            host,
            device: weights,
            weights_host: weights,
            weights_device: weights,
            request_host: request,
            request_device: 0,
            // A prompt may span fenced Steps; rows bound each Step, not
            // admission, so the declared prompt is one short of the sequence.
            max_prompt: image.sequence.saturating_sub(1),
            max_output: if image.output != 0 {
                image.output
            } else {
                image.sequence.saturating_sub(1)
            },
            max_sequence: image.sequence,
            vocab: image.vocab,
            max_batch: image.batch as usize,
            prefill_quantum: image.rows,
        })
    }
}
/// Round up to a power-of-two alignment.
/// Slot indices in round-robin order starting at `start`.
fn rotation(start: usize, slots: usize) -> impl Iterator<Item = usize> {
    (0..slots).map(move |offset| (start + offset) % slots)
}
/// One model Image: its catalogue key, the envelope it may use, its
/// representation and its directory name. One loaded Instance owns it.
pub struct Image {
    key: u64,
    bounds: Envelope,
    /// The model's own name, at most 255 bytes, as the Image directory
    /// spells it. A typed Instance is named from here, not from a context.
    name: [u8; 256],
}
impl Image {
    /// An Image with the given catalogue key and envelope.
    pub fn candidate(key: u64, bounds: Envelope) -> Self {
        Self {
            key,
            bounds,
            name: [0; 256],
        }
    }
    /// An Image whose envelope and key come from its own header.
    /// `weights` is what the model's weights occupy in each tier.
    pub fn declared(
        envelope: &crate::image::Envelope,
        weights: u64,
    ) -> Result<Self> {
        let bounds = Envelope::declared(envelope, weights)?;
        // The catalogue key names the Image. Disk length and geometry are
        // additional admitted fields, never a size-based substitute for it.
        let b = &bounds;
        if envelope.key == 0
            || envelope.bytes == 0
            || b.vocab == 0
            || b.max_prompt == 0
            || b.max_output == 0
            || b.prefill_quantum == 0
            || b.max_batch == 0
            || b.max_batch > u32::MAX as usize
        {
            return Err(Error::Invalid);
        }
        Ok(Self::candidate(envelope.key, bounds))
    }
    /// The catalogue key naming this Image.
    pub fn key(&self) -> u64 {
        self.key
    }
    /// The envelope admission is checked against; it stays readable after
    /// retirement.
    pub fn bounds(&self) -> Envelope {
        self.bounds
    }
    /// The model's name, copied from the Image directory at load and held for
    /// the Instance's whole life, so retirement keeps it readable.
    pub fn name(&self) -> &[u8] {
        &self.name[..self.name.iter().position(|b| *b == 0).unwrap_or(self.name.len())]
    }
    /// Record the name the Image directory spells. Rejects an empty name or
    /// one that fills the buffer, the same two cases the C name read rejected.
    pub fn named(mut self, name: &[u8]) -> Result<Self> {
        if name.is_empty() || name.len() >= self.name.len() {
            return Err(Error::Invalid);
        }
        self.name[..name.len()].copy_from_slice(name);
        Ok(self)
    }
}
pub use crate::resources::Handle;
/// One admission request: the session and Request id it belongs to, the output
/// tokens it wants, and the deadline it starts with plus the interval each
/// acknowledged token adds.
#[derive(Clone, Copy, Debug)]
pub struct Admission {
    pub session: u64,
    pub sharing_scope: u64,
    pub request: u32,
    pub output: u32,
    pub first_deadline: u64,
    pub token_interval: u64,
    pub sampling: super::sampling::Sampling,
}
/// One fenced row of a Step. `terminal` marks the Request's last output;
/// `cancelled` marks a cancellation, which carries no token.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Event {
    pub handle: Handle,
    pub request: u32,
    pub session: u64,
    pub token: u32,
    pub sequence: u32,
    pub terminal: bool,
    pub cancelled: bool,
}
#[derive(Clone, Copy)]
struct Request {
    cacheable: bool,
    started_ns: u64,
    restoring: Option<u64>,
    /// The transport is done, but this Flight's snapshot still reads state.
    retire_after_publish: Option<u64>,
    admission: Admission,
    handle: Handle,
    state: RequestState,
    prompt: u32,
    position: u32,
    token: u32,
    sequence: u32,
    deadline: u64,
}
impl Request {
    /// Input is eligible after prefix restore; committed output is checked separately.
    fn ready(&self) -> bool {
        self.state == RequestState::Runnable && self.restoring.is_none()
    }
    fn phase(&self) -> Phase {
        if self.position < self.prompt { Phase::Prefill } else { Phase::Decode }
    }
    fn work(&self) -> Work {
        Work {
            handle: self.handle,
            request: self.admission.request,
            position: self.position,
            token: self.token,
            count: self.prompt,
        }
    }
}
/// Instance lifetime counters. `host` and `device` are the bytes charged now,
/// `live` the Requests holding a reservation, `admitted`/`released`/`peak` the
/// count history, and `steps` the device rows run.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct Accounting {
    pub live: u64,
    pub host: u64,
    pub device: u64,
    pub admitted: u64,
    pub released: u64,
    pub peak: u64,
    pub steps: u64,
}
#[derive(Clone, Copy)]
struct Flight {
    step: u64,
    posted_at: u64,
    phase: Phase,
    first: usize,
    publish_cursor: usize,
    publish_ticket: Option<u64>,
    /// Whether the Step's events went out at its compute fence, before
    /// its prompt checkpoints landed.
    answered: bool,
    /// Whether `ROLE_STEP_STALL` was already logged for this Step.
    stalled: bool,
}
pub use modelos_policy_abi::StepBudget;
const EMPTY_WORK: Work = Work {
    handle: Handle {
        slot: 0,
    },
    request: 0,
    position: 0,
    token: 0,
    count: 0,
};
/// Exact instance metadata footprint, derived from its admitted Image envelope.
/// Queued requests use physical request capacity; max_batch limits dispatch.
#[derive(Clone, Copy)]
pub struct InstanceWorkspaceLayout {
    pub bytes: usize,
    pub slots: usize,
    requests: usize,
    batch: usize,
    output: usize,
    ready: usize,
    events: usize,
    posted: usize,
}
impl InstanceWorkspaceLayout {
    /// The slot count and byte offsets an Instance needs for this Image. Capacity
    /// is the smaller of the two tiers' per-Request limits, or the Image's declared
    /// batch when neither tier charges per Request.
    pub fn for_image(image: &Image) -> Result<Self> {
        let b = image.bounds();
        let available = |bytes: u64, weights: u64, each: u64| -> Result<Option<u64>> {
            let free = bytes.checked_sub(weights).ok_or(Error::Invalid)?;
            Ok(if each == 0 { None } else { Some(free / each) })
        };
        let count = match (
            available(b.host, b.weights_host, b.request_host)?,
            available(b.device, b.weights_device, b.request_device)?,
        ) {
            (Some(a), Some(b)) => a.min(b),
            (Some(n), None) | (None, Some(n)) => n,
            // With no per-request bytes, the explicit Image batch envelope is
            // the only declared finite request capacity. No compiled default.
            (None, None) => b.max_batch as u64,
        };
        if count > u32::MAX as u64 {
            return Err(Error::Capacity);
        }
        let slots = usize::try_from(count).map_err(|_| Error::Capacity)?;
        let mut bytes = 0;
        fn array<T>(end: &mut usize, count: usize) -> Result<usize> {
            let start = end
                .checked_next_multiple_of(core::mem::align_of::<T>())
                .ok_or(Error::Capacity)?;
            *end = start
                .checked_add(
                    count
                        .checked_mul(core::mem::size_of::<T>())
                        .ok_or(Error::Capacity)?,
                )
                .ok_or(Error::Capacity)?;
            if *end > isize::MAX as usize {
                return Err(Error::Capacity);
            }
            Ok(start)
        }
        let requests = array::<Option<Request>>(&mut bytes, slots)?;
        let batch = array::<Work>(&mut bytes, slots)?;
        let output = array::<u32>(&mut bytes, slots)?;
        let ready = array::<crate::engine::policy::batch::ReadyRequest>(&mut bytes, slots)?;
        let events = array::<Option<Event>>(&mut bytes, slots)?;
        let posted = array::<Work>(&mut bytes, slots)?;
        Ok(Self {
            bytes: bytes.max(core::mem::align_of::<Option<Request>>()),
            slots,
            requests,
            batch,
            output,
            ready,
            events,
            posted,
        })
    }
}
/// Tables live in an explicitly retained Object; the registry frees that Object
/// only after Instance retirement/destruction and every accepted Task fence.
pub struct InstanceWorkspace<'a> {
    requests: &'a mut [Option<Request>],
    batch: &'a mut [Work],
    output: &'a mut [u32],
    ready: &'a mut [crate::engine::policy::batch::ReadyRequest],
    events: &'a mut [Option<Event>],
    posted: &'a mut [Work],
}
impl<'a> InstanceWorkspace<'a> {
    /// # Safety
    /// Exclusive charged storage, disjoint from Image/Instance and all operands.
    /// It must fit the layout and align for every table. Keep it fixed and
    /// owned through destruction, including a reset.
    pub unsafe fn bind(l: InstanceWorkspaceLayout, raw: *mut u8) -> Self {
        unsafe fn initialize<'b, T: Copy>(
            raw: *mut u8,
            offset: usize,
            count: usize,
            value: T,
        ) -> &'b mut [T] {
            let p = raw.add(offset).cast::<T>();
            for i in 0..count {
                p.add(i).write(value);
            }
            core::slice::from_raw_parts_mut(p, count)
        }
        Self {
            requests: initialize(raw, l.requests, l.slots, None),
            batch: initialize(raw, l.batch, l.slots, EMPTY_WORK),
            output: initialize(raw, l.output, l.slots, u32::MAX),
            ready: initialize(
                raw,
                l.ready,
                l.slots,
                crate::engine::policy::batch::ReadyRequest::default(),
            ),
            events: initialize(raw, l.events, l.slots, None),
            posted: initialize(raw, l.posted, l.slots, EMPTY_WORK),
        }
    }
}

/// Zero means no such update. The registration starts with generation one.
/// Remember the last event of each kind without retaining unbounded history.
pub(crate) struct Updates {
    pub latest: u64,
    pub active: u64,
    pub queued: u64,
    pub superseded: u64,
    pub failed: u64,
    pub rolled_back: u64,
    pub migrated: bool,
    pub previous: u64,
    backup: Option<(alloc::boxed::Box<crate::policy::loaded::Policy>, crate::policy::abi::Placement, bool)>,
}

impl Updates {
    fn new() -> Self {
        Self {
            latest: 1, active: 1, queued: 0, superseded: 0, failed: 0, rolled_back: 0,
            migrated: false, previous: 0, backup: None,
        }
    }
    pub(crate) fn can_rollback(&self) -> bool { self.backup.is_some() }
    /// Fence a guarded POST whose delivery is unknown. Never cancel live work.
    pub(crate) fn cancel_next(&mut self, next: u64) -> Result<()> {
        if self.queued != 0 || self.can_rollback() || self.latest.checked_add(1) != Some(next) { return Err(Error::State); }
        self.latest = next;
        self.rolled_back = next;
        Ok(())
    }
    fn issue(&mut self) -> Result<u64> {
        self.latest = self.latest.checked_add(1).ok_or(Error::Capacity)?;
        Ok(self.latest)
    }
    /// A policy rollback must not undo a newer operator setting.
    pub(crate) fn reconfigure(&mut self, table: crate::policy::abi::Placement) {
        if let Some((_, saved, _)) = &mut self.backup {
            *saved = table;
        }
    }
    pub(crate) fn rejected(&mut self) -> Result<()> {
        self.failed = self.issue()?;
        Ok(())
    }
}

/// One loaded Image, owning the engine and all request resources.
pub struct Instance<'a> {
    instance: u64,
    image: Image,
    pub(crate) engine: crate::engine::Gpu<'a>,
    pub(crate) state: InstanceState,
    pub(in crate::engine) placement: Option<crate::step::PlacementRequest>,
    pub(crate) policy: Policy,
    /// The operator's placement survives a wake. The loaded object's learned
    /// output belongs to the current binding and stays in the engine.
    pub(crate) configured_placement: crate::policy::abi::Placement,
    pub(crate) limits: crate::tuning::Limits,
    /// What the owner has measured of this Instance's Steps. Empty means
    /// nothing is measured yet, so no route is chosen.
    pub(crate) tier: crate::engine::policy::abi::Tier,
    /// Its policy object (`policy::loaded`): the default one from
    /// registration (`os/policy-default`) until the control port attaches
    /// another. It writes the placement, adaptive-tier and draft tables
    /// between Steps and answers the route and plan hooks; nothing of it
    /// runs on a token path.
    pub(crate) loaded: alloc::boxed::Box<crate::engine::policy::loaded::Policy>,
    pub(crate) policy_inputs: crate::engine::policy::loaded::Inputs,
    pub(crate) updates: Updates,
    /// An object attached while a Step was in flight, and the owner time it
    /// was attached: `poll_step` installs it when that Step retires, and
    /// `submit_step` installs one still waiting before it seals a Step.
    pending_policy: Option<(alloc::boxed::Box<crate::engine::policy::loaded::Policy>, u64)>,
    requests: &'a mut [Option<Request>],
    cursor: usize,
    last_phase: Option<Phase>,
    /// When this Instance last had ready work, for the VRAM budget's park
    /// order (`policy::budget`); 0 until it has had any.
    last_active_ns: u64,
    /// Its last wake's owner-wall time from prepare through ready, the cost
    /// of waking it again for the VRAM budget's value; 0 until it has woken.
    wake_ns: u64,
    /// When that wake reached ready, and the Requests admitted by then: the
    /// window the VRAM budget counts its demand over.
    resident_since_ns: u64,
    admitted_at_wake: u64,
    /// Where its latest resident placement request stands in the order such
    /// requests were posted across Instances, for the wake order.
    placement_order: u64,
    /// The earliest deadline among the requests waiting for it while it is
    /// not Ready (0: none carries one), for the wake order; cleared when a
    /// wake is posted.
    waiting_deadline: u64,
    flight: Option<Flight>,
    pub(crate) kv_placement: bool,
    batch: &'a mut [Work],
    output: &'a mut [u32],
    ready: &'a mut [crate::engine::policy::batch::ReadyRequest],
    events: &'a mut [Option<Event>],
    admission_cursor: usize,
    accounting: Accounting,
    pub(crate) pending_state_tokens: u64,
    /// The largest single waiting request's share of it.
    pub(crate) largest_pending_state_tokens: u64,
    /// The owner-measured post-to-fence time of its last Step that emitted
    /// tokens (`observe`), 0 until one has, and how many such Steps it measured.
    step_ns: u64,
    observed: u64,
    /// The demand of a KV growth nothing reclaimable could back
    /// (`refuse_state_demand`), until the server ends a request for it.
    state_refusal: u64,
    /// The most KV tokens its model lays out (`note_state_ceiling`); 0
    /// while none is known.
    state_ceiling: u64,
    prefix_charged: u64,
    pub(in crate::engine) prefix_ram_grant: u64,
}


impl<'a> Instance<'a> {

    /// A device failure resets the Instance (design.md, Execution validity).
    /// The failed Step drains its original accepted work, every Request is
    /// cancelled through the ordinary cancel path, and admission closes. Once the last
    /// one is acknowledged the Image owner parks the drained Instance with its
    /// device state released (`Retained::poll`), and the next Request wakes it
    /// from its Image. Returns the engine failure reported to the caller.
    pub(crate) fn reset(&mut self, label: &[u8], error: Error) -> Error {
        #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
        crate::log::note(
            label,
            &[
                (b"", self.image.key()),
                (b" state=", self.state as u64),
                (b" live=", self.accounting.live),
                (b" ticket=", self.placement_request().map_or(0, |p| p.ticket)),
                (b" error=", error as u64),
                (b" now_ns=", unsafe {
                    crate::platform::envelope::role_now_ns()
                }),
            ],
        );
        let _ = (label, error);
        self.placement = None;
        self.engine.discard_step();
        if self.pending_policy.take().is_some() {
            self.updates.failed = core::mem::take(&mut self.updates.queued);
        }
        for r in self.requests.iter_mut().flatten() {
            if !matches!(r.state, RequestState::Done | RequestState::Cancelled) {
                r.state = RequestState::Cancelling;
                if let Some(ticket) = r.restoring {
                    self.engine.prefix.cancel(ticket, None);
                }
            }
        }
        self.state = if self.accounting.live == 0 {
            InstanceState::Drained
        } else {
            InstanceState::Quiescing
        };
        Error::Engine
    }
    /// Initialize persistent Instance storage without a batch-sized stack copy,
    /// after the owner has loaded the engine and retained any failed load
    /// separately.
    ///
    /// # Safety
    /// `storage` must point to aligned, writable, uninitialized Self storage.
    /// The caller must exclude readers until this function returns.
    pub unsafe fn loaded_into(
        storage: *mut Self,
        instance: u64,
        image: Image,
        mut engine: crate::engine::Gpu<'a>,
        policy: Policy,
        loaded: alloc::boxed::Box<crate::engine::policy::loaded::Policy>,
        workspace: InstanceWorkspace<'a>,
    ) {
        let accounting = Accounting {
            host: image.bounds.weights_host,
            device: image.bounds.weights_device,
            ..Accounting::default()
        };
        engine.bind_batch_storage(workspace.posted.as_mut_ptr(), workspace.requests.len());
        engine.set_placement(policy.placement());
        core::ptr::addr_of_mut!((*storage).instance).write(instance);
        core::ptr::addr_of_mut!((*storage).limits).write(crate::tuning::Limits::new(image.bounds));
        core::ptr::addr_of_mut!((*storage).image).write(image);
        core::ptr::addr_of_mut!((*storage).engine).write(engine);
        // Registration is not readiness. The Instance admits nothing until an
        // activation Step has fenced: the C's ready publish followed the
        // weights, initial state and channel, and a typed Instance with no
        // channel yet is exactly what `Activating` records.
        core::ptr::addr_of_mut!((*storage).state).write(InstanceState::Activating);
        core::ptr::addr_of_mut!((*storage).placement).write(None);
        core::ptr::addr_of_mut!((*storage).policy).write(policy);
        core::ptr::addr_of_mut!((*storage).configured_placement).write(policy.placement());
        core::ptr::addr_of_mut!((*storage).tier).write(crate::engine::policy::abi::Tier::default());
        core::ptr::addr_of_mut!((*storage).loaded).write(loaded);
        core::ptr::addr_of_mut!((*storage).policy_inputs).write(Default::default());
        core::ptr::addr_of_mut!((*storage).updates).write(Updates::new());
        core::ptr::addr_of_mut!((*storage).pending_policy).write(None);
        core::ptr::addr_of_mut!((*storage).requests).write(workspace.requests);
        core::ptr::addr_of_mut!((*storage).cursor).write(0);
        core::ptr::addr_of_mut!((*storage).last_phase).write(None);
        core::ptr::addr_of_mut!((*storage).last_active_ns).write(0);
        core::ptr::addr_of_mut!((*storage).wake_ns).write(0);
        core::ptr::addr_of_mut!((*storage).resident_since_ns).write(0);
        core::ptr::addr_of_mut!((*storage).admitted_at_wake).write(0);
        core::ptr::addr_of_mut!((*storage).placement_order).write(0);
        core::ptr::addr_of_mut!((*storage).waiting_deadline).write(0);
        core::ptr::addr_of_mut!((*storage).flight).write(None);
        core::ptr::addr_of_mut!((*storage).kv_placement).write(false);
        core::ptr::addr_of_mut!((*storage).batch).write(workspace.batch);
        core::ptr::addr_of_mut!((*storage).output).write(workspace.output);
        core::ptr::addr_of_mut!((*storage).ready).write(workspace.ready);
        core::ptr::addr_of_mut!((*storage).events).write(workspace.events);
        core::ptr::addr_of_mut!((*storage).admission_cursor).write(0);
        core::ptr::addr_of_mut!((*storage).accounting).write(accounting);
        core::ptr::addr_of_mut!((*storage).pending_state_tokens).write(0);
        core::ptr::addr_of_mut!((*storage).largest_pending_state_tokens).write(0);
        core::ptr::addr_of_mut!((*storage).step_ns).write(0);
        core::ptr::addr_of_mut!((*storage).observed).write(0);
        core::ptr::addr_of_mut!((*storage).state_refusal).write(0);
        core::ptr::addr_of_mut!((*storage).state_ceiling).write(0);
        core::ptr::addr_of_mut!((*storage).prefix_charged).write(0);
        core::ptr::addr_of_mut!((*storage).prefix_ram_grant).write(0);
    }
    /// The snapshot headroom this dynamic provider's RAM share leaves it,
    /// written by the owner each pass from the one ledger
    /// (`ObjectMemory::cache_room`), never from all free RAM. This is a
    /// ceiling, not a pin or allocation; every frame still reserves the same
    /// ObjectMemory bytes, and the Store gives back what a smaller share no
    /// longer covers (`Store::shed`). The ceiling never drops below what the
    /// Store holds now, nor below what the Instance's charges already take
    /// past its declared host bytes, so a shrinking share never fails a
    /// charge the Store has yet to give back, a Request admitted under a
    /// larger one, or the radix entry of a save already admitted. Image
    /// identity, declared Request slots and tensor geometry stay intact.
    pub(crate) fn set_prefix_ram(&mut self, bytes: u64) {
        self.prefix_ram_grant = bytes
            .max(self.prefix_charged)
            .max(self.accounting.host.saturating_sub(self.image.bounds.host));
    }
    fn host_limit(&self) -> u64 {
        self.image
            .bounds
            .host
            .saturating_add(self.prefix_ram_grant)
    }
    fn refresh_prefix_charge(&mut self) {
        let bytes = self.engine.prefix.bytes();
        self.accounting.host = self.accounting.host - self.prefix_charged + bytes;
        self.prefix_charged = bytes;
    }
    pub(crate) fn shed_prefix(&mut self, target: u64) -> Result<u64> {
        let result = self.engine.prefix.shed(target);
        if result != Ok(0) { self.refresh_prefix_charge(); }
        result
    }
    /// Image lends its original Space after binding and through park.
    /// # Safety
    /// One owner serializes all Image/model/Store users and retains every
    /// mapping and frame until its exact accepted copy/unmap users drain.
    pub(crate) unsafe fn service_prefix(
        &mut self,
        space: &mut crate::gpu::device::space::Space<'_>,
        retired: bool,
        back_restore: &mut dyn FnMut(&mut crate::gpu::device::space::Space<'_>, &[crate::memory::Region]) -> Result<bool>,
    ) -> Result<bool> {
        if self.engine.task.is_some() || self.engine.training_active() {
            return Ok(false);
        }
        let charged = self.prefix_charged;
        let result = self.engine.prefix.poll(
            space,
            self.engine.native.as_deref_mut(),
            &mut self.engine.serial,
            &mut self.prefix_charged,
            retired,
            back_restore,
        );
        self.accounting.host = self.accounting.host - charged + self.prefix_charged;
        result
    }
    /// Invalidate lookup only. Existing readers retain the immutable extent
    /// until release, so a concurrent cache miss cannot overwrite their KV.
    pub fn flush_prefix(&mut self) -> Result<()> {
        if self.state != InstanceState::Ready {
            return Err(Error::State);
        }
        if self.engine.prefix.enabled() {
            self.engine.prefix.invalidate();
            if let Some(flight) = self.flight.as_mut() {
                if flight.answered && flight.publish_ticket.is_none() {
                    // A terminal event may have left before its snapshot was
                    // started. A flush must not let that old Flight repopulate
                    // lookup afterward. Accepted copies keep their old drain.
                    flight.publish_cursor = self.engine.posted_rows().len();
                }
            }
        }
        Ok(())
    }

    /// The Image this Instance was loaded from. It keeps the envelope the
    /// caller validated, including through retirement.
    pub fn image(&self) -> &Image {
        &self.image
    }
    /// The lifecycle state; admission is legal only in `Ready`.
    pub fn state(&self) -> InstanceState {
        self.state
    }
    /// Buffered, unadmitted token demand from the current serving pass.
    /// This grants no allocation, Request, readiness or placement completion.
    pub fn pending_state_tokens(&self) -> u64 {
        self.pending_state_tokens
    }
    /// Logical KV demand of still-owned Requests, rounded by the model's
    /// reservation granule. Reading this ledger does not borrow a backend's
    /// exclusive reservation source or claim that any bytes are unpinned.
    pub fn reserved_state_tokens(&self, granule: u32) -> Result<u64> {
        self.requests.iter().flatten().try_fold(0u64, |sum, r| {
            let demand = u64::from(r.prompt) + u64::from(r.admission.output);
            sum.checked_add(demand.div_ceil(u64::from(granule)) * u64::from(granule))
                .ok_or(Error::Capacity)
        })
    }
    /// The largest single request among the buffered demand
    /// (`server::stage::largest_state_tokens`), for the KV growth rule.
    pub fn largest_pending_state_tokens(&self) -> u64 {
        self.largest_pending_state_tokens
    }
    /// Earliest token deadlines for accepted compute or work that can post.
    /// Prefix copies keep their Flight/Requests, without pacing other compute.
    pub fn deadlines(&self, now: u64) -> (Option<u64>, Option<u64>) {
        if self.engine.task.is_none() && (self.kv_placement || self.flight.is_some()
            || self.requests.iter().flatten().any(|r| r.restoring.is_some())) {
            return (None, None);
        }
        self.requests.iter().flatten().filter(|r| r.ready())
            .fold((None, None), |(first, on_time), r| {
                let deadline = r.deadline;
                (Some(first.map_or(deadline, |held: u64| held.min(deadline))),
                 if deadline >= now {
                     Some(on_time.map_or(deadline, |held: u64| held.min(deadline)))
                 } else { on_time })
            })
    }
    /// Its last emitting Step's measured time; 0 until a Step emitted.
    pub fn step_ns(&self) -> u64 {
        self.step_ns
    }
    /// How many emitting Steps it measured: the owner's object paces by them.
    pub fn observed(&self) -> u64 {
        self.observed
    }
    /// A growth of this Instance's KV for `tokens` of demand that nothing
    /// reclaimable could back (`Retained::grow_room`): the server ends the
    /// largest request waiting for it with an explicit error
    /// (`server::stage::end_refused`) instead of leaving it to wait. Returns
    /// false while owned Requests can release existing KV slots: a failed
    /// aggregate growth then keeps backpressure rather than refusing a waiter.
    pub fn refuse_state_demand(&mut self, tokens: u64) -> bool {
        // A growth includes still-owned reservations and the sum of waiting
        // wires. No backing for that aggregate does not mean any one waiter
        // cannot run: owned Requests can finish and release their KV slots.
        // Keep admission open and retry through the existing pool first.
        if self.holds_requests() {
            return false;
        }
        self.state_refusal = tokens.max(1);
        true
    }
    /// The demand a refused growth was for, once (`refuse_state_demand`).
    pub fn take_state_refusal(&mut self) -> Option<u64> {
        let tokens = core::mem::take(&mut self.state_refusal);
        (tokens != 0).then_some(tokens)
    }
    /// The most KV tokens its model lays out (`Resources::state_ceiling`),
    /// noted when its activation is retained ready.
    pub fn note_state_ceiling(&mut self, tokens: u64) {
        self.state_ceiling = tokens;
    }
    /// The most tokens one request's prompt and output may take: the
    /// Image's sequence bound and, once known, the model's largest KV
    /// layout. A request past it can never run, so `admit` refuses it for
    /// good (`Error::Invalid`) instead of leaving it to wait for room.
    pub fn state_ceiling(&self) -> u64 {
        let sequence = u64::from(self.image.bounds.max_sequence);
        if self.state_ceiling == 0 {
            sequence
        } else {
            sequence.min(self.state_ceiling)
        }
    }
    /// # Safety
    /// Original retained channel/PDB and active clear/drain pass. The
    /// serialized owner excludes mapping/reassignment during this callback.
    pub(crate) unsafe fn stage_state_access(
        &mut self,
        event: crate::gpu::access::Event,
        (address, end): (u64, u64),
    ) {
        let granule = end - address;
        let Some(native) = self.engine.native.as_mut() else {
            return;
        };
        let Ok(Some(view)) = native.access_view(address, granule) else {
            return;
        };
        let mut usage = self.engine.seen.state_pending.or(self.engine.seen.state);
        if crate::platform::objects::with_memory(|memory| {
            crate::memory::access::observe_state(
                memory, &mut usage, &view, event, (address, end),
            )
        })
        .is_ok_and(|observation| observation.is_some())
        {
            self.engine.seen.state_pending = usage;
        }
    }
    /// Attach a policy object the control port loaded
    /// (`policy::loaded::Policy`) in place of the one the Instance runs,
    /// between Steps. From the next Step on it writes this Instance's
    /// placement, adaptive-tier and draft tables; the table the Instance
    /// runs now stays until the object writes its first.
    ///
    /// A Flight holds the model's own tables across its Steps, so an object
    /// attached while one is in flight waits for that Step's fence, where
    /// `poll_step` installs it; a later attachment replaces one still
    /// waiting. Returns whether the object runs from now.
    pub fn attach_policy(
        &mut self,
        object: alloc::boxed::Box<crate::engine::policy::loaded::Policy>,
    ) -> Result<bool> {
        let update = self.updates.issue()?;
        if self.pending_policy.is_some() {
            self.updates.superseded = self.updates.queued;
        }
        self.updates.queued = update;
        self.pending_policy = Some((object, crate::platform::envelope::now_ns()));
        if self.step_in_flight() {
            return Ok(false);
        }
        self.install_policy();
        if self.updates.failed == update { Err(Error::Invalid) } else { Ok(true) }
    }

    /// A rejected trial cannot fail the Step whose fence triggered it.
    fn install_policy(&mut self) {
        let Some((mut object, attached)) = self.pending_policy.take() else { return };
        let update = core::mem::take(&mut self.updates.queued);
        let Ok(migrated) = object.migrate_from(&self.loaded) else {
            self.updates.failed = update;
            return;
        };
        let before = self.engine.table;
        let incumbent = core::mem::replace(&mut self.loaded, object);
        // A hook may change the KV destinations before returning failure.
        // Only a validated round publishes swaps, placement and a new owner.
        let inputs = self.policy_inputs.clone();
        let table = if migrated { before } else { self.configured_placement };
        if self.publish_round(table).is_err() {
            self.loaded = incumbent;
            self.policy_inputs = inputs;
            self.updates.failed = update;
            return;
        }
        self.engine.planned_slot = None;
        self.updates.backup = Some((incumbent, before, self.updates.migrated));
        self.updates.previous = self.updates.active;
        self.updates.active = update;
        self.updates.migrated = migrated;
        let waited = crate::platform::envelope::now_ns().saturating_sub(attached);
        crate::log::note(
            b"ROLE_POLICY_INSTALLED instance=",
            &[(b"", self.instance), (b" step=", self.engine.serial), (b" waited_ns=", waited)],
        );
    }
    /// Restore the exact old mapping and placement once, at an idle boundary.
    /// Never replay stale KV destinations or roll back a later writer's update.
    pub(crate) fn rollback_policy(&mut self, expected: u64) -> Result<()> {
        if expected != 0 && self.updates.queued == expected {
            self.pending_policy = None;
            self.updates.queued = 0;
            self.updates.rolled_back = expected;
            return Ok(());
        }
        if self.step_in_flight() || self.pending_policy.is_some() || expected != self.updates.active {
            return Err(Error::State);
        }
        let (object, table, migrated) = self.updates.backup.take().ok_or(Error::State)?;
        self.loaded = object;
        self.engine.set_placement(table);
        self.policy_inputs.blocks.clear();
        self.updates.rolled_back = expected;
        self.updates.active = core::mem::take(&mut self.updates.previous);
        self.updates.migrated = migrated;
        Ok(())
    }

    /// The placement table this Instance's mechanism reads now.
    pub fn policy_table(&self) -> crate::engine::policy::abi::Placement {
        self.engine.table
    }
    /// Publish placement and adaptive-tier tables between Steps. Per-Request
    /// draft advice is handed to C4 when the next ready batch is selected.
    pub(crate) fn policy_round(&mut self) {
        let _ = self.publish_round(self.engine.table);
    }

    fn publish_round(&mut self, table: crate::policy::abi::Placement) -> Result<()> {
        let link = self.engine.native.as_mut().map_or(0, |native| native.link());
        // The model's own kept inputs, read before the object borrows the
        // engine mutably for its draft table.
        // The last published counter observation of the KV Object: input to
        // policy hooks, never a pin or a placement grant.
        let native = self.engine.native.as_ref();
        let counters = native.and_then(|native| native.placement_counters()).unwrap_or_default();
        let inputs = &mut self.policy_inputs;
        inputs.refresh(
            self.engine.seen.kv,
            native.and_then(|native| native.state_counts()),
        );
        let next = self.loaded.try_place(
            table,
            counters,
            link,
            native.map(|native| &**native),
            inputs,
        )?.unwrap_or(table);
        if next != self.engine.table {
            self.engine.set_placement(next);
        }
        Ok(())
    }
    /// A live Request, Step or KV move holds backing through its fence.
    pub fn holds_requests(&self) -> bool {
        self.accounting.live != 0 || self.step_in_flight() || self.kv_placement
    }
    /// Park only after Request/output work has drained. The engine's actual
    /// empty-batch Step owns placement; metadata alone cannot complete it.
    pub fn park(&mut self) -> Result<()> {
        self.park_from(InstanceState::Drained)
    }
    /// Close idle admission; the Image owner drains any KV move before the
    /// park's placement fence can publish Retained.
    pub(crate) fn park_idle(&mut self) -> Result<bool> {
        match self.park_from(if self.state == InstanceState::Drained { self.state } else { InstanceState::Ready }) {
            Ok(()) => Ok(true),
            Err(Error::State) => Ok(false),
            Err(error) => Err(error),
        }
    }
    /// Accept after Requests/Steps drain; a KV move keeps its original hold.
    fn park_from(&mut self, from: InstanceState) -> Result<()> {
        if self.state != from || self.accounting.live != 0 || self.step_in_flight() || self.placement.is_some() {
            return Err(Error::State);
        }
        self.engine.serial = crate::model::program::next_id(self.engine.serial)?;
        self.engine.planned_slot = None;
        self.placement = Some(crate::step::PlacementRequest { ticket: self.engine.serial, resident: false });
        self.state = InstanceState::Parking;
        Ok(())
    }
    /// When this Instance last had ready work (0: never), for the VRAM
    /// budget's park order.
    pub fn last_active_ns(&self) -> u64 {
        self.last_active_ns
    }
    /// A wake the owner measured: `wake_ns` from prepare through ready,
    /// reaching ready at `now`. It opens the window the VRAM budget counts
    /// this Instance's demand over.
    pub(crate) fn observe_wake(&mut self, wake_ns: u64, now: u64) {
        self.wake_ns = wake_ns;
        self.resident_since_ns = now;
        self.admitted_at_wake = self.accounting.admitted;
    }
    /// What the VRAM budget's value of this Instance is made of at `now`
    /// (`policy::budget::value`): the Requests admitted since its last wake
    /// and the time since, that wake's measured time, and the device bytes
    /// charged to it.
    pub fn budget_measured(&self, now: u64) -> crate::engine::policy::budget::Measured {
        crate::engine::policy::budget::Measured {
            requests: self
                .accounting
                .admitted
                .saturating_sub(self.admitted_at_wake),
            resident_ns: if self.resident_since_ns == 0 {
                0
            } else {
                now.saturating_sub(self.resident_since_ns)
            },
            wake_ns: self.wake_ns,
            vram_bytes: self.accounting.device,
        }
    }
    /// Its latest resident placement request's place in the order such
    /// requests were posted across Instances, for the wake order.
    pub fn placement_order(&self) -> u64 {
        self.placement_order
    }
    /// The earliest deadline among the requests waiting for this Instance
    /// since its latest wake was posted, for the wake order.
    pub fn waiting_deadline(&self) -> Option<u64> {
        (self.waiting_deadline != 0).then_some(self.waiting_deadline)
    }
    /// A request waiting for this Instance hands it its deadline on the
    /// owner clock (`server::stage::request_deadline`); 0 is a request
    /// without one. The earliest stands until the next wake is posted.
    pub fn note_waiting_deadline(&mut self, deadline: u64) {
        if deadline != 0 && (self.waiting_deadline == 0 || deadline < self.waiting_deadline) {
            self.waiting_deadline = deadline;
        }
    }
    /// Record what the owner measured of this Instance's last Step, so
    /// `activate` can route by it.
    pub fn observe(&mut self, seen: &crate::engine::policy::Observation) {
        {
            let seen = &mut self.engine.seen;
            if let Some(usage) = seen.kv_pending.take() {
                seen.kv = Some(usage);
                // The same publication folds it into the KV hot/cold table.
                seen.heat.observe(core::mem::take(&mut seen.kv_accesses), crate::platform::envelope::now_ns());
            }
            if let Some(usage) = seen.state_pending.take() {
                seen.state = Some(usage);
            }
        }
        (self.step_ns, self.observed) = (seen.elapsed_ns, self.observed + 1);
        let slot = crate::engine::policy::SELECT_GPU;
        if seen.busy_ns != 0 {
            self.tier.bytes_per_second[slot] = self.tier.bytes_per_second[slot].max(seen.busy_ns);
        }
        if seen.tokens != 0 {
            // Route compares per-token latency; zero means unknown, never free.
            self.tier.latency_ns[slot] = (seen.elapsed_ns / u64::from(seen.tokens)).max(1);
        }
        self.policy_round();
    }
    /// A newly bound model counts from zero, so its policy object starts
    /// over, from the Instance's policy's table. A refused mapping keeps the
    /// one that runs, with what it learned.
    pub(crate) fn restart_placement(&mut self) {
        self.updates.backup = None;
        self.updates.previous = 0;
        self.updates.migrated = false;
        let _ = self.loaded.restart();
        self.policy_inputs.blocks.clear();
        self.engine.set_placement(self.configured_placement);
    }
    /// Post the engine's empty-batch placement Step that brings a `Retained` or
    /// `Activating` Instance back into service, invalidating prefix lookups first.
    /// The Image owner publishes arrival at the binding fence.
    pub fn activate(&mut self) -> Result<()> {
        // A just-registered Instance activates from `Activating`; one that was
        // parked activates from `Retained`. Both post the engine's own
        // empty-batch placement Step, which is the fence readiness waits on.
        // An unloaded Instance keeps its entry and its Image: the entry's
        // state is `0` ("unloaded") rather than gone, so `load` reaches here
        // with `Retired` and the same resident placement rebuilds the model
        // over the retained owner's body, upload and program list. That is
        // the C's unload/load pair, where `load` re-posted the Image from
        // disk to the same service.
        if self.state == InstanceState::Retired {
            self.accounting.host = self.image.bounds.weights_host + self.prefix_charged;
            self.accounting.device = self.image.bounds.weights_device;
            self.state = InstanceState::Activating;
        }
        // Restoring the Image's accounting does not make the Instance Ready.
        // The resident placement below rebuilds the body, resources and
        // acceptance over the same retained owner and fences the activation,
        // so the state it starts from is `Activating`.
        if !matches!(
            self.state,
            InstanceState::Retained | InstanceState::Activating
        ) || self.placement_request().is_some()
        {
            return Err(Error::State);
        }
        // Cost routing: a measured CPU tier cheaper than the GPU keeps the
        // weights where the copy already put them, and `activate` restores the
        // resident program instead. Nothing measured yet means the GPU, which
        // is what the resident program is for.
        let resident = !matches!(
            self.loaded.route(&self.tier),
            Some(crate::engine::policy::SELECT_CPU)
        );
        self.engine.serial = crate::model::program::next_id(self.engine.serial)?;
        self.placement = Some(crate::step::PlacementRequest { ticket: self.engine.serial, resident });
        self.placement_order = PLACEMENTS.fetch_add(1, core::sync::atomic::Ordering::Relaxed) + 1;
        self.waiting_deadline = 0;
        self.state = InstanceState::Restoring;
        Ok(())
    }
    /// Publish readiness after an activation Step has fenced.
    ///
    /// Registration writes `Activating`, not `Ready`. The C set ready after
    /// the weights, initial state and channel were proven; for a typed
    /// Instance those arrive through this call, which is made only when the
    /// caller holds that proof - the device's own completion, not the fact
    /// that an Image was parsed.
    pub fn complete_activation(&mut self) {
        self.state = InstanceState::Ready;
    }
    /// The queue as the loaded plan hook reads it: what is waiting, the rows it
    /// would take, and this Image's own row capacity. A request's rows are
    /// its prompt plus its output, so the figure is a bound rather than a
    /// measurement - the policy only needs it to decide how many to take.
    pub fn queue(&self) -> crate::engine::policy::Queue {
        let (waiting, _, rows) = self.request_counts();
        // The capacity is the Image's batch bound; the `batch` policy
        // turns it into the Step's rows.
        let capacity = self.image.bounds.max_batch as u64;
        crate::engine::policy::Queue {
            waiting: u32::try_from(waiting).unwrap_or(u32::MAX),
            rows,
            capacity,
        }
    }
    /// Owner snapshot: queued work, device/output work and rows, without clocks.
    pub fn request_counts(&self) -> (u64, u64, u64) {
        let pending = |r: &Request| r.restoring.is_none() && matches!(
            r.state,
            RequestState::Runnable | RequestState::Cancelling
        );
        let mut running = 0;
        let mut rows = 0;
        for r in self.requests.iter().flatten() {
            if r.state != RequestState::Cancelled {
                rows += u64::from(r.admission.output).saturating_add(u64::from(r.position));
            }
            running += u64::from(!pending(r));
        }
        if self.flight.is_some() {
            for work in self.engine.posted_rows() {
                running += u64::from(pending(self.requests[work.handle.slot as usize].as_ref().unwrap()));
            }
        }
        (self.accounting.live - running, running, rows)
    }
    /// Update weight charges only after the Image's placement has completed.
    pub(crate) fn placement_weights(&mut self, host: u64, device: u64) -> Result<()> {
        let charged = host
            .checked_add(self.prefix_charged)
            .ok_or(Error::Capacity)?;
        self.accounting.host = charged;
        self.accounting.device = device;
        Ok(())
    }
    /// The most events one `poll_step` can return: the batch width, doubled for a
    /// mixed-step engine, capped by the slot count.
    pub fn event_capacity(&self) -> usize {
        self.requests.len().min(
            self.image
                .bounds
                .max_batch
                .saturating_mul(if self.engine.native.as_ref().is_some_and(|native| native.mixed()) { 2 } else { 1 }),
        )
    }
    /// A copy of the lifetime counters, including the bytes charged now.
    pub fn accounting(&self) -> Accounting {
        self.accounting
    }
    /// Reserve a Request and return its Handle. The prompt must be nonempty, no
    /// longer than `max_prompt`, every token below the vocabulary, and prompt plus
    /// output within `max_sequence`; `output` must be in `1..=max_output`, and the
    /// session/request pair must name no live Request. An uncertain prefix restore
    /// fails the Instance.
    pub fn admit(&mut self, a: Admission, prompt: &[u32]) -> Result<Handle> {
        if self.state != InstanceState::Ready || self.engine.training_active() || self.kv_placement {
            return Err(Error::State);
        }
        let b = self.image.bounds;
        let n = u32::try_from(prompt.len()).map_err(|_| Error::Invalid)?;
        if !a.sampling.is_valid() || a.session == 0
            || a.request == 0
            || n == 0
            || n > b.max_prompt
            || a.output == 0
            || a.output > b.max_output
            || n.checked_add(a.output)
                .filter(|n| *n <= b.max_sequence)
                .is_none()
            || prompt.iter().any(|t| *t >= b.vocab || *t > i32::MAX as u32)
            || u64::from(n) + u64::from(a.output) > self.state_ceiling()
        {
            return Err(Error::Invalid);
        }
        if self
            .requests
            .iter()
            .flatten()
            .any(|r| r.admission.session == a.session && r.admission.request == a.request)
        {
            return Err(Error::Invalid);
        }
        let host = self
            .accounting
            .host
            .checked_add(b.request_host)
            .ok_or(Error::Capacity)?;
        let device = self
            .accounting
            .device
            .checked_add(b.request_device)
            .ok_or(Error::Capacity)?;
        if host > self.host_limit() || device > b.device {
            return Err(Error::Capacity);
        }
        let limit = self.requests.len();
        let slot = rotation(self.admission_cursor, limit)
            .find(|i| self.requests[*i].is_none())
            .ok_or(Error::Capacity)?;
        let cacheable = a.sharing_scope != 0 && self.engine.prefix.enabled();
        let handle = Handle { slot: slot as u32,
        };
        let r = Request {
            cacheable,
            started_ns: 0,
            restoring: None,
            retire_after_publish: None,
            admission: a,
            handle,
            state: RequestState::Runnable,
            prompt: n,
            position: 0,
            token: 0,
            sequence: 0,
            deadline: a.first_deadline,
        };
        let native = self.engine.native.as_mut().ok_or(Error::State)?;
        match native.reserve(r.work(), prompt, a.output) {
            Err(Error::Capacity) => {
                self.engine.prefix.invalidate_kv();
                native.reserve(r.work(), prompt, a.output)?;
            }
            result => result?,
        }
        if !a.sampling.is_greedy() {
            if let Err(e) = native.set_sampling(r.work(), a.sampling) {
                let _ = native.release(r.work());
                return Err(e);
            }
        }
        self.engine.planned_slot = None;
        self.requests[slot] = Some(r);
        self.admission_cursor = (slot + 1) % limit;
        self.accounting.live += 1;
        self.accounting.admitted += 1;
        self.accounting.peak = self.accounting.peak.max(self.accounting.live);
        self.accounting.host = host;
        self.accounting.device = device;
        if a.sharing_scope != 0 {
            let result = self
                .engine
                .start_prefix_restore(r.work(), prompt, a.sharing_scope);
            match result {
                Ok(result) => self.accept_prefix_restore(slot, result),
                Err(_) => return Err(self.reset(
                    b"ROLE_INSTANCE_FAILED step=prefix_restore image_layout=", Error::Engine,
                )),
            }
        }
        Ok(handle)
    }
    fn accept_prefix_restore(&mut self, slot: usize, result: PrefixRestore) {
        self.engine.planned_slot = None;
        let r = self.requests[slot].as_mut().unwrap();
        match result {
            PrefixRestore::Pending(ticket) => {
                r.restoring = Some(ticket);
            }
            PrefixRestore::Miss => {
                r.restoring = None;
            }
            PrefixRestore::Restored(receipt) => {
                // A cancelled transfer may finish successfully; the data fence
                // retires, but cancellation must never publish a serving hit.
                r.restoring = None;
                if r.state != RequestState::Cancelling {
                    r.position = receipt.consumed;
                }
            }
        }
    }
    fn poll_prefix_restores(&mut self) -> Result<()> {
        for slot in 0..self.requests.len() {
            if let Some(ticket) = self.requests[slot].as_mut().and_then(|r| r.restoring.take()) {
                match self.engine.prefix.poll_restore(ticket) {
                    Ok(result) => self.accept_prefix_restore(slot, result),
                    Err(_) => return Err(self.reset(
                        b"ROLE_INSTANCE_FAILED step=prefix_restore image_layout=", Error::Engine,
                    )),
                }
            }
        }
        Ok(())
    }
    fn request(&self, session: u64, h: Handle) -> Result<&Request> {
        self.requests
            .get(h.slot as usize)
            .and_then(Option::as_ref)
            .filter(|r| r.admission.session == session)
            .ok_or(Error::Invalid)
    }
    /// Ask for cancellation. `Done` and `Cancelled` are settled and return `Ok`;
    /// anything else publishes `Cancelling` and keeps the reservation until the
    /// device fences and the transport acknowledges.
    pub fn cancel(&mut self, session: u64, h: Handle) -> Result<()> {
        let state = self.request(session, h)?.state;
        if matches!(state, RequestState::Done | RequestState::Cancelled) {
            return Ok(());
        }
        let slot = h.slot as usize;
        if state != RequestState::Cancelling {
            self.engine.planned_slot = None;
            self.requests[slot].as_mut().unwrap().state = RequestState::Cancelling;
            if let Some(ticket) = self.requests[slot].unwrap().restoring {
                self.engine.prefix.cancel(ticket, None);
            }
        }
        Ok(())
    }
    /// Cancel every unsettled Request of `session` (one connection's), as
    /// `cancel` does each; returns how many were asked to stop.
    pub fn cancel_session(&mut self, session: u64) -> Result<usize> {
        let mut cancelled = 0;
        for slot in 0..self.requests.len() {
            if let Some(h) = self.requests[slot].as_ref().filter(|r| r.admission.session == session
                && !matches!(r.state, RequestState::Done | RequestState::Cancelling | RequestState::Cancelled))
                .map(|r| r.handle)
            {
                self.cancel(session, h)?;
                cancelled += 1;
            }
        }
        Ok(cancelled)
    }
    /// First acknowledge each output; after the last, separately retire the
    /// transport reference. No descriptor/arena reuse while a frame is pending.
    pub fn acknowledge(&mut self, session: u64, h: Handle, now: u64) -> Result<()> {
        let r = *self.request(session, h)?;
        if r.state == RequestState::Completing {
            let r = self.requests[h.slot as usize].as_mut().unwrap();
            r.state = if r.sequence == r.admission.output {
                RequestState::Done
            } else {
                RequestState::Runnable
            };
            r.deadline = now.saturating_add(r.admission.token_interval);
            if self.policy == Policy::Deadline && self.requests.iter().flatten().filter(|r| r.ready()).take(2).count() > 1 {
                self.engine.planned_slot = None;
            }
            return Ok(());
        }
        if !matches!(r.state, RequestState::Done | RequestState::Cancelled) {
            return Err(Error::State);
        }
        if self.flight.is_some_and(|_| {
            self.engine.posted_rows()
                .iter()
                .any(|work| work.handle == h)
        }) {
            // A terminal output may leave at its compute fence. Its transport
            // reference is acknowledged exactly once; the retained Flight
            // keeps the original buffers, slot and accounting through copying.
            self.requests[h.slot as usize]
                .as_mut()
                .unwrap()
                .retire_after_publish = Some(now);
            return Ok(());
        }
        self.engine.planned_slot = None;
        if self.engine.native.as_mut().ok_or(Error::State)
            .and_then(|native| native.release(r.work())).is_err()
        {
            return Err(self.reset(
                b"ROLE_INSTANCE_FAILED step=acknowledge image_layout=",
                Error::Engine,
            ));
        }
        // The terminal transport reference has been acknowledged and the
        // engine released its actual reservation. Not an inferred completion
        // from admission, a timeout, or a merely posted model Step.
        self.requests[h.slot as usize] = None;
        self.accounting.live -= 1;
        self.accounting.released += 1;
        self.accounting.host -= self.image.bounds.request_host;
        self.accounting.device -= self.image.bounds.request_device;
        if self.state == InstanceState::Quiescing && self.accounting.live == 0 {
            self.state = InstanceState::Drained;
        }
        Ok(())
    }
    /// Whether a submitted Step is still outstanding.
    pub fn step_in_flight(&self) -> bool {
        self.flight.is_some() || self.engine.task.is_some()
    }
    /// Log once when the in-flight Step has not retired within `STEP_STALL_NS`.
    pub(crate) fn report_step_stall(&mut self, id: u64, now: u64) {
        const STEP_STALL_NS: u64 = 10_000_000_000;
        let Some(flight) = self.flight.as_mut().filter(|f| !f.stalled) else { return };
        let elapsed = now.saturating_sub(flight.posted_at);
        if elapsed < STEP_STALL_NS { return; }
        flight.stalled = true;
        crate::log::note(b"ROLE_STEP_STALL instance=", &[
            (b"", id), (b" ticket=", flight.step), (b" elapsed_ms=", elapsed / 1_000_000),
        ]);
    }
    /// Prepare N+1 in its original slot. The posted row copy remains owned by N.
    pub(crate) fn prepare_step(&mut self) -> Result<bool> {
        if self.engine.training_active() { return Ok(false); }
        if self.kv_placement { return Ok(false) }
        let predecessor = self.flight.is_some();
        if self.engine.planned_slot.is_some() { return Ok(true); }
        let Some(native) = self.engine.native.as_ref() else { return Ok(false) };
        let Some(slot) = native.program_slots().reserve() else { return Ok(false) };
        let requests = &self.requests;
        // Planning cannot mutate N's separately retained posted rows.
        let posted = if self.flight.is_some_and(|f| !f.answered) { self.engine.posted_rows() } else { &[] };
        let mut restoring = false;
        // Project N's accepted rows once into the existing candidate workspace.
        for i in 0..self.requests.len() {
            if let Some(r) = requests[i] {
                restoring |= r.restoring.is_some();
                self.batch[i] = r.work();
            }
        }
        for previous in posted {
            let w = &mut self.batch[previous.handle.slot as usize];
            w.position = if w.position < w.count { (w.position + previous.count).min(w.count) } else { w.position + 1 };
        }
        let mut n = 0;
        for i in 0..self.requests.len() {
            let w = self.batch[i];
            self.batch[i].handle.slot = u32::MAX;
            let Some(r) = requests[i].as_ref() else { continue };
            if !r.ready() || !predecessor && !native.committed_output(Work { count: 1, ..r.work() }).is_ok_and(|token| token.is_none()) { continue; }
            if w.position != r.position && w.position >= r.prompt && r.sequence + 1 == r.admission.output { continue; }
            let mut tokens = r.prompt.saturating_sub(w.position).max(1);
            if w.position < r.prompt && self.engine.prefix.enabled() && r.cacheable && tokens > 1 {
                if let Some(limit) = native.preferred_prefix_tokens(w.position, tokens - 1)? {
                    tokens = tokens.min(limit);
                }
            }
            self.ready[n] = crate::engine::policy::batch::ReadyRequest {
                work: w, ready_tokens: tokens, deadline: r.deadline,
                proposals: 0,
            };
            self.batch[i] = w;
            n += 1;
        }
        if restoring { return Ok(n != 0); }
        let order = crate::engine::policy::batch::RowPolicy {
            cursor: self.flight.map_or(self.cursor, |f| (f.first + 1) % self.requests.len()),
            policy: self.policy as u32,
            last_phase: self.flight.map(|f| f.phase).or(self.last_phase).map_or(2, |p| p as u32), mixed: native.mixed(),
            max_batch: self.image.bounds.max_batch, budget: self.limits.step,
        };
        self.engine.prepare_step(slot, order, self.batch, &mut self.ready[..n],
            &mut self.loaded, &self.policy_inputs)?;
        Ok(n != 0)
    }
    /// Seal after predecessor Commit; only returned tokens and writer ownership remain.
    pub fn submit_step(&mut self, now: u64) -> Result<bool> {
        if self.kv_placement { return Ok(false) }
        if self.step_in_flight() { return Err(Error::State); }
        self.install_policy();
        if self.engine.training_active() {
            return self.engine.submit_batch(&[], &mut self.loaded, &self.policy_inputs)
                .map(|_| true).map_err(|error| self.reset(b"ROLE_TRAINING_RESET image=", error));
        }
        // A shared COPY channel is leased or faulting: retry on the next owner turn.
        if self.engine.copy_pool.is_some_and(|pool| unsafe { pool.saturated() }) { return Ok(false); }
        if self.prepare_step()? { self.last_active_ns = now; }
        let Some((_, _, _)) = self.engine.planned_slot.as_ref() else { return Ok(false) };
        let n = self.engine.program_planner.as_ref().unwrap().intent().entries.len();
        for w in &mut self.batch[..n] { w.token = self.requests[w.handle.slot as usize].unwrap().token; }
        let submitted_ns = crate::platform::envelope::now_ns();
        let planned = self.engine.submit_batch(&mut self.batch[..n], &mut self.loaded, &self.policy_inputs);
        let (phase, first) = match planned {
            Ok(Some(plan)) => plan,
            Ok(None) => { self.engine.planned_slot = None; return Ok(false); }
            Err(error) => return Err(self.reset(b"ROLE_INSTANCE_FAILED step=batch_submit image_layout=", error)),
        };
        for w in self.engine.posted_rows() {
            let r = self.requests[w.handle.slot as usize].as_mut().unwrap();
            if r.started_ns == 0 {
                r.started_ns = submitted_ns;
                crate::log::defer_note(b"ROLE_REQUEST_STARTED session=", &[
                    (b"", r.admission.session), (b" request=", u64::from(w.request)),
                    (b" start_ns=", r.started_ns), (b" cached_input_tokens=", u64::from(r.position)),
                ]);
            }
            if crate::log::trace::ON {
                crate::log::trace::positions(b"TRACE_SUBMIT instance=", &[
                    (b"", self.instance), (b" step=", self.engine.serial),
                    (b" session=", r.admission.session), (b" request=", u64::from(w.request)),
                    (b" handle=", u64::from(w.handle.slot)), (b" position=", u64::from(w.position)),
                    (b" rows=", u64::from(w.count)),
                    (b" prefill=", u64::from(phase == Phase::Prefill && w.position < r.prompt)),
                ]);
            }
        }
        self.flight = Some(Flight {
            phase, first, step: self.engine.serial, posted_at: now,
            publish_cursor: 0, publish_ticket: None, answered: false, stalled: false,
        });
        Ok(true)
    }
    // Snapshot publication is part of this Flight's lifetime. No next Step
    // may mutate its producing bank; terminal transport retirement also waits
    // for the selected publications. Providers own storage/key matching.
    /// Whether this row still owes its original snapshot publication.
    fn prefix_publication_due(&self, flight: &Flight, row: usize) -> bool {
        let w = self.engine.posted_rows()[row];
        let r = self.requests[w.handle.slot as usize].unwrap();
        // Once the Step has answered, the Request's position is already
        // past this Step's rows.
        let prefill = flight.phase == Phase::Prefill && w.position < r.prompt;
        let position = if flight.answered {
            r.position
        } else if prefill {
            r.position
                .saturating_add(self.engine.posted_rows()[row].count)
                .min(r.prompt)
        } else {
            r.position + 1
        };
        // A final generated answer still owns its committed input state.
        // Publish that consumed sequence before transport can release it,
        // using the same Flight/ticket/fence as prompt checkpoints.
        let finished =
            position >= r.prompt && r.sequence + u32::from(!flight.answered) == r.admission.output;
        let eligible = !matches!(r.state, RequestState::Cancelling | RequestState::Cancelled)
            && r.cacheable
            && self.engine.prefix.enabled()
            && (prefill || finished);
        eligible
    }
    fn poll_prefix_publications(&mut self) -> Result<bool> {
        let mut flight = self.flight.ok_or(Error::State)?;
        self.engine.prefix.set_capacity(crate::memory::Tier::Ram, self.host_limit()
            .saturating_sub(self.accounting.host.saturating_sub(self.prefix_charged)));
        while flight.publish_cursor < self.engine.posted_rows().len() {
            let row = flight.publish_cursor;
            flight.publish_cursor += 1;
            if !self.prefix_publication_due(&flight, row) { continue; }
            let ticket = match flight.publish_ticket { Some(ticket) => ticket, None => crate::model::program::next_id(self.engine.serial)? };
            let w = self.engine.posted_rows()[row];
            let scope = self.requests[w.handle.slot as usize].unwrap().admission.sharing_scope;
            let result = self.engine.prefix.start_save(&**self.engine.native.as_ref().ok_or(Error::State)?, w, scope, ticket);
            self.refresh_prefix_charge();
            match result {
                Ok(PrefixPublish::Pending(_)) => { flight.publish_ticket = Some(ticket); self.engine.serial = ticket; }
                Ok(_) | Err(Error::Capacity) => {}
                Err(_) => return Err(self.reset(b"ROLE_INSTANCE_FAILED step=batch_publish image_layout=", Error::Engine)),
            }
        }
        self.flight = Some(flight);
        let Some(ticket) = flight.publish_ticket else { return Ok(true); };
        for row in 0..self.engine.posted_rows().len() {
            let w = self.engine.posted_rows()[row];
            if self.requests[w.handle.slot as usize].unwrap().state == RequestState::Cancelling {
                self.engine.prefix.cancel(ticket, Some(w));
            }
        }
        Ok(!matches!(self.engine.prefix.poll_save(ticket), PrefixPublish::Pending(_)))
    }
    /// Poll once, returning None while compute or snapshot copies own this Step.
    /// Only the returned event prefix is written; the remaining slots are untouched.
    pub fn poll_step(&mut self, events: &mut [Option<Event>], now: u64) -> core::result::Result<Option<usize>, (Error, usize)> {
        let mut emitted = 0;
        let result = (|| {
            let training = self.engine.training_active();
            if !training && events.len()
                < self
                    .flight
                    .map_or(usize::from(self.requests.len() != 0), |_| self.engine.posted_rows().len())
            {
                return Err(Error::Capacity);
            }
            self.poll_prefix_restores()?;
            if training || self.engine.task.is_some() {
                let n = self.flight.map_or(0, |_| self.engine.posted_rows().len());
                let completed = self.engine.poll_batch(&mut self.output[..n]);
                self.engine.note_wait(now);
                match completed {
                    Ok(false) => return Ok(None),
                    Ok(true) => {}
                    Err(error) => return Err(self.reset(b"ROLE_INSTANCE_FAILED step=batch_poll image_layout=", error)),
                }
                if training {
                    if !self.step_in_flight() { self.install_policy(); }
                    return Ok(Some(0));
                }
            }
            let Some(mut flight) = self.flight else {
                return self.answer(None, events, false, now).map(Some);
            };
            let n = self.engine.posted_rows().len();
            // The Step answers at its compute fence. The prompt checkpoints it
            // publishes (design.md: "prompt checkpoints ... use `Commit`") copy
            // state that only this Instance's next Step writes, so the flight,
            // not the answer, waits for them: 27B's first tokens at B16 waited
            // for 16 serial checkpoints (`bench-qwen38-27b-nvfp4-modelos-fixed-r1`,
            // 2,790 to 2,851 ms). A Step with a row being cancelled answers
            // after them. Terminal answers can leave
            // at this fence too: acknowledge records their transport release while
            // the Flight retains every buffer read by the snapshot copy.
            let answered_now = !flight.answered && self.engine.posted_rows().iter().all(|work| {
                self.requests[work.handle.slot as usize]
                    .is_some_and(|request| request.state != RequestState::Cancelling)
            });
            if answered_now {
                emitted = self.answer(Some(&flight), events, false, now)?;
                flight.answered = true;
                self.flight = Some(flight);
                if events[..emitted]
                    .iter()
                    .flatten()
                    .any(|event| event.terminal)
                    && self.engine.posted_rows()[..n]
                        .iter()
                        .enumerate().any(|(row, _)| self.prefix_publication_due(&flight, row))
                {
                    // Let the owner drain the already-fenced terminal event before
                    // starting a snapshot's CPU mapping/preparation. The next poll
                    // starts that same copy; this Flight still owns every source.
                    return Ok(Some(emitted));
                }
            }
            if !self.poll_prefix_publications()? {
                return Ok((answered_now && emitted != 0).then_some(emitted));
            }
            // All request buffers remain owned until compute AND snapshot fences.
            self.flight = None;
            // A Step that answered early still owes its rows cancelled since.
            emitted += self.answer(Some(&flight), &mut events[emitted..], flight.answered, now)?;
            // Both source/copy fences drained. A transport already acknowledged
            // its terminal output owes no further callback to release this state.
            for row in 0..n {
                let slot = self.engine.posted_rows()[row].handle.slot as usize;
                let release = self.requests[slot].as_mut().and_then(|request| {
                    request
                        .retire_after_publish
                        .take()
                        .map(|at| (request.admission.session, request.handle, at))
                });
                if let Some((session, handle, acknowledged)) = release {
                    let now = crate::platform::envelope::now_ns().max(acknowledged);
                    self.acknowledge(session, handle, now)?;
                }
            }
            self.last_phase = Some(flight.phase);
            self.cursor = (flight.first + 1) % self.requests.len();
            self.accounting.steps += n as u64;
            // This is the fence an object attached during the Step waits for;
            // installing here keeps it from waiting on an Instance gone idle.
            self.install_policy();
            Ok(Some(emitted))
        })();
        result.map_err(|error| (error, emitted))
    }
    /// Publish Step answers, or earlier committed outputs when no Step is open.
    /// `cancelled_only` answers just the rows being cancelled.
    fn answer(
        &mut self,
        flight: Option<&Flight>,
        events: &mut [Option<Event>],
        cancelled_only: bool,
        now: u64,
    ) -> Result<usize> {
        let n = flight.map_or(self.requests.len(), |_| self.engine.posted_rows().len());
        let mut emitted = 0;
        for j in 0..n {
            let w = if flight.is_some() {
                self.engine.posted_rows()[j]
            } else {
                // Earlier committed answers need no empty Step or device queues.
                let slot = (self.cursor + j) % self.requests.len();
                let Some(r) = self.requests[slot].filter(|r| r.restoring.is_none()
                    && (r.ready() || r.state == RequestState::Cancelling)) else {
                    continue;
                };
                Work { count: 1, ..r.work() }
            };
            let r = self.requests[w.handle.slot as usize].as_mut().unwrap();
            let prefill = flight.is_some_and(|f| f.phase == Phase::Prefill && w.position < r.prompt);
            if r.state == RequestState::Cancelling {
                r.state = RequestState::Cancelled;
                events[emitted] = Some(Event {
                    handle: r.handle,
                    request: r.admission.request,
                    session: r.admission.session,
                    token: 0,
                    sequence: r.sequence,
                    terminal: true,
                    cancelled: true,
                });
                emitted += 1;
                if flight.is_none() { return Ok(emitted); }
                continue;
            }
            if cancelled_only {
                continue;
            }
            let token = if flight.is_some() {
                self.output[j]
            } else {
                let Some(token) = self.engine.native.as_ref().map_or(Ok(None), |native| native.committed_output(w))? else {
                    continue;
                };
                token
            };
            // A decode row riding in a mixed Prefill Step advances one token.
            r.position = if prefill {
                r.position
                    .saturating_add(self.engine.posted_rows()[j].count)
                    .min(r.prompt)
            } else {
                r.position + 1
            };
            if flight.is_none() { self.engine.planned_slot = None; }
            if r.phase() == Phase::Prefill {
                continue;
            }
            r.sequence += 1;
            if r.sequence == 1 || r.sequence == r.admission.output {
                crate::log::defer_note(b"ROLE_REQUEST_OUTPUT session=", &[
                    (b"", r.admission.session), (b" request=", u64::from(r.admission.request)),
                    (b" sequence=", u64::from(r.sequence)), (b" now_ns=", crate::platform::envelope::now_ns()),
                ]);
            }
            r.token = token;
            r.state = RequestState::Completing;
            if self.engine.planned_slot.is_some() && self.engine.native.as_ref().unwrap()
                .committed_output(Work { count: 1, ..r.work() })?.is_some() {
                self.engine.planned_slot = None;
            }
            events[emitted] = Some(Event {
                handle: r.handle,
                request: r.admission.request,
                session: r.admission.session,
                token: r.token,
                sequence: r.sequence,
                terminal: r.sequence == r.admission.output,
                cancelled: false,
            });
            emitted += 1;
            if flight.is_none() {
                self.cursor = (w.handle.slot as usize + 1) % self.requests.len();
                return Ok(emitted);
            }
        }
        if let Some(flight) = flight.filter(|_| !cancelled_only) {
            let elapsed_ns = now.saturating_sub(flight.posted_at);
            let busy = self.engine.busy;
            if crate::log::trace::ON || events[..emitted].iter().flatten().any(|e| e.sequence == 1 || e.terminal) {
                let (read, copy) = self.engine.native.as_ref().map_or((0, 0), |native| native.fill());
                let read_ns = read.saturating_sub(self.engine.fill_base.0);
                let filled_ns = copy.saturating_sub(self.engine.fill_base.1);
                crate::log::defer_note(
                    b"ROLE_ROUND_PROFILE instance=",
                    &[
                        (b"", self.instance),
                        (b" step=", flight.step),
                        (b" batch=", n as u64),
                        (b" tokens=", emitted as u64),
                        (b" wall_ns=", elapsed_ns),
                        (b" pass_ns=", now),
                        (b" fill_ns=", read_ns),
                        (b" copy_ns=", busy.copy_ns.saturating_add(filled_ns)),
                        (b" kernel_ns=", busy.kernel_ns),
                        (b" cpu_ns=", busy.cpu_ns),
                        (b" wait_ns=", self.engine.wait_ns),
                    ],
                );
            }
            if emitted != 0 {
                // Device busy time 0 means unknown; elapsed time is the owner's post-to-answer clock.
                self.observe(&crate::engine::policy::Observation {
                    tokens: emitted as u32,
                    elapsed_ns,
                    busy_ns: busy.total(),
                });
            }
        }
        Ok(emitted)
    }
    /// Close admission and drain: `Drained` at once when nothing is live, else
    /// `Quiescing` until the last `acknowledge`. Must precede `retire` and
    /// `park`; a registered but never activated Instance drains here.
    pub fn quiesce(&mut self) -> Result<()> {
        if self.engine.training_active() || self.kv_placement { return Err(Error::State); }
        // An Instance that never activated holds no Request: admission is
        // closed until the fence, so it drains at once rather than leaking.
        if self.state == InstanceState::Activating && self.accounting.live == 0 {
            self.state = InstanceState::Drained;
            return Ok(());
        }
        if self.state != InstanceState::Ready {
            return Err(Error::State);
        }
        self.engine.planned_slot = None;
        self.state = if self.accounting.live == 0 {
            InstanceState::Drained
        } else {
            InstanceState::Quiescing
        };
        Ok(())
    }
    /// Release the prefix reservation and unload the engine, publishing `Retired`
    /// for the Instance and its Image. Legal only from `Drained` or `Retained`, so
    /// every Request must be acknowledged and every Step fenced first. A State
    /// refusal keeps the same drained Instance for a later retirement attempt.
    pub fn retire(&mut self) -> Result<()> {
        if !matches!(self.state, InstanceState::Drained | InstanceState::Retained) {
            return Err(Error::State);
        }
        match self.engine.unload() {
            Ok(()) => {}
            // The idle runtime may still own its worker while the stop is
            // acknowledged. Keep this Instance and its reservations retryable.
            Err(Error::State) => return Err(Error::State),
            Err(_) => return Err(Error::Engine),
        }
        self.state = InstanceState::Retired;
        self.accounting.host = self.prefix_charged;
        self.accounting.device = 0;
        Ok(())
    }
    pub fn needs_poll(&self) -> bool {
        self.engine.task.is_some()
            || matches!(self.state, InstanceState::Ready | InstanceState::Quiescing)
            && (self.flight.is_some()
                || self.requests.iter().flatten().any(|r| {
                    r.restoring.is_some()
                        || r.state == RequestState::Cancelling
                        || r.ready() && !self.kv_placement
                }))
    }
}

/// Resident placement requests posted so far, across all Instances: the
/// clock-free order the VRAM budget wakes parked Instances in.
static PLACEMENTS: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

#[cfg(test)]
#[path = "objects_tests/tests.rs"]
pub(crate) mod tests;
