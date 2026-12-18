# Changing a running guest in place, and ranking candidates inside it

Source baseline `f13a0818d` (2026-12-16). Proposal only: nothing here was built
for, or run on, a GPU. Numbers marked (prior analysis) come from an analysis of
this repository's `results/` and git history made outside the repository on
2026-12-16; every other claim cites a line.

Three pull requests carry the first steps; each is host-tested only:

- `fix/flash-window-policy-hooks`: gap 3 below.
- `feat/policy-attach-at-step-boundary`: stage 1 below.
- `feat/resident-paired-windows`: the paired-window driver in the last part.

## What exists

- A policy is an ELF shared object loaded into a running Instance
  (`os/engine/policy/loaded.rs:147-181`), attached through
  `POST /modelos/control/policy-object/<id>` (`os/server/http.rs:214`,
  `os/server/serve.rs:816-823`). It serves six hooks
  (`os/policy-abi/src/lib.rs:34-39`): placement, tier, draft, Join, route, plan.
- The design already asks for this: "new policies and kernels join a running
  system without a rebuild" (`docs/design.md:113-114`), "A policy is loaded into
  a running Instance and attached to its hooks" (`docs/design.md:154-156`),
  "Every policy goes through a table (377)" (`docs/design.md:143-146`).
- Gap 1 (resolved by #151, cfab7a26f): `Instance::attach_policy` refused while
  a Step was in flight (`os/engine/objects.rs:847-849` at `f13a0818d`). The owner
  posts the next Step in the same pass that polls the last one
  (`os/engine/owner_loop.rs:36-65`), and the control reply runs between passes
  (`os/engine/owner/mod.rs:203-205`), so an Instance under continuous load was
  refused every time (reading of the code; not run). The object is now kept and
  `poll_step` installs it at that Step's fence (`os/engine/objects.rs:857-862`,
  `:1631`); one unit test attaches with a Step in flight
  (`os/engine/objects_tests/tests.rs:722`). The other attaches in the tree attach
  to an idle Instance (`os/engine/owner/registry_tests.rs:400-432`,
  `os/server/serve_tests.rs:550-640`, `eval/boot.py:436-445`). No index row
  has a policy-object run (prior analysis: 0 of 4,725).
- Gap 2: pacing (`step_baseline`, `os/engine/objects.rs:1778-1791`;
  `schedule::Table::choose`, `os/engine/policy/schedule.rs:63-84`), admission
  (`os/engine/policy/admission.rs:81-110`) and the VRAM/RAM budget
  (`os/engine/image_activation/lifecycle.rs`) are compiled, not tables a loaded
  object writes. Pacing alone changed in five commits recorded at
  `docs/todo.md:458` (e8609c447, 4476efb6e, 676c4d480, 4755f14af, 1353e8918),
  each needing a rebuild, a reboot and a GPU run.
- Gap 3: `tests/support/flash_window_policy.rs` does not export
  `mos_policy_hooks`, which the loader has required since 0319f8ea7
  (`loaded.rs:170-172`), so `flash-image-decoder --policy` refuses it with
  "invalid policy object" (reproduced on a host build). Fixed separately in
  `fix/flash-window-policy-hooks`.

## The line between the fixed base and the swappable part

Fixed base (booted once per base version): platform, PCI, disk, net, log,
device state of `os/gpu`, the `ObjectMemory` ledger. Swappable, in growing
order of cost:

1. Table-writing policy objects (today).
2. More decision classes as tables: pacing, then planner step budget.
3. The engine/model/server request path as one position-independent unit.

## Stages

Each stage records its numbers in `results/index.jsonl`; none adds a pass/fail
check (`AGENTS.md:37`).

1. **Install at the next Step boundary** (`feat/policy-attach-at-step-boundary`).
   An object attached while a Step is in flight is kept on the Instance and
   installed by `poll_step` when the in-flight Step retires
   (`os/engine/objects.rs:1631`), before its successor is sealed; `submit_step`
   still installs one left waiting (`:1442`). Merged as #151. The reply gains
   `installed`; the guest logs
   `ROLE_POLICY_INSTALLED instance= step= waited_ns=`. Record: `waited_ns` under
   load, Steps lost to the dropped prepared successor.
2. **Pacing through the placement table.** Let `HOOK_PLACEMENT` return the Step
   time the owner paces by, replacing the `step_baseline` result at
   `os/engine/objects.rs:980` for this Instance; the shared `choose` stays
   compiled. Bumps `abi::VERSION` (20, `os/policy-abi/src/lib.rs:17`); the
   default object reproduces `step_baseline` so behaviour is unchanged until an
   object differs. Record: the five historical pacing variants above as objects,
   each A/B'd in one guest.
3. **Planner step budget** (`useful_tokens` cap in `abi::Batch`, applied after
   `program_facts` at `os/engine/owner/mod.rs:28-29`). Only once a recorded
   decision needs it: `HOOK_PLAN` already orders, truncates and limits rows
   (`os/engine/policy/loaded.rs:324-353`, `os/engine/owner/mod.rs:25`).
4. **Swappable engine unit.** Needs, in order:
   - a crate split: `os/Cargo.toml:1-7` builds one lib, `modelos-core`;
   - a versioned `#[repr(C)]` table of base services, because the loader
     resolves no imports (`loaded.rs:156-161`) and `model::Runtime` is a Rust
     trait (`os/model/runtime.rs:43`) with no stable ABI; a counter, not a
     digest (`AGENTS.md:36`);
   - a residency manifest (weights, KV pool, prefix tiers, Join bank, channels by
     ObjectId and version), because the Instance is built field by field
     (`os/engine/objects.rs:590-630`, `os/engine/owner/registry.rs:152-200`)
     and a new layout would misread it; a commit that changes the manifest takes
     the slow path;
   - a global quiescent point between the server stage and the pass, for the
     cross-Instance schedule, admission and budget;
   - containment: a panicking object loops forever on the owner core
     (`os/policy-default/src/lib.rs:38-42`); at least a Step-count watchdog and
     a revert to the last object that ran.

## Expected value (prior analysis)

- Commits since 11-01 that touch only the would-be swappable unit: 2,126 of
  4,551 (46.7%), 2,612 with `os/image` (57.4%), 37.0% if the 443 that touch
  loaded-model records go the slow path. Policy-only commits: 3.
- GPU time per A/B pair against a cold boot per arm with builds off the GPU
  clock: 1.22-2.67x at a 20 s window, 1.01-1.07x at 600 s.
- Commit-to-verdict over the whole change stream: 24.8-84.4x, of which removing
  the hourly GPU rule (`docs/design.md:331-333`, owner's decision) alone gives
  17-68x.

So stage 1-2 are cheap and make the fast path real for policies; stage 4 is
where the commit coverage is, and it is months of work.

## Prior work to cite

Listed in the prior analysis: Theseus (OSDI'20), Enoki (EuroSys'24), Proteos
(ASPLOS'13) for live replacement of OS components; RSInfer (arXiv 2612.05815,
preprint) for applying serving-engine edits in 1.00-2.22 s. Run-time
replacement itself is therefore not the contribution; which decisions below the
GPU driver can take the fast path is.

## Not proposed

- A detach or rollback route: re-POSTing the incumbent's bytes does the same
  until a watchdog exists to trigger a revert.
- Keeping an object's learned state across install or rebind: the default
  object's state is per mapping (`os/policy-default/src/lib.rs:55-73`).
- Several variants resident at once: they share copy engines, PCIe and VRAM.

Reversal: if `waited_ns` under load is not bounded by a few Steps, or installs
cost more than one Step's preparation, stage 1 is revisited before stage 2.

## Ranking candidates in one guest (paired windows)

A swap that does not need a reboot still needs a measurement that does not
need one. `feat/resident-paired-windows` adds `scene.paired`: one guest, one
frozen corpus, a discarded warm-up window, A/A blocks, then A/B blocks ordered
A B B A and B A A B. Before every window the driver drains the Instance, applies
the arm (an exact policy-object body and/or a named policy), parks and wakes
the Instance, and flushes prefix lookups. `eval/paired.py` reports numbers
only.

Why one guest: in `results/index.jsonl`, the cold-boot alternation of
`fixed450` against `auto` at one commit (820ab0e0) gives -9.65% and -9.42%
TPOT p50; the third pair, at another commit (573d3496), gives +0.16%. Mixing
commits moves the mean from -9.53% to -6.41%. Pairing inside one guest removes
that commit confound by construction.

What it fixes and what it does not:

- **Interference between variants: removed for table-writing candidates.**
  Arms run one after another, never at the same time, so they never share copy
  engines, PCIe or the runlist. Co-tenants are part of the scene and are the
  same for both arms. What is left is carryover between windows; ABBA/BAAB
  cancels drift that is linear in the window index, and the report gives the
  position, drift and A/A numbers instead of claiming the carryover is gone.
- **Wedge risk in ring 0: not removed.** A wedge still needs a host reboot;
  `window-results.json` is saved after every window, so finished windows
  survive. A host preflight that runs each candidate's hooks on recorded inputs
  before it reaches the GPU would catch panics and invalid tables; it needs Rust
  test lines, so it needs approval.
- **Warm state hiding cold bugs: not removed.** L2, clocks, GSP and channel
  state cannot be restored. Warm windows rank; the existing cold suite accepts
  the winner, and periodic cold A/A runs stay.

Recorded park/wake series (`results/bench/20261203T040006Z-735c31710-modelos-g485.json`
and `20261203T050006Z-7e87b877c-modelos-g485.json`, one request per window)
give a warm-up of +31.44% in one guest and an A/A difference of +25.47% from one
outlier in the other: the first device run should be an A/A-only pilot with many
requests per window.

### Placement as a blocking factor (not built)

Restoring one canonical placement in every window would make the whole
comparison hold for one memory layout. STABILIZER (Curtsinger and Berger,
ASPLOS'13) states the problem: "A single binary constitutes just one sample from
the space of program layouts, regardless of the number of runs." ModelOS keeps
every Object's placement in its own ledger, so it can do what a CUDA allocator
under Linux cannot: draw a placement per block from a recorded seed and apply it
to both arms of that block. Pairing removes layout from each within-block
difference, and changing it across blocks averages the mean over layouts. Block
0 can use the placement recorded at cold boot. Steps, in order:

1. Log the placement per tier in `complete_activation` (object count, bytes,
   largest free aligned extent, sorted kind/address/bytes list; no hash), to
   measure how much placement drifts between windows before restoring it.
2. Reset soft state on park: prefix RAM, `tier` and `step_ns` defaults, the
   expert-tier clock.
3. `ObjectMemory::allocate_at` plus per-block placement draws.

Prior work: Mvedsua (ASPLOS'19) and Varan (ASPLOS'15) run versions concurrently
for availability or reliability, which is what the paired windows drop. RMIT
(ICPE'17) randomly interleaves trials; ABBA is a design of that family, so the
ordering itself is methodology. RSInfer (arXiv 2612.05815, preprint) ranks warm
and accepts cold and reports warm state masking defects.

Reversal: if the A/A interval from the pilot is wider than the differences the
candidates are expected to make, the paired windows are not used to rank until
the window length or request count is raised.
