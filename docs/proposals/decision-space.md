# Decision space: cross-model decisions as one loadable object, compared inside one boot

Proposal for the coordinator's review and the owner's decisions. This lane does not edit `docs/design.md` (AGENTS.md:24-32). Repository evidence was read at f13a0818d on 2026-12-17. Every path:line below refers to that commit. Stage 1 exists as pull request #158 (open, branch `feat/decision-space-owner-schedule`); where it differs from the plan, section 6 says so and the design text below follows what #158 built.

## 1. Summary

ModelOS already loads a policy object into a running Instance (`os/engine/policy/loaded.rs:147-181`). That object only sees and writes one Instance's tables (`os/policy-abi/src/lib.rs:32-39`).

The decisions that span Instances are compiled into `os/engine`:
- which Instance's Step posts and which runlist is high (`os/engine/policy/schedule.rs:63-93`);
- the Step time each Instance is paced by (`os/engine/objects.rs:1785-1791`);
- the admission order (`os/engine/policy/admission.rs:81`);
- the VRAM and RAM budget (`os/engine/policy/budget.rs:78-242`).

`docs/design-status.md:36` records that these are "not all replaceable through one loaded table".

This proposal does three things:
1. It moves those decisions into one owner-level object that the running OS loads, checks and replaces between two engine passes, and it deletes the compiled copies.
2. It lets the OS compare two such objects inside one boot: the candidate is measured once, between two measurements of the installed object, and every segment starts with an install at a pass boundary.
3. It makes every benchmark receipt name the decision object it ran with.

What this proposal does not claim:
- It does not claim a faster development loop for ordinary code changes. On the repository's own history, the share of measured performance commits that a decision object can express limits that gain to about 1.1–1.7 times (section 5.1).
- What it claims instead can be measured: cross-model decisions join a running system without a rebuild, as `docs/design.md:113-114` asks; replacing one costs no reboot; comparing two is fair with respect to everything that comes from the boot; and the share of performance work that is a decision is measured on the repository's history and from now on.

## 2. The problem, from this repository

### 2.1 Cross-Instance decisions are compiled into the engine

- The schedule decision at `schedule.rs:63-93` reads every candidate's state, channel, Step time and deadlines, and decides who posts.
- The Step time it uses is computed in `Instance::observe` (`objects.rs:980`) by `step_baseline` (`objects.rs:1785-1791`).
- The admission order is `admission::table` (`admission.rs:81`), called from `os/server/stage.rs:409`.
- The budget functions are `budget.rs:78` (reclaim order), `:97` (value), `:132` (drain), `:147` (displace), `:166` (park order), `:199` (divide) and `:242` (wake order).
- None of them is reachable from a loaded object. The loaded object's hooks are "which of the Instance's tables this round asks the policy to write" (`lib.rs:32-33`).
- An attach is refused while a Step is in flight (`objects.rs:847`).

### 2.2 Decision work takes many trials, and each trial costs a build, a boot and a GPU slot

On 2026-11-27 the cross-model schedule went through three rules in two hours:
- No hold: RQ1 count-6 met 249 SLOs against 1042 for the fixed twin (commit 7d2da608a, message).
- Hold with last-Step pacing (7d2da608a): 431 SLOs, but first tokens at medians of 1.7–2.5 s against 0.15 s in the fixed twin (commit 8c5416d58, message; also the comment at `objects.rs:1781-1783`).
- Short-Step baseline (8c5416d58).

`docs/todo.md:460` then records that "from 10:30 to 19:05 about twelve commits went to count-6's attainment alone", and stops that work as "optimization before all data". Every one of those trials was a commit, a build, a boot and a GPU check. GPU checks run at most once an hour (`docs/design.md:331-333`; `.github/workflows/device-bench.yml:4`).

### 2.3 Two regressions that went unnoticed for days were decision switches

- **27B floor.** At 16 requests, 128/128, the 27B floor went from 3.295 s on 11-22 to 17.59 s (`docs/todo.md:470`). The receipt of 11-25, bench-qwen38-27b-nvfp4-modelos-1795640903692120637, already reads 15.008 s at that shape in `results/index.jsonl`. The cause was a decision: "every 27B round goes through the MTP round since 11-23 (25c30b51a)" (`docs/todo.md:471`).
- **Flash.** Flash went from 25.4 ms a token on 11-22 to 383–388 ms "since 11-25", because the runs moved from the captured producer to the composed one (`docs/todo.md:466`, item 4).

### 2.4 The comparisons the repository asks for cannot be run today

- `docs/design-status.md:30`: the single-client device comparison of the two Flash producers is "queued in `test-requests.md`". No file named `test-requests.md` exists in the repository at this commit.
- `docs/design-status.md:54`: "Host checks do not establish GPU latency or complete A/B coverage".
- `docs/osdi/plan.md:149`: "A setting forces either path for tests and pairs". The guest has no such setting: `os/server/http_tests.rs:151-159` asserts that `/modelos_gpu_path/{auto,captured,native}` route to `Unknown`.
- The one comparison script, `eval/compare.py:68`, emits `regression = delta > 3 and ...`. That is a pass/fail field, which `AGENTS.md:37` rules out.

## 3. Why the existing pieces cannot get there

- **Per-Instance hooks see one Instance.** A schedule, an admission order or a budget split is a choice between Instances. A per-Instance object has no view of the others (`lib.rs:32-39`).
- **The compiled decisions are the only copy.** Changing one is a code change to `os/engine` with a rebuild and a new image (`AGENTS.md:13`).
- **Cargo-feature ablations need a rebuild per arm.** Examples: `no-runlist-priority` and `no-compute-preemption` at `schedule.rs:46-50`.
- **A comparison across two boots changes everything that comes from the boot, not only the decision.** The repository's only comparison tool also writes a pass/fail field (section 2.4).

## 4. Design

### 4.1 Owner decision objects

- The owner keeps one owner-level policy object.
- At boot it is its own mapping of the default object, `os/policy-default` (`loaded.rs:191`). In #158 this is `OwnerPolicy`, which reuses the existing loader.
- Owner-level state, such as each Instance's pacing baseline, is not kept in the object's own memory. Each contender in the view carries two `kept` words: zero the first time the owner sees that contender, and afterwards whatever the object wrote in the previous call. The engine carries them between calls by contender id and drops them for an id that is absent from a call. So the object needs no allocator and no fixed-size table, and a newly installed object starts with nothing kept.
- New hook bits follow `HOOK_PLAN = 32` (`lib.rs:39`): `HOOK_SCHEDULE = 64` (built in #158), then `HOOK_ADMIT = 128` and `HOOK_BUDGET = 256`.
- Each hook has a `#[repr(C)]` view and an output record in `os/policy-abi`. For the schedule, as built in #158:
  - `Contender`, one per Instance: its id, class, readiness, channel, Steps in flight, whether its runlist is a compute runlist, its last measured Step time and number of measured Steps, its earliest and earliest-on-time token deadlines (0 means none), which channels' runlists its own runlist preempts, the two `kept` words, and a `dispatch` field that the object writes;
  - `Schedule`: the contenders, their number, the owner clock, and `high`, the index of the contender whose compute runlist goes high, or -1 for none.
- The rules in `schedule.rs:64-93` and `objects.rs:1785-1791` move into `os/policy-default` (`os/policy-default/src/schedule.rs` in #158) and are deleted from `os/engine`. The engine keeps the code that turns a decision into a runlist plan (`schedule.rs:94-110`), the output checks, and one rule of its own: a contender whose channel is shared with another Step in flight does not post, whatever the object decided. The table's runlist-priority setting still decides whether `high` is applied at all.
- The ABI version (`lib.rs:17`) is bumped, from 20 to 21 in #158, as 20 commits did between 2026-11-22 and 2026-12-05 (`git log -G'pub const VERSION: u32' -- os/policy-abi/src/lib.rs`).

### 4.2 Contracts and refusals

The object's output is data entering the engine from outside. It is checked once, the way the per-Instance object's output already is:
- block targets: `loaded.rs:271-275`;
- "External policy output is checked once at publication": `loaded.rs:313`;
- batch order: `loaded.rs:340`;
- the rule this follows: `docs/design.md:362-363`, "Checks stay only on data that enters from outside".

For the schedule, the check in #158 is: the object returns OK, and `high` is -1 or names a contender on a compute runlist. Because each contender has its own `dispatch` field, there is no out-of-range dispatch bit to check.

If the object refuses or fails the check:
- every contender whose channel is free may post, and no runlist plan is made;
- a refusal counter goes up. In #158 it is a field of `OwnerPolicy`; it reaches `/modelos/control/stats` with the per-hook counters of section 4.5;
- no job fails.

An object that does not serve `HOOK_SCHEDULE` is refused by #158 at load: `OwnerPolicy::new` returns Invalid and the POST answers `accepted:false`. Every refusal of the hook is counted.

This is the same rule the plan hook follows today: `os/engine/policy/loaded_tests.rs:214`, `an_absent_refused_or_empty_plan_has_no_builtin_replacement`.

### 4.3 Installing an object between two passes

- `POST /modelos/control/owner-object` carries an ELF built against `os/policy-abi`, the same way `POST /modelos/control/policy-object/<id>` does today (`os/server/http.rs:214`).
- As built in #158, the handler loads the ELF and puts it in a one-slot mailbox. The owner loop takes it at the start of its next pass and replaces the running object with it. A second POST before that pass replaces the waiting object. The reply is `{"accepted":true,"bytes":N,"version":21,"error":0}`, so it arrives before the object takes effect, by at most one pass. The plan had the handler install the object directly between two passes, the point the existing attach uses (`os/engine/owner/mod.rs:204-205`); the mailbox gives the same pass boundary.
- The path from the POST through the mailbox to the pass has no test in #158 (about 8 lines, listed there as a known limit).
- No Step's Flight holds an owner-level table, and a runlist table update "never relabels or revokes an already bound/accepted channel" (`schedule.rs:3`). So the install needs no refusal while Steps are in flight, and no park or wake of any model.
- For scale: a cold start of the 0.6B is 7.00 s median, QEMU start to first exact token (`docs/numbers.md:78-80`); a park and a wake are 63.1–67.8 ms and 45.5–45.6 ms (`docs/numbers.md:81-83`). The owner-object install needs none of these. Its own time is unmeasured, and stage 1's device check records it.
- The install never needs a new image. That is what makes the comparison of section 4.4 cheap: a segment boundary is one POST and one pass, not a replacement of the guest's image.

### 4.4 Comparing two objects inside one boot

A comparison measures the installed object (the incumbent) and a candidate once each, in one boot, in a chain of segments I0, C1, I1, C2, I2, and so on:
- An I segment is a measurement of the incumbent, half as long as a C segment. A C segment is a measurement of one candidate.
- Candidate Ci is compared with the incumbent's level linearly interpolated to Ci's time between I(i−1) and Ii. This is an incumbent–candidate–incumbent bracket (A-B-A).
- Each I segment serves the decisions on both sides of it, so a decision costs one incumbent segment and one candidate segment. There is no repeated alternation of A and B.

**Each segment, the same for I and C:**
1. **Install.** The harness posts the segment's object (section 4.3). The incumbent is posted again at the start of every I segment, I0 included. So every segment begins the same way: one install at a pass boundary, and no `kept` words from the object before.
2. **Warm-up.** The first part of the segment counts for neither arm. In it the new object rebuilds its `kept` state (for the default object, the pacing baselines), and Steps posted under the previous object drain.
3. **Measurement.** For the rest of the segment the guest records, from its own accounting:
   - tokens emitted and Steps fenced;
   - tokens that arrived within their Request's own token interval;
   - the sums of the per-Step `Observation` fields (`os/engine/policy.rs:49-61`);
   - the object's refusals.
   A Request whose life crosses a segment boundary is counted for neither arm in the client-side outcomes (SLOs met, first-token and TPOT medians).
4. **Rows.** A `GET` returns one row per segment, starting at the pass where the install took effect. The harness writes them to `results/` as numbers.

**Estimates, recorded as numbers only:**
- r_i = Ci / Î(t_Ci) − 1, for each outcome, where Î is the interpolated incumbent level.
- d_i = Ii / I(i−1) − 1, the incumbent measured twice, which every decision gives for free.
- Nothing passes or fails on them (`AGENTS.md:37`).

Outcomes are taken per segment, not per Step. A Step's elapsed time is "the owner's post-to-answer clock" (`objects.rs:1708`), so it includes time spent waiting behind other Steps.

**Why the closing incumbent segment is always run.** Measuring A once and then B once is not enough. The repository has 15 27B receipts with five back-to-back windows per request shape in one guest (for example `results/index.jsonl:4712`; the window order is in `eval/perf_client.py:169-175`). Rearranged as A then B, two windows each, those windows give a 95th-percentile A/A error on client decode time per token of 1.26%, 0.38% and 0.93% at (batch, input, output) = (1,128,128), (1,2048,128) and (16,128,128). Rearranged as incumbent, candidate, incumbent with one, two and one windows, the same windows give 0.68%, 0.37% and 0.47%. The token count is the same in both arrangements. The difference comes from level steps between windows, such as −2.0% between windows 2 and 3 of line 4712. Nothing read before a window predicts such a step.

These numbers come from one model serving alone, with image-level settings unchanged. They show why the bracket is needed; they do not bound the error of an owner-object comparison on a multi-Instance scene such as RQ1 count-6, whose noise per segment is unmeasured. Stage 4 measures it.

**What it removes and what it does not:**
- Removed: differences that come from the boot (device bring-up, IOMMU mappings, where the guest placed its memory, the guest's clock calibration) and from the image. Both arms share one boot and one image, so these are the same for both by construction.
- Cancelled: drift that is linear over the time between I(i−1) and Ii.
- Recorded, not removed: level steps between segments. d_i shows them at every decision.
- Not removed: carryover. An owner-object install drops only the object's own `kept` words. Model residency, KV, the prefix cache, queued Requests and Steps in flight continue across the boundary. The warm-up limits this, and null decisions (the incumbent posted as its own candidate) measure what is left.

### 4.5 Receipts that name the decision

- `eval/perf.py` already posts a named policy per scene and saves the reply (`eval/perf.py:737-742`). It also saves the owner-object name. The name is a Git commit plus a path, never a digest (`AGENTS.md:36`).
- `/modelos/control/stats` gains, for each owner hook, the object's calls, refusals and time spent. #158 counts refusals inside `OwnerPolicy` but does not publish them yet.
- A small Python tool pairs each receipt in `results/index.jsonl` with the previous receipt of the same scene point and records the ratio, both spreads and whether the owner object changed between them.
- A change in time with no change of object is a mechanism change. A change of object names the decision.

### 4.6 How each change is applied

Each owner-table field and each object carries one of four apply classes:
- **value:** applied at the next pass;
- **object:** replaced between two passes, and its learned state starts over, as `loaded.rs:233-235` does for a rebound model; for the owner object in #158, the replacement starts with no `kept` words;
- **binding:** applied at the next binding; for example, runlist priority is used when a channel is bound (`os/engine/image_activation/owner/mod.rs:1004`);
- **boot:** preemption mode, which is "Set before GPU bootstrap" (`schedule.rs:35-36`).

### 4.7 What is deleted

- `schedule.rs:64-93` (deleted in #158).
- `objects.rs:1778-1791` (`step_baseline`, deleted in #158).
- The decision part of `admission.rs:81` onward.
- The decision functions in `budget.rs:78-242`.
- Later, if the owner agrees, the `no-runlist-priority` cargo feature (`schedule.rs:48`).

This follows `docs/design.md:358-360` ("No compatibility layers"; "a change that adds a path switches every caller and deletes the path it replaces in the same change"). The decision code exists once, in the default object.

The ABI records and the loader glue add lines, so stage 1 is not smaller in total. Each later stage moves more code than it adds.

## 5. What this fixes, and what it does not

### 5.1 Reach

**How the population was built.** All 4,246 non-merge commits since 2026-11-14 that change production Rust under `os/` or `models/` were taken (`git log --since=2026-11-14 --no-merges --numstat -- os models`, test files excluded). Of these, 76 record a measured before/after number in their message, and 44 of those 76 change performance. Each was labelled by hand from the subject, the message and the files changed.

**Two counts.** Counting by the labels, 30 of the 44 can be written as decisions or value choices. Reading the diffs of those 30, 12 first had to add inputs or code that no object could supply. For example, 7d2da608a itself added the per-Instance Step time and earliest deadline (`git show --stat 7d2da608a`: `objects.rs` +33, `owner_loop.rs` +47). That leaves 18 of 44.

| What an object can reach | Commits of 44 | Upper bound on speedup, 1/(1-f) |
|---|---|---|
| Hooks that exist today | 4 (9.1%) | 1.10x |
| plus owner schedule, admission, budget and batching, and the draft rule | 15 (34.1%) | 1.52x |
| plus two new value fields | 17 (38.6%) | 1.63x |
| plus one change of an existing wait | 18 (40.9%) | 1.69x |

**What the remaining commits need.** About 26 of the 44 add a capability: several Ops in flight on one channel, KV split across VRAM and RAM, write-combining BAR1 mappings, a tokenizer allocator, and others. They stay on the build-and-boot path. This proposal does not speed them up.

**Why 18 of 44 is an upper estimate.** The views in section 4.1 were designed knowing which inputs those commits needed.

**The forward measure.** From the day stages 1 and 2 land, the share of performance commits that change only `os/policy-default` is recorded each week. Over the whole history it is 2 of the 4,248 non-merge commits that change production Rust under `os/` or `models/` (`git log --no-merges --name-only -- os models`). After stages 1 and 2, every change to the schedule, admission or budget rules is such a commit by construction.

### 5.2 What is new and what is not

**Not new: tuning values.**
- Wayfinder (arXiv 2603.23425; the arXiv page says "Accepted to appear in EuroSys'26") specializes an OS's configuration options with an automated search.
- SCOOT (arXiv 2408.04323; WWW'25 per its arXiv page) tunes inference-engine parameters with Bayesian optimization.
- SLO-Guard (arXiv 2604.17627, a preprint) is a crash-aware tuner of vLLM parameters.

The value fields in this proposal are the same kind of thing and are not claimed.

**Not new: loadable policy programs at fixed decision points, including LLM-generated ones.**
- SchedCP (arXiv 2509.01245) generates `sched_ext` schedulers with LLM agents and checks them with the kernel eBPF verifier, static analysis and a micro-VM.
- gpu_ext (arXiv 2512.12615) loads eBPF policies into the GPU driver "without modifying or restarting applications". `docs/research/related-work.md:21` lists gpu_ext as own prior work.
- Enoki supports "live upgrade of new scheduling policies into the kernel" for schedulers written in Rust.

The owner object follows the same pattern.

**Not new: bracketing a measurement between two reference measurements.** Interpolating a reference measured before and after a candidate, to cancel linear drift, is a standard measurement practice. No statistical novelty is claimed for it.

**What this proposal adds, to be confirmed by a search not yet run:**
1. The decisions that span co-resident LLM Instances (schedule, admission, budget) are held together in one object, replaced at the owner's quiescent point, with the compiled copies deleted.
2. Two such objects are compared inside one boot by the bracket of section 4.4, with segment boundaries at owner passes and outcomes from the guest's own accounting. That comparison is checked against historical receipts taken after fresh boots and against null decisions.
3. The share of performance work that is a decision is measured on this repository's history, backward and forward.

**Weaker than eBPF.** Owner objects are native code in ring 0. The contract checks the output, not safety or termination. The default object's panic handler is `loop {}` (`os/policy-default/src/lib.rs:40-41`), and one owner core serves every Instance (`os/engine/owner_loop.rs:141`).

**Two preprints, flagged.** They do not remove the contribution:
- RSInfer (arXiv 2612.05815) verifies candidates on a cold engine "only on milestone candidates".
- FleetRSI (arXiv 2612.16214) switches the same GPU group back to the previous version "in place for paired verification". It works at the level of user-space engines, not decision objects inside an OS. Its switch back is the same shape as the closing incumbent segment of section 4.4, so item 2 above rests on what is swapped and where (a cross-Instance decision object, at an OS pass boundary, with no image change), not on the bracket itself.

### 5.3 Repository rules

- **`AGENTS.md:37`, no unnecessary gate.** Contract checks apply to external data and fall back without failing any job. The comparison writes numbers only.
- **`docs/design.md:358-360`, one execution path.** Each stage deletes the compiled code it replaces. The comparison of section 4.4 runs one object at a time: segments are successive installs, and the mailbox holds at most one loaded object until the next pass. So it adds no second execution path.
- **`docs/osdi/plan.md:147`, no broad sweeps.** Stages 1 to 4 compare two objects at a time and sweep nothing. Stage 5 is a search and needs the owner's words.
- **`docs/design.md:19-21` and `docs/algorithms.md:5`, no tuning before the algorithms match.** Stages 1 to 4 move existing rules and check them against old receipts; that is fidelity work, not tuning. Stage 5 is tuning. As written the gate is global, and rows F3, F7, F8 and F9 read **different** (`docs/algorithms.md:19`, `:23-25`).
- **`docs/design.md:331-333`, GPU checks at most hourly, 30 minutes each.** Each device check below fits in one existing slot.
- **`AGENTS.md:8` and `:13`, one build directory and one image.** Objects are built by the policy build (`os/build.rs:44-62`) in its own target directory. The image is unchanged.
- **Pull request template, `:11` and `:48`.** Stage 1 moves existing code behind a hook whose production caller is the default object, so it adds no unused knob. At its current head #158 lowers net Rust test lines (-17, section 6), so it needs no approval under `:11`.

## 6. Staged plan

**Stage 1. Owner schedule object: #158 (open, host-tested).**
- Content: `HOOK_SCHEDULE`; the decision and the pacing baseline move into `os/policy-default/src/schedule.rs`; `OwnerPolicy`; `POST /modelos/control/owner-object`; the contract and refusal counter; ABI version 21. `docs/design-status.md` row 36 and `os/engine/README.md` are updated.
- Size at the current head `fa41be901`: production Rust +289/-75, which includes the pacing-baseline test moved into `os/policy-default/src/schedule.rs`; test Rust +19/-36, net -17; the `os/policy-sample` fixture +1/-1; docs +4/-1. As first submitted: production +246/-59, test +74/-54, net +20, or +27 with the fixture (+10/-3). The plan estimated about +215/-50 and a net of about +25.
- Where #158 differs from the plan:
  - **Dispatch.** Each contender has its own `dispatch` field instead of one bit in a 64-bit mask, so the contract has no out-of-range bit to check.
  - **State.** The pacing baseline lives in each contender's `kept` words, carried by the engine, instead of a table in the object's static memory. The object needs no allocator and no fixed quota.
  - **Install.** The POST loads the object into a one-slot mailbox, and the next pass installs it, instead of the handler installing it directly between passes.
  - **Refusal.** The engine keeps the rule that a shared channel with a Step in flight holds a contender back. On a refusal every contender whose channel is free may post, rather than every contender. `OwnerPolicy::new` refuses an object that does not serve the hook (the POST answers `accepted:false`). A deadline of exactly 0 now means none. The refusal counter is not yet in `/modelos/control/stats`.
- Tests, as #158 first reported them:
  - RED on main: the route check fails with "owner-object answered Unknown"; the new test does not compile, because `OwnerPolicy` and `Contender` do not exist.
  - GREEN: `an_owner_object_decides_the_cross_instance_schedule_and_swaps_without_a_rebuild`, the 4 schedule tests, the 14 `owner_loop` tests and the route test. The new test installs the default object (a 30 ms prefill Step is held behind a 5 ms decode deadline), installs the sample object (not held), installs the default again (held again), checks that the pacing baseline follows a short-Step observation, and checks that a stub writing an invalid `high` is refused and counted. The pacing-baseline test in `os/engine/objects_tests/tests.rs` is folded into it.
  - A mutation of the baseline step makes the new test fail.
  - An equivalence check, not committed: 13,996 random calls gave identical dispatch vectors and runlist plans for the deleted code and the new object.
  - The test suites have the same pass and fail counts on main and on #158; the failures are the same tests (missing retained assets). Not run: the kernel target build and `./modelos test unit`.
- Tests at the current head `fa41be901`: the tests #158 added are removed, to be written test-first by the maintainers (the owner-object schedule and swap test, the owner-object route assertion, and the `os/policy-sample` fixture they used). The pacing-baseline test moves unchanged from `os/engine/objects_tests/tests.rs` to `os/policy-default/src/schedule.rs` (`step_baseline_follows_short_steps_and_damps_long_ones`). The refusal of an object without `HOOK_SCHEDULE` has no test.
- Proves on the host: the cross-Instance schedule is a loaded object's decision, and a swap needs no rebuild.

**Stage 1 device check (one 30-minute slot, one boot, RQ1 count-6 scene).**
- Five segments in the order of section 4.4: I0 the default object; C1 the default with the last Step as its baseline; I1 the default; C2 the no-hold rule; I2 the default. Every segment, I0 included, starts with a POST of its object. C segments are twice as long as I segments, so the slot minus setup is divided into seven I-lengths.
- C1 and C2 are built from a branch with the policy build flags and are not merged.
- Recorded per segment: SLOs met, first-token and TPOT medians per Instance, the owner's time per pass (`eval/counters.py:78`, `:113`), and the POST's round-trip time. Stage 1 does not record which pass took the object; stage 4 adds that.
- Estimates: r_1 and r_2 against the interpolated default, and d_1 and d_2, the default against itself.
- Proves: whether a swap in a running guest reproduces the direction of the historical receipts (249 against 431 SLOs between the no-hold rule and last-Step pacing; first tokens of 1.7–2.5 s under last-Step pacing), and how far the default object moves against itself across a candidate segment.

**Stage 2. Admission and budget objects (two PRs).**
- Content: the same pattern for `admission.rs:81` and `budget.rs:78-242`.
- Proves: every item in `docs/design-status.md:36` is replaceable through one loaded object.

**Stage 3. Receipt ledger (one PR, Python only, can land at any time).**
- Content: pairs each receipt with the previous one of its scene point, numbers only.
- Test: the 27B floor pair at 16 requests, 128/128: 3.295 s and 15.008 s, ratio 4.555.
- Once stage 1 is in, the ledger also shows whether the owner object changed between the two receipts.

**Stage 4. Comparison inside one boot (one PR, then one 30-minute slot).**
- Content: section 4.4. The guest records the pass at which each install took effect and the accounting totals at that pass, and a `GET` returns the per-segment rows; the harness posts the objects, computes r_i and d_i, and writes numbers only.
- Device check: a chain I0 C1 I1 C2 I2 C3 I3 in which every candidate is the default object itself, giving null decisions and d values, followed by default against the last-Step variant. The spread of the null decisions is compared with the spread between boots of the count-6 receipts already in `results/index.jsonl`.
- Proves: whether decision comparisons can run without a reboot and still be fair, and how long a warm-up the count-6 scene needs.

**Stage 5. Search over owner objects (only after the owner's decisions in section 7).**
- Content: a host program writes candidate objects, runs each against recorded views on the host first (the same object bytes run on the host, `os/build.rs:53`), then compares it with the default inside one boot. Candidates queued for one session share incumbent segments, as in section 4.4.
- A candidate that does better is proposed as an ordinary pull request that replaces the default and deletes the old code.

**Deferred.**
- Rewriting a Step's own operation list.
- A Flash producer choice applied at binding. The producer is an Image header field today (`os/image/graphs.rs:177`), and the channel is fixed per Instance (`os/engine/owner/mod.rs:43-46`).

## 7. Decisions for the owner

1. No test-line approval is needed for stage 1: #158's current head lowers net Rust test lines by 17 (template `:11`). It no longer carries the refusal test, so the contract path stays untested until that test is written.
2. Allocate one 30-minute device slot for stage 1 and one for stage 4.
3. For stage 5:
   - whether the tuning gate in `docs/algorithms.md:5` may be read per decision area;
   - whether a search lane may run under `docs/osdi/plan.md:147`, and only on scenes whose breadth runs are done (`docs/todo.md:460`);
   - how much GPU time it gets beside `run20.sh`.
4. Whether the RQ3 runlist-priority ablation may be produced by an object value at binding instead of a rebuild (`AGENTS.md:19` reserves benchmark settings).

## 8. Risks

- **Headroom.** The large decision gains in the history came partly from wrong defaults that are now fixed: MTP on every round, pacing by the last Step. A search over the same decisions may find nothing beyond the spread of the null decisions. Stages 1 to 4 keep their value as infrastructure if this happens; stage 5's research claim does not.
- **Liveness.** A candidate that does not return stops every model until the guest is rebooted. The host run against recorded views is the only defence.
- **Carryover and level steps.** An install leaves KV, the prefix cache, queued Requests and Steps in flight in place, and the bracket cancels only linear drift. If the null decisions inside one boot spread no less than receipts between boots, the comparison inside one boot saves no repeats. Each comparison then costs about the same GPU time as two fresh boots, and only the boot and teardown are saved.
- **Install path untested.** The POST-to-mailbox-to-pass path of #158 has no test; the stage 1 device check is its first exercise.
- **View changes.** Every new input to an owner view is an ABI change, a rebuild and a new image, as with the 20 version changes recorded above.
- **Reach.** The backward count of 18 of 44 used views designed with hindsight. The forward count after stage 2 is the number that matters.
