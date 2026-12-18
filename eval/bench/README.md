# bench

## What it is

Scenes, the runner that executes them, and the tables they produce. One
experiment is a scene; the manifest names the data it loads; a run writes a job
directory whose rows the tables read back.

## Public interface

```sh
./modelos bench list                    # the manifest
./modelos bench run <scene>             # dry-run first with --dry
./modelos bench index                   # add finished jobs to results/index.jsonl
./modelos bench report <table>          # render a table from the rows
python3 eval/bench/paper_summary.py      # committed paper receipts and coverage
```

`paper_summary.py` reads `results/bench/*.json` (including the baseline campaign),
the M1–M3 evidence, the committed M4 host-readiness receipt, and original
`results/index.jsonl` session-job and concurrency observations. It writes
`results/paper-summary-20261204.md` with each frozen figure coordinate's latest
and best recorded values, matching strongest baseline, original commit, sample
count and missing fields. It never runs a benchmark. Receipt inventory and
baseline scene coverage keep unmatched observations visible. Coverage counts
available coordinate/metric pairs; unknown values, commits and sample counts
stay missing. Run its selection tests with
`python3 -m unittest eval.bench.test_paper_summary`.

For derived paper data and the RQ1 control figure, use an output directory outside
the frozen paper sources:

```sh
python3 eval/bench/paper_summary.py --export-dir /path/to/derived-figures
python3 -m eval.bench.rq1_plot --output /path/to/derived-figures
```

The plot requires Matplotlib and reads the same committed receipts as the summary,
ordered by original job time. `--root` selects a receipt tree for either command.
The Markdown summary is refreshed from receipts; it is not parsed back as data.
`paper-data.json` includes every required figure coordinate, its latest/best/matched
baseline selections and all extracted receipts, including W2 baseline windows.
Each receipt keeps its original commit, job, source, conditions and all referring
reports. Missing selections are JSON `null`; recorded zeroes remain numeric zeroes.
`paper-data.tex` defines scalar macros read as
`\csname paper/RQ1 count/rq1-count-2-modelos/slo_attainment/value/latest\endcsname`.
The final component is `latest`, `best`, `strongest_baseline` or `baseline/<scene>`.
The last exports an available baseline even when the ModelOS point is missing;
it does not assert matching cohorts. Missing scalars expand to an empty string;
component lists remain in JSON. Values keep their
recorded precision. `rq1-budget.json` carries the plot's selected observations and
receipt history beside its SVG, PDF and PNG. These commands do not edit the paper
or launch experiments.

| Path | What it holds |
|---|---|
| `bench.py` | The runner and the manifest reader |
| `manifest.toml`, `data.toml` | The scenes and the data each loads |
| `scenes/` | One scene per experiment |
| `corpora/` | The prompts a scene replays |
| `tables/` | Rendered tables |
| `agreement.py` | Checks that two runs agree before a number is published |

## Depends on

`eval/` for the guest and the job, `tools/paths.py` for host roots, and the one
GPU lock. The benchmark settings themselves are the operator's; a lane does
not change them.

## Test

Dry-run any scene before submitting it (`./modelos bench run <scene> --dry`);
the harness tests are in `tests/test_bench*.py`.

## Hourly device batches

`device-bench.yml` keeps the existing g485 :00 / lab :30 slots, at most one
run per card per hour. Automatic dispatch rotates through `RQ4`, `RQ5-M1`,
`RQ2`, `RQ1-small`, `RQ1-large`; lab is offset by two positions and maps
`RQ1-large` to `RQ1-small` because Flash disks stay on g485. RQ3 remains an
explicit dispatch option, outside the automatic missing-number rotation.
No additional device run is dispatched for this change.

Each hourly job retains the 30-minute ceiling, with 1740 seconds of complete
job caps and the existing cleanup margin. `suite.py` orders missing points
before completed receipts, core figure points before secondary variants, then
older attempts before newer ones. RQ1 count-2/count-8 and large-model retests
also require a successful receipt containing the latest `os`/`models`/`kernel`
source change; earlier observations retain their original numbers and commits.
The least recently attempted count can therefore precede a repeatedly failing
rate point. Fixed-share peers remain separate candidates. The four existing count-8
kvcached, sleep1/2 and native sLLM controls join count-2 in the same RQ1 queue.
RQ1-large gives one
large-model count the complete 1740-second cap. Small-model windows retain the
7.6-second arrival prefix (scaled by 0.5/rate), original lengths, SLOs and model
bindings. `rotating_points` records every original candidate.

Hourly RQ4 runs each native W2 coordinate independently of the long W1 sample:
300 seconds per 27B point and 420 per Flash point, inside the same slot. The
five original W1 requests keep a separate 1740-second candidate.
The full sessions20 replay and each original concurrency shape are independent
candidates too. Pending W2 controls precede W1 controls and repeated native points.
The three 27B MTP controls run on lab without unused Flash disk dependencies,
keeping all 18 labelled windows. W2 vLLM uses the original 8192-token MTP
launcher rather than the 262144-token W1 wrapper; the largest offered W2
input plus output is 550 tokens. MTP, precision, requests and SLOs are retained.
The vLLM launcher uses CUDA 13 from its declared environment, including NVCC,
rather than an undeclared `/workspaces/build/perf/cuda` installation.
RQ2 selects Flash sessions 1/2/4 independently, preserving the same source turns,
tool gaps and observation windows. Closed batches report batch TTFT and
first-to-final token time with their own boundaries; they do not report full
session jobs/hour. Independent sample20 requests also cannot fill full-session
job throughput. Original sessions20 jobs, including recorded zero throughput,
retain every planned session in the denominator.
The non-MTP
vLLM/SGLang controls also keep W1 and every W2 window as
separate candidates, with one launch marker per selected coordinate and the
original whole-run cap and engine arguments. The `selection` field preserves
the chosen window across reports; a W2 baseline receipt never
completes its native peer. RQ4 and RQ5 native 27B work runs on lab, Flash on g485.
RQ5 native and same-Image Linux candidates each reserve 1740 seconds and rotate
by missing data and last attempt, so a failed native attempt cannot permanently
precede Linux. Both keep their original complete request corpus. The Linux worker has no
separate 600-second guest cutoff; the suite owns the complete job deadline,
including compilation and boot. Its original per-request CPU cycle, thread
and interrupt callbacks and kernel-text fields flow into the figure export.

Pending controls retain their whole-run caps and can precede repeated native
attempts. Candidates that do not fit remain in `deferred_jobs`, without consuming
launch markers. Successful baseline receipts remain reused across runners.
After a scene or suite repair, a failed control gets one marker named for that
repair commit; the previous marker and raw attempt remain. No extra device slot
is dispatched. Frozen paper files and request settings remain unchanged.

Each `figure_numbers` row also carries `previous`: the latest earlier row of
the same point, scene, corpus basename and offered request count on the same
runner, read from `results/bench/`. Per metric it records the previous and
current statistic (`value`, else `p50`; RQ3 TTFT uses `p99` as in baseline
selection) and their ratio, plus the earlier commit, job, exit code, request
counts and `source_changed` (`git diff --quiet` over `os`, `models`,
`kernel`, `kernels`; null when that commit is unknown). The suite log prints
one line per compared metric. It is a number beside the measurement, not a
verdict: it changes no exit code, `batch_complete`, job selection or
`metrics`, and figure selection does not read it.

`rq1-count-2-aegaeon` runs "Aegaeon's policy, reimplemented" on the existing
vLLM 0.30/kvcached stack, with serial logical prefill/decode phases on one GPU.
The original count-2 requests, model IDs and SLO are shared with ModelOS. Before
replay, parked workers generate four native output tokens per model, crossing KV-only
and weights park/restore. The job keeps `lifecycle/model-0/costs.jsonl` with raw
RPC timings/outputs and `costs.json` with the resulting estimates. Decode and
switch costs use singleton observations; prefill scales from one observed
prompt, without batch/context fitting. These are preparation/function inputs,
separate from replay/SLO measurements. The native full-suite large-model cap remains 660 seconds. Complete successful
baseline receipts are reused. Failed attempts, censoring and missing fields do
not suppress the quote 667 supplemental queue; raw attempts stay recorded.

Lab filters Flash and Strata-pack scenes before provisioning; g485 retains
those scenes. Small-model controls keep their original labels and do not supply
a large-model comparison. RQ1 capacity still requires every intended model
represented with at least 90% per-model attainment in a complete window.

Hourly batches keep every figure point and original request length. They shorten
arrival windows and use one repeat. Hourly admission retains complete job caps;
the full suite retains its existing proportional scaling.
RQ4 replays AgentX and the W2 Poisson rates directly, without fixed-shape
closed loops or Flash functional prompts in hourly jobs. Its hourly W2 windows use the original
two-second source-arrival prefix at every rate; the full suite keeps ten seconds.
Both five-request AgentX samples and all labelled W2 points remain as independent
hourly candidates; the full suite retains its consecutive windows. Complete successful baseline receipts are cited;
prior hourly summaries also supply baseline references and RQ1/RQ4 source jobs.
Each job is dry-run before submission. Budget termination is recorded separately
from completion. `results/bench/` summaries name the RQ portion, source commit,
runner, job paths and reused receipts; the original jobs and logs stay on disk.
The hourly RQ4 native Flash/27B jobs select the existing `--trace` builder option.
Each suite job copies actual `cargo_features` from its frozen `inputs.json`
build/runtime and retains requested `build_options` beside the raw job directory.
Missing inputs remain null; trace does not alter request lengths. A native RQ5
receipt missing CPU cycles, threads or interrupts remains incomplete.
Use the next scheduled hour to verify a change; do not dispatch another device run.

The explicit RQ3 dispatch retains its original scene definitions and point caps;
it no longer takes an automatic main-figure window. Its existing Copy, Pages,
Faults and Counters receipts remain available to figure export.

RQ4's frozen AgentX sample20 corpora and sample manifests are regular files in
Git, so both runners read the same original bytes without external corpus
symlinks. Lab suite jobs use CPUs 0–23: Flash's unchanged offload profile needs
20 guest vCPUs, alongside host I/O CPUs 20–23. The lab device lock still
serializes suite execution.

Before the batch timer starts, `device-bench.sh` provisions every selected
scene's declared inputs, including suite-added W2 corpora and boot input trees.
Missing symlink targets are downloaded to their canonical paths from the
read-only `http://10.42.10.49:18485/` transfer (`MODELOS_INPUT_XFER` overrides it).
Existing files remain in place. `suite/inputs.json` records the per-scene input
list and all missing paths; preparation and all job dry-runs finish before the
first job starts. Missing inputs stop the batch before GPU work.

Every attempted CI batch uploads `device-bench-<runner>-<run>-<attempt>` even
when the suite fails. Download it with `gh run download <run> --name <name>`
and extract `device-bench.tar.gz`. It includes suite/submission logs, guest
logs, stderr, job JSON/JSONL receipts and existing files named by
`missing_outputs`. `manifest.json` maps archive members to original paths,
including absent paths. Copies are capped at 256 MiB total and 8 MiB per file;
larger files carry original head/tail byte ranges, with omissions recorded.
Runner originals remain untouched. Artifacts are retained for 30 days.

RQ2 uses one fresh guest per cold-start point in the hourly subset. The 27B
cold start and activation jobs get 210 and 300 seconds; Flash gets 180 and 300
seconds, with a 210-second Flash session candidate. Selection follows missing
figure priority within the existing window.
Native caps total 1200 seconds on g485 (510 on lab). Hourly RQ2 prioritizes
missing 27B lifecycle/cold-start and activation points, including controls, before
completed native observations. The two 27B long-context vLLM sleep controls run
on lab without requiring the Flash disk; mixed-model activation stays on g485. Every candidate keeps its cap; deferred jobs consume no
launch marker. The activation jobs
use one sample of their existing original wake corpus and retain the park/wake
submit, copy, map, fence and ready counters in `activation-cost.json`.
`perf-done.json` also retains lifecycle samples and joins each replay row's
explicit request ID to guest receive, first submit and first/last output times.
Queueing excludes overlapping activation of that same Instance; prefill spans
first submit to first output, and decode spans first to last output. These are
owner-clock wall intervals, separate from client TTFT/TPOT. Missing observations
remain null. Each window's stage distribution uses only its own request file;
initial activations stay tagged in the samples and are excluded from load-time distributions.
Missing filenames and historical failures remain in the report; incomplete
baseline scenes are eligible for the quote 667 supplement. Lifecycle baselines are read from
`lifecycle/activation.json` and `lifecycle/idle-cost.json`. New park observations
also retain each target park/stop call in `lifecycle/idle-cost.jsonl`; its
`park_target_ns` exports as `deactivate_to_inactive_s`, excluding resource
sampling and active-model startup. Old resource-only rows have no inferred
park duration. Legacy scenes wrapped in a lone `lifecycle` block provision
the same stock init/root/kernel as direct engine scenes. Submission logs mark
the build/submission lease wait and the builder invocation before guest submission.

RQ2 also schedules `activation-27b-sglang` on lab: the existing lifecycle
backend stops and restarts SGLang for the native 448/16 AgentX wake request.
Its boundary includes process restart, queue and HTTP/SSE; it does not claim
in-process memory-release timing. It reserves the existing 1740-second slot
and keeps the native 180-second request deadline.
RQ2 also schedules the existing 27B sleep1/2 long-context scenes and Flash
Strata sessions20 once in the supplemental campaign when they have no complete
successful receipt. Strata serializes the same
76 turns at N=1; native Flash keeps N=1/2/4 windows. Original lengths, tool
gaps and session dependencies remain. Full-suite cold starts use three fresh
guests; hourly batches use one. The full suite retains its existing cap scaling;
hourly batches reserve complete caps within the same 30-minute bound. The
itemized coverage and remaining
baseline/measurement gaps are in `results/suite-coverage-20261203.json`.
Recorded LithOS-related function failures and KTransformers source support
limits remain references; their absent performance scenes stay unavailable.

The original Flash sessions20 corpus and manifest are stored in Git, preserving
all 76 turns, lengths, dependency edges and tool gaps across both runners. Each
N=1/2/4 window observes 15 seconds in the hourly batch (30 in the full
suite), keeps interrupted request/session snapshots and drains disconnected requests before the next N. Every original turn remains
in the job denominator. Partial windows remain incomplete and fail the original
full-output checks; their first-response observations and session misses survive
instead of preventing later N windows from running.

RQ5 source controls retain their capability-only configuration: suite repeat and
window fields belong to serving replays. This keeps Linux/CUDA Image inference
independent of a ModelOS runtime build. Flash attaches the original parts Image
and its original source pack read-only and reads its tokenizer from the Image.
Both controls record per-request token timing, owner-thread hardware cycles,
observed process threads and guest interrupt deltas; missing measurements remain
missing in the per-model RQ5 report. Baseline reuse reads both runners' reports,
retaining original commits, outcomes, censoring and missing files.

M1 reuses each measured stage, including the original loader components and
recorded AgentX first-request TTFT. Loader components stay separate: their sum is
not substituted for a wall interval. `evidence/m1-*-stages-sample20.json` records
these values and their original files, lines and commits. `baseline_stages` in
the suite report links every selected field to its receipt; original incomplete
attempts and their outcomes remain alongside it.
Measured stages from failed historical jobs remain available to later reports.
Each M1 scene declares both observers, so direct submission and suite submission
capture the same fields; their dry-runs require both published libraries.

The missing stage attempt runs once per baseline in the `remaining-20261204`
supplemental campaign. Each stage capture keeps its original whole-run allowance
(normally 1200 seconds), plus 60 seconds suite margin. Failed or incomplete
historical stage captures do not suppress it. The next scheduled batch advances
after the supplemental launch, retaining its actual outcome. Engine argv,
readiness/request timeouts and request lengths stay frozen.

The supplementary runtime observer in `observer/` is loaded beside the existing
CUPTI observer. It forwards original initialization, host allocation/registration,
stream capture and graph-instantiation calls. Memory queries run outside capture
and CUPTI callbacks. Per-graph records retain both free-memory samples; aggregate
memory uses the first/last samples rather than summing overlapping deltas. This
observes capture-time reservation including shared pools and driver storage,
not graph metadata alone. Strata retains its logged pinned-cache complement phase; other pinned staging
observations measure allocation/registration API wall time, excluding CPU memcpy. CUPTI's graph inventory keeps any unobserved
entry points explicit. `stages.py` publishes fields into `perf-done.json` and the
suite summary, including after interruption; unobserved fields remain missing.

Build the supplementary observer with `cargo build --release --manifest-path
eval/bench/observer/Cargo.toml` and publish its cdylib as `stages.so` beside the
selected `capture.so`. The input provisioner transfers this sole published
observer directory through the read-only `modelos-assets/timeline-observer/` xfer entry.
M3 reuses its CPU trace-analysis receipt in `evidence/`. Each batch runs the
CPU-only W3 audit for M2, rather than substituting the older Functions receipt.
`M2` in the committed suite receipt retains replay corpus/model/request-index
links and `lifecycle/resident-resources.json` from ready baseline processes.
NVML bytes retain their checkpoint, process scope and original commit; original
W3 idle fractions remain missing where the source has no completion times.
The existing M4 UVM receipt stays reused; `python3 eval/m4_guest.py --run
/absolute/new-job --dry-run` prints its unchanged command without building or
booting a guest.

Hourly exit status describes the selected executions and CPU jobs. Missing
figure fields and recorded external capability limits remain in the report;
they do not turn successful selected executions into a failed batch. Point
errors, missing point outputs and timeouts still return failure. The full-suite
`complete` verdict still requires all figures and availability.

At batch completion, `figure_numbers` in `suite.json` (and the copied
`results/bench/*.json`) records one row per measured point/window: RQ, model,
commit, job, corpus, timing boundary and metric sources. Raw stage samples use
seconds and nearest-rank P50/P99 with an arithmetic median and sample count.
Replay TTFT/TPOT retain the receipt's milliseconds and offered denominator;
medians are calculated only when all request observations exist. Scalar SLO,
capacity, jobs/hour and counter values have null distribution fields. Capacity
requires every intended model at 90% attainment; partial windows retain their
original receipts. Each metric cites the strongest existing matching baseline
and selection statistic (P99 for RQ3 TTFT, P50 for other latencies, the scalar
value otherwise). Model, point family, corpus basename and SLO scale match;
original boundaries and commits remain attached. A complete successful baseline is not rerun, and an absent measured match
stays empty. Incomplete historical observations remain distinct from the
quote 667 supplemental attempt.

The quote 667 coverage and component inventory is in
`analysis/baselines-once-20261204.md` and
`results/bench/baselines-once-20261204.json`. The manifest's `baseline_part` field
is the only baseline queue. Campaign launch markers are separate from successful
measurement receipts; legacy markers do not suppress a supplement. RQ2 repairs use
the manifest's `baseline_campaign` subdirectory. Complete successful receipts
always take precedence, including the existing 27B llama.cpp cold result.
`baseline_runner` assigns 27B SGLang cold exclusively to lab; other supplemental
scenes default to g485, except the non-MTP 27B vLLM/SGLang W1 controls and
the original 0.6B+27B MPS/time-slicing controls, which run on lab. Hourly batches
admit a pending control only when its whole-run cap fits the actual remaining
time; a missing control can precede native points. Deferred controls retain
their once-only attempt marker for a later batch; they do not consume one on a shortened startup.

W2 baseline scenes run all 18 original rate/length windows in one guest per
engine, using the same recorded-arrival client and exact two-second source
prefix as native hourly W2. `window-N-config.json`, `window-N.json`, raw
observations and `window-results.json` retain each window separately. Figure
export matches the rate as well as model, corpus, SLO and timing boundary.
Native model scenes and their caps are unchanged. Shared chat cold-start requests
now forward the original auth headers and raw text, observe actual usage counts,
and issue their untimed reference only after the first cold response.

The dedicated W2 baseline configurations have a 1740-second whole-run ceiling in
an 1800-second hourly slot. Their 1020-second readiness allowance, eighteen
30-second request deadlines and 87.914 seconds of summed planned arrivals no
longer compete for the former 1200-second ceiling. This is an execution budget,
not a completion prediction; setup or serving that exceeds it remains recorded.
Hourly non-MTP vLLM/SGLang and Strata instead append those exact W2 windows
to W1 in the same boot, inside W1's existing 1200-second cap. Each window
forwards its own open/closed-client pacing and reports partial output separately.
Strata's separate W2 configuration stays available for direct submission.
The native 540/900-second caps, frozen full-suite part budgets, corpora, lengths,
SLOs and engine settings stay as specified. `deferred_jobs` names the rest of
the once-only queue. Historical successful Strata floor receipts are recognized
in their original `values.strata_baseline` block and are not launched again.
Both native and baseline window receipts retain each labelled point in the
index and figure export. Server-reported prefix hits appear as
`cached_input_tokens`; an absent server counter stays absent.

RQ2 figure controls match the model and decision family, retaining each original
corpus, timing boundary and `same_corpus` flag. The 128/1 lifecycle control and
448/16 AgentX activation are visibly different workloads. Flash fresh-Strata
receipts use their target's model identity. The Strata sessions control uses the
same N=1 session ordering as native; it is not selected for N=2/4. Long vLLM sleep
replays retain the first wake observation when later offered contexts fail, with
request due-to-token and activation-call durations reported separately.

XSched, LithOS and KTransformers source/function limitations are retained in
`baseline_status` with the original evidence path and its recording commit;
they are not performance measurements at the submitting commit. The paper
summary lists these statuses and matches the model-specific MPS/time-slicing
controls to the corresponding RQ3 chat family, preserving every other cohort
condition. No unchanged failed external configuration is resubmitted.

The remaining M2 and baseline input gaps are recorded in
`evidence/empty-main-coordinates-20261204.json`. W3 source arrivals have no
service durations; replay-clock intervals do not fill original-source idle
fractions. The installed KTransformers distribution lacks the frozen Flash
architecture. Existing sLLM/CRIU activation scenes target 0.6B, and Strata targets
Flash; none supplies a missing 27B observation. These gaps remain explicit,
without substituting another model, changing engine flags or changing the paper.
