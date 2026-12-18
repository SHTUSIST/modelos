# eval

## What it is

The evaluation harness: one controller for a VM run, the guest launcher, the
baselines and counters, and the Step replay that prices a recorded job without a
device. It is the layer under `./modelos bench`, `./modelos perf` and
`./modelos replay`.

## Public interface

| Module | What it does |
|---|---|
| `job.py` | The VM-suite controller: submission, queue, GPU leases, worker results and cold-sample scheduling |
| `bench/bench.py` | Resolve registered scenes, submit through `modelos test`, and index/report job receipts |
| `perf.py` | The performance guest worker: boot a prepared server guest and drive its configured traffic |
| `cold.py` | File-page residency, eviction and the first-request measurement inside a cold sample |
| `lifecycle.py` | Baseline server processes and their sleep, restore and coexistence measurements, called by the performance adapter/client |
| `native.py` | Native-kernel fixtures, reference execution and comparison for the job controller's GPU suite |
| `perf_client.py` | The isolated upstream batch client, including replay, lifecycle and cold-start modes |
| `loadgen/client.py` | The HTTP/SSE arrival generator used by performance scenes and upstream client modes |
| `boot.py` | The boot suites' modes: what a boot waits for, what it then claims, and `run(job, config, result, vm)` — the boot wait over a launched guest |
| `native_request.py` | One selected original reference case through the boot guest; included in the frozen worker dependencies |
| `guest.py` | Launch a guest (kernel, Image, disk), and stop it |
| `baselines.py`, `compare.py` | The pinned comparator and the paired comparison |
| `counters.py`, `health.py`, `boundary.py` | Profile counters, health, and the boundary a number was measured at |
| `build.py` | Build the artifacts a job needs |
| `replay/` | Step replay: price a recorded job with no device |
| `device_counts.py` | Count one Linux-path Image run's device work (kernel launches by shape, COPY bytes, flags, Moves) on a null device, and print the rows two runs differ in; counts only, never time |

A job writes its inputs, its source revision, its raw output and a `done.json`.
Request phase timing joins the logged final output sequence with the client's
completed output count. Decode time remains null when that final timestamp is
absent; a complete single-token output can report zero.
The first Request submit also records the committed prefix token count. It is
joined to client observations by trace ID; missing historical counts stay null.
Submission reads the linked kernel ELF `.text` under the existing build lock
and carries its byte count and source into `perf-done.json`. Owner cycles use
the guest architectural counter when available, otherwise a pinned hardware
counter on vCPU 0 with host execution excluded. Hybrid CPUs select that core's
PMU. Raw cycles, enabled/running times and errors are retained; there is no
time-to-cycle conversion or multiplex scaling.
Every guest suite goes through `job.py`, `./modelos test boot` included: a boot
is a suite, and `boot.py` supplies its modes rather than a second controller.
The device-check and CI path is `modelos bench run` → `modelos test perf` →
`job.py supervise/prepare/run` → `perf.py`. The controller prepares baseline
payloads, schedules fresh cold samples, and uses the same worker launch and
GPU lease for functional and performance suites. The launcher reuses the actual
open GPU lease and passes its descriptor to QEMU, so a worker exiting cannot
release the reservation while its guest still owns VFIO. With no inherited
lease, the launcher acquires the same lock itself. `perf.py` and `cold.py` have
no separate controller entry. The `eval/perf.py JOB` worker remains the SIGTERM
target for `ci/device-bench.sh`: it retains its measurement and tears down the guest.
Before SIGTERM/SIGINT teardown, `guest/launcher.json` retains QMP
`info registers -a` as `termination_registers`, or the QMP error, so a timed-out
request retains its owner and worker instruction pointers. The outer job cap remains.
The manually dispatched `device-bench.yml` workflow selects `modelos-g485` or
`modelos-lab`, runs beside development in a temporary detached g485 worktree
or the lab device's existing checkout,
and commits this run's summary through the contents API to `results/bench/`.
The lab runner holds the existing lab check lock, inherits CPU 0–7,20–23,
and reads `lab-avoid` before each scene. It accepts only the installed short,
27B and mixed scenes. Every scene dry-runs first.
Each scene receives SIGTERM at its existing limit minus 15 seconds, starting at
job submission after the scene build and build-lock wait. The workflow deadline
still bounds preparation; the bench process group includes build children during
cleanup. `ci/device-summary.py` reads completed
measurements or incremental client/cold receipts, retaining job status,
configuration, sample counts and medians. Logs and the summary remain under
`/workspaces/modelos/evidence/ci-device/`; the appended index, resolved scenes
and raw jobs remain in place. The g485 cleanup retains its index and resolved
scenes before removing the temporary worktree. Publishing uses the contents API.
`REPLAY=<receipt directory> OUT=<output directory> bash eval/ci/device-bench.sh
"scene:seconds ..."` summarizes existing scene logs and statuses without a guest.
Ordinary performance jobs and a scene's closed batch use
the same client initialization, start receipt, completion and process-group
cleanup. A scene initializes its closed client alongside guest boot, then
reads the selected Instance route before traffic starts. Ordinary jobs retain
preboot client initialization, including cold-start measurements. Each client
is reaped before its guest exits. Existing client receipts and logs move to
`client-before-*/` before a new client starts.
For `--mode native-request`, `--reference` and `--case` select existing cases
from the unchanged model reference. Repeat `--case` and use `--requests N` to
cycle them over N independent connected clients on the SAME guest. The default
is one client per selected case, preserving the original single-case command.
Each client keeps its original prompt/output budget and independent body/SSE/
result under `native-requests/`; comparisons never decide completion. The
runtime owns admission, chunking and actual Step shapes: client concurrency
alone is not evidence of a GPU batch of that size. This is functional D
coverage, not a new benchmark setting, reference or boot runner.

## Depends on

`tools/paths.py` for host roots, the one GPU lock under `/workspaces/gpu.lock`,
and the job directory under `/workspaces/modelos/jobs`.

## Test

`eval/` is exercised by the guest suites (`./modelos bench run --dry` first)
and by the harness tests under `tests/test_*.py`.

Native request timeouts retain received token prefixes and SSE arrival records
in each child result. A partial prefix keeps the request incomplete and the
original transport error; it is never promoted to a completed inference.

`modelos test boot --mode native-request --request-file requests.json` uses the
same boot, client and owner for functional shapes. The JSON names `model` and
`requests`; each request has `case_id`, `input_ids` and `output_tokens`.
`--requests N` can cycle those records. Each stream retains its own input,
budget, raw output and completion. These files have no numerical reference:
`comparison` is null and comparison availability is false. Existing `--case`
and `--reference` commands retain their original data and comparisons. A
functional shape check does not change benchmark recipes or qualify timing.

Bounded host workers default to one glibc allocation arena, recorded as
`malloc_arena_max` in `memory.json`. This lets the independent HTTP clients
share allocator address space under the existing host limit; it changes
neither the guest RAM budget nor the RSS accounting. A client-thread launch
failure aborts the connected cohort barrier and retains one receipt per
requested client, including clients that never started. No POST is retried.

The existing native-placement check lets an owner-initiated capacity rebuild
reach Ready before asking that same Instance to park. Both request cohorts and
all raw files remain in the same guest; first-cohort files move into
`before-park`. Reference differences and fenced width remain observations.
