# Change cost by layer: what survives a change today, and what the in-place replacement proposal would change

Status: facts-only note for the repository owner. It changes no code, benchmark setting or paper text. Nothing was run on a GPU: every number below is read from records already in this repository, or is arithmetic on such numbers and says so. Please verify before relying on it. Each number names the record it comes from; section 8 shows how to recompute the derived ones.

Commit read: origin/main `e2d16d1c8` (2026-12-17 19:16:31 -0800, "server: export free VRAM and RAM gauges on /metrics (#204)"). The newest hourly record read is `results/bench/20261218T030010Z-46fd03bca-modelos-g485.json`. The state of PR #157 was read with `gh pr view 157` on 2026-12-18 (UTC): open, not a draft.

## Summary

- Today only a change to a policy object keeps weights in VRAM, KV, the GSP context and client connections. That is 3 of 4,577 OS-code commits since 2026-11-01 (section 5). Every other layer pays a build (18.703 s and 38.739 s, two samples) plus a cold start (27B median 9.733 s over 72 hourly jobs) (sections 1 and 3).
- The merged in-place replacement proposal (#161) would keep the weights and the GSP context for most engine, model and driver changes, at an estimated 1.6–3.7 s for 27B (not run). It still drops KV and live requests on every replacement, and 243 commits would still take a cold boot under its path rule (sections 2 and 5).
- Cells where ModelOS is slow stay in the table: the two-large-model wake read 245.822 s on 2026-12-17 03:00 UTC (n = 3) and 20.689 s at 23:00 UTC (n = 2); first token after 5 s idle was 21.30 ms against 3.53 ms on Linux (section 3).
- Recorded 27B cold starts of llama.cpp (36.241 s) and vLLM (678.479 s), one sample each, are 3.72 and 69.7 times the ModelOS hourly median (section 6).
- A two-point fit puts most of the 27B cold start in a part that does not grow with weight bytes (8.625 s of 11.93 s); the fit has no error estimate (section 4).

## Terms

- **Cold start**: from QEMU process start to the first token of the first request. In `results/bench/*.json` this is `qemu_to_first_s`, with the boundary text "Fresh canonical guests; QEMU process start to first observed 128/1 HTTP/SSE token". `qemu_initialization_s` is the part before the guest runs; `guest_resume_to_first_s` is the rest.
- **Hourly record**: one file in `results/bench/` written by the hourly device check. Each ModelOS cold-start job in these files carries one sample (`n: 1`); a "median over N jobs" below is the median of N single samples taken in different hours and at different commits.
- **Wake**: bringing a parked model back so that it serves again (`wake_s`, `activate_to_first_token_s`).
- **GSP**: the GPU System Processor, which runs NVIDIA's resource-manager firmware (GSP-RM). "GSP context" means that firmware state plus the GPU channels.
- **Policy object**: an ELF object loaded into a running model Instance and attached to its hooks (`os/policy-*`, loader `os/engine/policy/loaded.rs`).
- **In-place replacement**: the mechanism proposed in `docs/proposals/live-replace.md` (#161, merged 2026-12-17 12:18:26 UTC as `033e7d802`). It is a proposal: not built, not run.
- **Cell labels**: "measured" cites a record and field; "estimated" shows arithmetic on measured inputs; "not measured" means no record in results/ measures that quantity. Where a "not measured" cell still says kept or lost, it quotes the statement it rests on.

Layer of a path, used in sections 1, 2 and 5:

1. policy: `os/policy-*`, `os/policy.ld`
2. engine: `os/engine/`, `os/server/`
3. model code and weights layout: `os/model/`, `os/image/`, `os/disk/weights.rs`, `models/`
4. GPU driver and memory management: `os/gpu*`, `os/memory/`, `os/platform/`
5. kernel and the rest of the OS: `kernel/`, `kernels/`, and every other path under `os/`

## 1. What survives a change today

Source for the kept/lost statements: `docs/proposals/live-replace.md` section 1: "Today a running ModelOS can change exactly one kind of code without a reboot: a policy object attached to an Instance", and every other change needs "a rebuild; a new QEMU process; a VFIO release, which resets the GPU; a GPU System Processor (GSP) firmware boot ...; a full read of the model weights from disk". This applies to "the engine, the server, the models, and also the GPU driver code under `os/gpu`, the memory manager and the platform code".

| Layer changed | Weights in VRAM | KV cache | GSP context | Client connections | Time until tokens flow again |
|---|---|---|---|---|---|
| 1. policy object | Not measured; kept (policy path, quoted above) | Not measured; kept (same) | Not measured; kept (same) | Not measured; kept (same) | Not measured. No record of the time from attach to the next token was found in results/. Attach is refused while a Step is in flight (live-replace.md section 3.1, citing `os/engine/objects.rs:847-849`). |
| 2. engine | Lost (quoted above). Measured cost of the re-read for 27B, one sample equal to the 5-sample median: 2.420448833 s disk window plus 0.848725820 s from the last disk fence to work_data_ready (`analysis/27b-cold-start-comparison-20261203.md`, g485 cold-1) | Lost (new QEMU process); not measured | Lost: the VFIO release resets the GPU and the GSP firmware boots again. Measured 27B "GPU boot start to SERVE_READY": 1.954 s (live-replace.md section 3.2 table, from the same receipt) | Lost (new QEMU process); not measured | Estimated 28.4–48.5 s plus teardown: build 18.703 s or 38.739 s (two samples, see section 3) plus the 27B cold start median 9.733 s (72 hourly jobs). Teardown not measured (QMP quit, then waits of up to 15 s and another 15 s; live-replace.md section 3.2). |
| 3. model code and weights layout | Lost, as row 2 | Lost, as row 2 | Lost, as row 2 | Lost, as row 2 | Estimated as row 2. A change whose build rewrites a model disk also pays the disk write: not measured. |
| 4. GPU driver and memory management | Lost, as row 2 | Lost, as row 2 | Lost, as row 2 | Lost, as row 2 | Estimated as row 2. |
| 5. kernel and rest of OS | Lost, as row 2 | Lost, as row 2 | Lost, as row 2 | Lost, as row 2 | At least row 2; not measured. The time to rebuild the Linux kernel after a configuration change was not found in results/. The only bzImage step found is "Merged role -> bzImage written", 10.293 s and 13.120 s (link step only, `docs/reports/short-requests-20261202.md` check 42 and check 41). |

Cold start alone, ModelOS, measured (hourly records, `qemu_to_first_s`, scene `cold-start-27b-modelos-sample20` and `cold-start-flash-modelos-sample20`):

| Model | Jobs (1 sample each) | First and last record | Median | Min | Max | Median QEMU initialization | Median guest part |
|---|---:|---|---:|---:|---:|---:|---:|
| 27B | 72 | 20261203T153015Z, 20261218T020009Z | 9.733 s | 9.288 s | 74.371 s | 3.711 s | 5.900 s |
| Flash | 38 | 20261204T180010Z, 20261218T020009Z | 21.498 s | 19.792 s | 89.679 s | 3.702 s | 17.821 s |

The 27B series is not unimodal: in early December many samples fall near 13.4–15.8 s and the rest near 9.3–10.7 s. The record boundary says "File-page residency and output differences are observations", that is, host page-cache state is not controlled.

## 2. What the merged proposal (#161) and the open PR #157 would change

Everything in this section is **proposed, not run**. Path rule: live-replace.md section 4.6. Survival: live-replace.md section 6.1. Times: live-replace.md section 7, for 27B, all labelled there as estimates.

| Layer changed | Path under the section 4.6 rule | Weights in VRAM | KV cache | GSP context | Client connections | Start to first token, 27B (excludes the build, which still runs) |
|---|---|---|---|---|---|---|
| 1. policy object | Unchanged (policy path) | Kept | Kept | Kept | Kept | Not measured, as today |
| 2. engine | In place, weights reused, unless the commit also touches a file in rows 3–5 lists | Kept ("the reused weight bytes") | Dropped ("KV, the prefix cache and live requests, dropped") | Kept ("the GSP-RM firmware context and the channels") | Not kept: live requests dropped; "the network and disk controllers, reset and initialized again" | Estimated 1.6–3.7 s |
| 3. model code and weights layout | In place reading weights if it touches `os/image/activation/{upload,body,residency}.rs` or `os/disk/weights.rs`; cold boot if its build rewrites a model disk; otherwise in place with reuse | Reused, or read from disk | Dropped | Kept, except cold-boot cases | Not kept | Estimated 1.6–3.7 s with reuse; 4.0–6.2 s when reading weights (1.6–3.7 s plus 2.420–2.521 s); cold-boot cases as today |
| 4. GPU driver and memory management | Cold boot for `os/gpu/bootstrap*`, `os/gpu/device.rs`, `os/gpu/device/restore.rs`, `os/gpu/gsp.rs`, `os/gpu/channel.rs`, `os/gpu/device/channels.rs`, `os/gpu/page_tables*`, `os/gpu/device/space.rs`, `os/gpu/device/events.rs`, `os/gpu/fault_buffer.rs`, `os/gpu/access.rs`, `os/gpu/notification.rs`; in place reading weights for `os/memory/state/kv.rs`; in place with reuse otherwise | Reused, read, or lost (cold) | Dropped | Kept, except cold-boot cases | Not kept | 1.6–3.7 s, 4.0–6.2 s, or as today |
| 5. kernel and rest of OS | Cold boot for `os/boot/`, `os/pci.rs`, `kernel/modelos.config`, `kernel/configs/`, the kernel patches, and any change of cargo features or compiler flags; in place for other `os/` paths (for example `os/net`, `os/nic`, `os/disk`) | Reused or lost (cold) | Dropped | Kept, except cold-boot cases | Not kept | 1.6–3.7 s or as today |

How live-replace.md builds the 1.6–3.7 s estimate (section 7): the phases it keeps from the section 3.2 receipt add up to 1.489 s; starting 7 application processors adds about 0.07 s, plus the jump, the drain and the upload; plus between none and all of the 1.954 s from GPU boot start to SERVE_READY. The time against which it compares is the 27B cold start 10.506–10.846 s over five samples (`analysis/27b-cold-start-comparison-20261203.md`).

The proposal drops KV and live requests on every replacement, so neither the KV column nor the connections column changes for any row.

PR #157 (open, "gpu: resume a booted GSP queue and its channels from recorded cursors"): it adds a `GpuResume` record, `Booted::record` and `unsafe Booted::resume`, `Mapped::resume_at(tx, rx)` and a `Cursor` argument to `Context::inherit`. Its description says "There is no production caller yet" and that it was tested on the host only; it lists what is "Not proven without a GPU" (whether GSP-RM accepts re-posted controls from a resumed owner, whether queue and channel positions survive an image jump, whether the release word proves consumption, whether doorbells keep working). By itself it changes no cell of section 1. It is stage 1 of the in-place path that rows 2–5 above would need.

## 3. Measured cells where ModelOS is slow

| What | Value | Samples | Date | Record |
|---|---:|---|---|---|
| Wake, two large models, 4-copy RQ1 scene | 245.822 s median, p99 271.284 s | n = 3 | 2026-12-17 03:00 UTC | `results/bench/20261217T030011Z-96b9a7ffe-modelos-g485.json`, `/figure_numbers[0]/metrics/wake_s`, scene `rq1-large-count-4-modelos-sample20` |
| Same scene, newest record | 20.689 s median, p99 22.370 s | n = 2 | 2026-12-17 23:00 UTC | `results/bench/20261217T230011Z-7b153a470-modelos-g485.json`, same pointer |
| Same scene family, 8 copies, largest recorded median | 752.646 s | n = 1 | 2026-12-11 22:00 UTC | `results/bench/20261211T220011Z-f757499f3-modelos-g485.json`, scene `rq1-large-count-8-modelos-sample20` |
| Wake under multi-model load, 0.6B | 1.28 s (p50 1277.7 ms) | medians of wakes after each instance's first activation, `bench-rq1-count-*-modelos-*` jobs | document committed 2026-11-28 | `docs/reports/boot-wake-floor.md` section 3, row "wake total" |
| Wake under multi-model load, 8B | 2.09 s (p50 2086.9 ms) | same | same | same |
| Wake, 27B alone, activation to first token | 1.062 s median of per-job values | 72 jobs | 2026-12-03 to 2026-12-18 | scene `activation-modelos-27b`, `activate_to_first_token_s` |
| Wake, Flash alone, activation to first token | 0.441 s median of per-job values | 26 jobs | 2026-12-12 to 2026-12-18 | scene `activation-modelos-flash`, `activate_to_first_token_s` |
| First token after 5 s idle, Qwen3-0.6B, ModelOS against Linux | 21.30 ms against 3.53 ms | 20 requests per side, median | measurement era 2026-11-01 (document name) | `docs/history/design-2026-11-01.md` line 239: "removing it has so far made idle-to-first-token worse, 21.30 against 3.53 ms"; conditions in `docs/research/2026-11-numbers.md` line 89 |
| Build, 0.6B short-request scene, job name to boot disk written | 18.703 s (check 42), 38.739 s (check 41) | 1 each | 2026-12-02 | `docs/reports/short-requests-20261202.md`, row "Total name allocation -> boot disk written" |
| Builder step, lab 27B cold and activation points | 32.896 s, 31.624 s | 1 each | 2026-12-03 | `analysis/g485-preparation-20261203.md`, row "Builder to submit" |

A shorter wake on current code, the 0.6B model re-woken while the 8B model is present (`bench-rq1-count-2-modelos`, instance 1), has a median of 317.2 ms over 14 samples from 2026-12-05 to 2026-12-17. That value is computed from ROLE_LIFECYCLE lines and is not a field in `results/bench`; PR #202 (open) adds it, dated, to `docs/reports/boot-wake-floor.md`. It is a different scene from the 245.822 s row above.

## 4. Cold start split into a fixed part and a part proportional to weight bytes

Points (QEMU start to first token):

| Model | Weight bytes (source) | Record | Median cold start | Samples |
|---|---:|---|---:|---|
| Qwen3-0.6B | 1,214,251,008 (`docs/history/todo-lane-log-2026-11-23.md` line 1358, `accounted_host_bytes`) | job `bench-cold-start-modelos-1795645466122989356`, commit 978a50baa, 2026-11-25 (`results/coldstart-hourly-20261202.json` references[0]; `docs/todo.md` line 170) | 8.814298408 s (guest part 4.950705470 s) | 5 |
| Qwen3.8-27B | 21,234,802,688 (`analysis/27b-cold-start-comparison-20261203.md` line 94, logical Body transfer bytes) | job `bench-cold-start-27b-modelos-1795645591936027780`, reported beside the 0.6B job in `docs/reports/boot-wake-floor.md` section 1 | 11.93 s (guest part 7.96 s) | 5 |
| Qwen3.8-27B | same | job `...-1795867403324364067`, commit 17ef79cf0 (`results/coldstart-hourly-20261202.json`) | 11.474064742 s | 5 |
| Qwen3.8-27B | same | check 53, `results/coldstart-27b-check53.json` (job interrupted, 4 of 5 samples completed) | 10.859817270 s | 4 |
| Qwen3.8-27B | same | g485 run 47039332097, `analysis/27b-cold-start-comparison-20261203.md` | 10.626998112 s (range 10.506694733–10.846035256) | 5 |
| Qwen3.8-27B | same | hourly records, section 1 | 9.733 s | 72 jobs, 1 sample each |
| Flash | not found in results/ | hourly records, section 1 | 21.498 s | 38 jobs, 1 sample each |
| Qwen3-8B | 16,381,747,200 packed weight bytes (`docs/osdi/on-top.md` line 434, an admission size) | no ModelOS cold-start record found | not measured | 0 |

Flash is left out of the fit: the number of weight bytes it reads before its first token was not found in results/, and its experts are streamed, so its total weight size would not be the right input.

Fits (estimated; two points each, so no error estimate is possible):

| Fit | Inputs | Per-byte part | Fixed part | 27B split |
|---|---|---:|---:|---|
| A, same report | 0.6B 8.814298408 s; 27B 11.93 s (both `boot-wake-floor.md`, 5 samples each) | (11.93 − 8.814298408) / (21,234,802,688 − 1,214,251,008) = 0.1556 s per GB (6.43 GB/s) | 8.814298408 − 0.1556 × 1.214251008 = 8.625 s | 8.625 s fixed + 3.305 s per-byte of 11.93 s |
| B, guest part only | 0.6B 4.950705470 s; 27B 7.96 s (same report) | 0.1503 s per GB | 4.768 s (QEMU initialization, 3.87 s and 3.97 s in that report, comes on top) | 4.768 s fixed + 3.192 s per-byte of 7.96 s |
| C, mixed dates | 0.6B 8.814298408 s (2026-11-25, n = 5); 27B 9.733 s (hourly median, n = 72, 2026-12-03 to 2026-12-18) | 0.0459 s per GB | 8.759 s | 8.759 s fixed + 0.975 s per-byte of 9.733 s |

Phase split of one 27B receipt (measured, no fit): in g485 cold-1 (10.626998112 s, equal to the 5-sample median), the weight disk window (2.420448833 s) and the last disk fence to work_data_ready (0.848725820 s) add up to 3.269174653 s. The rest is 7.357823459 s.

## 5. Commit counts by layer

Command, run on origin/main `e2d16d1c8` and, to compare with live-replace.md, on `f13a0818d` (2026-12-16 13:29:35 +0000):

    git -C <repo> log <rev> --since=2026-11-01 --no-merges --name-only --format=@@%H

A commit is counted when at least one of its files is under `os/`, `models/`, `kernel/` or `kernels/`, does not end in `.md`, and is not a test file. Test file here means: the path contains `/tests/`, or the file name starts with `test_`, ends with `_test.rs` or `_tests.rs`, or is `tests.rs`. live-replace.md states the same filter in words ("excluding `*.md` and test files") without defining test files, which is the likely source of the small differences below. The layer mapping is the one at the top of this file.

| Count | origin/main e2d16d1c8 | f13a0818d | live-replace.md at f13a0818d |
|---|---:|---:|---:|
| OS-code commits since 2026-11-01 | 4,577 | 4,546 | 4,551 |
| Touch only policy objects | 3 | 3 | 3 |
| Deepest layer engine | 569 | 557 | — |
| Deepest layer model code and weights layout | 2,078 | 2,064 | — |
| Deepest layer GPU driver and memory management | 1,190 | 1,189 | — |
| Deepest layer kernel and rest of OS | 737 | 733 | — |
| Touch `os/gpu` | 671 | 670 | 670 |
| Touch `os/memory` | 533 | 533 | 533 |
| Touch `os/platform` | 294 | 292 | 292 |
| Touch any of `os/gpu`, `os/memory`, `os/platform` | 1,341 | 1,338 | 1,338 |
| Cold boot under the section 4.6 path rule (path part only) | 243 | 242 | 231 |
| In place, weights read | 344 | 343 | 343 |
| In place, weights reused | 3,990 | 3,961 | 3,977 |
| Of the `os/gpu`/`os/memory`/`os/platform` commits, in place (read or reuse) | 1,117 | 1,115 | 1,115 |

"Deepest layer" means the highest-numbered layer among the commit's counted files, so the five deepest-layer rows sum to the total. The cold-boot reproduction uses only the file patterns of section 4.6 (the cargo-feature, compiler-flag and disk-rewrite conditions cannot be read from paths), and treats "the kernel patches" as `kernel/*.patch`. Commits touching any policy-object path, without the "only" condition: 41 (`git log --since=2026-11-01 --no-merges --format=%h origin/main -- 'os/policy-*' 'os/policy.ld' | wc -l`; this one does not apply the test-file filter).

## 6. Cold start of vendor baselines recorded in the repository

Same scene boundary as ModelOS (QEMU start to first 128/1 HTTP/SSE token, fresh guests). These are separate runs at different commits and dates, not paired runs.

| Engine and model | QEMU start to first token | Samples | Record (file, JSON pointer) |
|---|---:|---:|---|
| llama.cpp, 27B | 36.241377345 s | 1 | `results/bench/baselines-once-20261204.json`, `/baselines[25]`, job `bench-cold-start-27b-llamacpp-sample20-1795902999743515111` |
| vLLM, 27B | 678.478714742 s | 1 | `results/bench/20261218T020009Z-c8479b89e-modelos-g485.json`, `/baselines[7]`, job `bench-cold-start-27b-vllm-sample20-1796374811485620724` |
| llama.cpp, Flash | 50.713741506 s | 1 | `results/bench/baselines-once-20261204.json`, `/baselines[26]` |
| SGLang, 0.6B | 58.672715301 s, 59.3635744 s, 87.935956781 s (three jobs) | 5 each | `results/bench/baselines-once-20261204.json`, `/baselines[20]` to `/baselines[22]` |
| CRIU restore, 0.6B | 28.539123161 s | 5 | same file, `/baselines[19]` |
| ServerlessLLM native, 0.6B | 72.865738374 s | 1 | `results/bench/20261218T020009Z-c8479b89e-modelos-g485.json`, `/baselines[12]` |
| Strata, Flash | no first-token field; `qemu_to_complete_s` 62.181795447 s and 72.881966523 s | 1 each | `results/bench/20261209T030010Z-29cf3c70e-modelos-g485.json`, `/baselines[14]`, `/baselines[15]` |
| SGLang, 27B | not measured: startup failed, "Can't load image processor" | — | `results/lab-startup-20261205.json` |

Ratios (estimated; the result depends on which ModelOS 27B number is the divisor):

| Divisor, ModelOS 27B cold start | llama.cpp 36.241 s divided by it | vLLM 678.479 s divided by it |
|---|---:|---:|
| 9.733 s, hourly median of 72 | 3.72 | 69.7 |
| 9.288 s, hourly minimum | 3.90 | 73.0 |
| 10.627 s, 5-sample median of 2026-12-03 | 3.41 | 63.8 |

Flash: llama.cpp 50.714 s divided by the ModelOS Flash hourly median 21.498 s is 2.36.

## 7. Check of claims from an earlier analysis outside this repository

| Claim (restated in English) | Result | Evidence |
|---|---|---|
| Changing engine logic in process costs about 0.25–0.51 s (LiveInfer, self-reported, other hardware) | Not found | "LiveInfer" does not appear in the repository. Not checked against an outside source here. live-replace.md cites a different system, RSInfer, at "1.00–2.22 s" (section 8.3); not checked here either. |
| Replacing an engine process costs seconds to minutes | Not checked as stated | Section 6 gives recorded vendor cold starts of 28.5–678.5 s; these are whole cold starts, not engine-process swaps. |
| 4,551 OS commits, only 3 touch only policy objects | Confirmed, with a definition caveat | live-replace.md sections 1 and 3.1 state 4,551 and 3 at f13a0818d. Reproduction (section 5): 4,546 and 3 at f13a0818d, 4,577 and 3 at origin/main. |
| A one-line engine change pays an 18.7 s build | Confirmed as a single sample | 18.703 s is check 42 of the 0.6B short-request scene on 2026-12-02; the other sample, check 41, is 38.739 s. |
| Cold start 9.35–11.93 s | 11.93 s confirmed; 9.35 s not found | 11.93 s: 27B, 5 samples, boot-wake-floor.md section 1. No record holds 9.35 s; the 27B hourly minimum is 9.288 s and the median 9.733 s. |
| 18–37 times slower than in-process engine reload on Linux | Not checked | Depends on the LiveInfer input above. |
| The README says "Built for fast change, so that agents can iterate the OS themselves" | Refuted as to location | The sentence is in `docs/design.md` lines 24–25. `README.md` line 18 says "It is designed for OS-level RSI (recursive self-improvement)". |
| `docs/osdi/plan.md` line 88 lists "kernel replacement" under "Dropped, no more time", written before #161 merged | Confirmed | Line 88: "**Dropped, no more time:** AlpinDale hybrid, DPS, the composed provider, SGLang's auto48 default, more clock and power trials, kernel replacement." Last change to plan.md: 2026-12-02; #161 merged 2026-12-17. |
| SGLang Weight Cache Daemon: weight load about 495 s to 0.63 s, startup 8.8 min to 0.528 min | Not found | Not in the repository; not checked against the outside source here. |
| NVIDIA Dynamo GPU Memory Service does the same kind of thing | Partly found | live-replace.md section 3.3: "its GPU Memory Service is released open-source software in the ai-dynamo/dynamo repository"; section 8.3: it "lets engine processes reattach allocations that survive an engine failure". |
| The stock driver after kexec is stopped by the WPR2 check (K2) | Confirmed | `docs/history/design-2026-11-01.md` line 834: "the new RM stops at its WPR2 guard with `NV_ERR_INVALID_STATE` (`0x40`) because WPR2 is already up"; live-replace.md section 3.3 quotes "unexpected WPR2 already up, cannot proceed with booting GSP". |
| ModelOS time to tokens after a change at any layer is flat at an estimated 1.6–3.7 s | Partly confirmed | 1.6–3.7 s is the live-replace.md estimate for 27B in-place replacement with weight reuse (section 7), not run. Under its own section 4.6 rule, kernel configuration, boot code, GPU bring-up files and feature or flag changes take a cold boot, and weight-placement changes add 2.420–2.521 s, so the estimate is not the same at every layer. |
| Kept cells where ModelOS loses: 245.822 s wake | Confirmed, dated | 2026-12-17 03:00 UTC record, n = 3 (section 3). A later record of the same scene, 2026-12-17 23:00 UTC, has 20.689 s, n = 2. |
| Wake under load 1.28 s | Confirmed | boot-wake-floor.md section 3, 0.6B, p50 1277.7 ms; committed 2026-11-28. |
| First token after idle 21.30 ms | Confirmed | design-2026-11-01.md line 239, against 3.53 ms on Linux; 20 requests per side, 5 s idle, 0.6B. |
| In-place change estimated 3.1–14.8 times slower than in-process reload on Linux | Not checked | Arithmetic 1.6/0.51 = 3.1 and 3.7/0.25 = 14.8 holds, but the 0.25–0.51 s input was not found. |
| 27B cold start 11.93 s has a fixed part of 7.29 s | Not reproduced | No record holds 7.29 s. Fit A in section 4 gives a fixed part of 8.625 s of 11.93 s. The measured phase split of a different 27B receipt (10.627 s) leaves 7.358 s outside the weight read. |
| Against llama.cpp 36.2 s the ratio is 3.87; against vLLM 678.5 s about 72; one sample each | Values confirmed; ratios depend on the divisor | Both baselines have one sample (section 6). 3.87 and 72 need a ModelOS divisor near 9.36–9.42 s, which is not a recorded median; with the 72-job median the ratios are 3.72 and 69.7. |
| Correction: the wake with a second model is now about 317.2 ms | Confirmed for a different scene | 317.2 ms is the 0.6B re-wake with 8B present (`bench-rq1-count-2-modelos`, 14 samples, 2026-12-05 to 2026-12-17), computed from ROLE_LIFECYCLE lines, not stored as a field; see PR #202. It does not replace the 245.822 s two-large-model row. |

## 8. How to recompute

Every value in sections 1, 3, 4 and 6 that names a scene comes from walking each `results/bench/*.json` at origin/main and collecting objects that carry `scene` and a `metrics` dictionary (in `figure_numbers` and `baselines`), de-duplicated by `job` because later files repeat earlier jobs:

    import json, subprocess, statistics
    R = ['git', '-C', '<repo>']
    files = subprocess.run(R + ['ls-tree', '--name-only', 'origin/main:results/bench'],
                           capture_output=True, text=True).stdout.split()
    jobs = {}
    def walk(x):
        if isinstance(x, dict):
            if x.get('scene') == SCENE and METRIC in (x.get('metrics') or {}):
                jobs[x.get('job')] = x['metrics'][METRIC]['median']
            for v in x.values(): walk(v)
        elif isinstance(x, list):
            for v in x: walk(v)
    for f in files:
        walk(json.loads(subprocess.run(R + ['show', 'origin/main:results/bench/' + f],
                                       capture_output=True, text=True).stdout))
    print(len(jobs), statistics.median(jobs.values()), min(jobs.values()), max(jobs.values()))

With SCENE = `cold-start-27b-modelos-sample20` and METRIC = `qemu_to_first_s` this gives 72 jobs, 9.733 s, 9.288 s and 74.371 s. The "median of per-job values" in section 3 is the same calculation on `activation-modelos-27b` or `activation-modelos-flash` with `activate_to_first_token_s`. The fits in section 4 are the two-point line through the stated (bytes, seconds) pairs. The commit counts in section 5 come from the git command and filter written there.
