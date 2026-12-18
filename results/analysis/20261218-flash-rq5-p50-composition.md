# Flash RQ5 TPOT p50: which request the median picks, 2026-12-18

Status: facts to re-check. No device or guest run is started here. The
values below are read from `results/bench` receipts and the 2026-12-12
analysis notes. The per-request rows themselves (`window-0-observed.jsonl`)
are not in this repository; they remain under `/workspaces/modelos/jobs/`.

## How each receipt value is tied to a request

The `rq5-flash-modelos-sample20` window offers five requests: 448/24,
27,648/94, 48,064/119, 75,520/110 and 156,224/104 (input/output tokens,
`results/analysis/20261212-flash-prefix-score-grid.md` and
`20261212-flash-cold-start-and-source-overlap.md`). Two fields identify
the request behind a reported value:

- `complete_output_tokens` fixes the completed set: 118 is only 24+94,
  237 is only 24+94+119.
- `eval/loadgen/client.py` computes one TPOT per completed request as
  integer nanoseconds divided by `output_count - 1`. A reported value times
  23, 93 or 118 that gives an integer nanosecond count marks the 24-, 94- or
  119-token request.

`quantile()` is nearest rank over completed requests only. With two
values p50 is the smaller and p99 the larger; with three values p50 is the
middle one and p99 the largest.

## RQ5 receipts around 2026-12-12

| Receipt | Complete / output tokens | p50 ms (request) | p99 ms (request) |
| --- | --- | --- | --- |
| 20261211T090010Z-ba32a93ea | 2 / 118 | 24.07 (27,648/94) | 29.97 (448/24) |
| 20261211T140012Z-c0c366732 | 2 / 118 | 20.40 (27,648/94) | 28.58 (448/24, by elimination) |
| 20261211T190011Z-59ff78ffb | 2 / 118 | 20.08 (27,648/94) | 29.88 (448/24) |
| 20261212T000011Z-8b432e2a4 | 2 / 118 | 19.08 (27,648/94) | 28.13 (448/24) |
| 20261212T050013Z-5784b4cad | 3 / 237 | 28.44 (448/24) | 39.31 (48,064/119) |
| 20261212T100010Z-95dd362a6 | 3 / 237 | 28.24 (448/24) | 38.38 (48,064/119) |
| 20261212T150009Z-66855431f | 3 / 237 | 28.01 (448/24) | 33.88 (48,064/119) |
| 20261213T060009Z-d04db9708 | 3 / 237 | 28.59 (448/24) | 37.89 (48,064/119) |
| 20261213T110014Z-8c4f0745f | 3 / 237 | 28.03 (448/24) | 32.07 (48,064/119) |
| 20261213T160010Z-7157bddf5 | 3 / 237 | 28.33 (448/24) | 33.61 (48,064/119) |
| 20261217T150013Z-86f2b1376 | 3 / 237 | 27.46 (448/24) | 36.96 (48,064/119) |

The 8b432e2a4 job (`...1797033614548963813`) is the last RQ5 point
before the 12-12 03:00-04:45Z commits; the 5784b4cad job
(`...1797051616518389721`) is the first after them. The step in p50 from
19.08 to 28.44 ms is a change of the median from the 27,648/94 request to
the 448/24 request, because the 48,064/119 request now completes at about
39 ms/token. The 448/24 request measured 28.13-29.97 ms/token before and
28.01-28.59 ms/token after through 12-13, and 27.46 ms/token on 12-17.

No 3/5 RQ5 receipt keeps the 27,648/94 request's TPOT: with three values
it is neither p50 nor p99. Its value after the commits is read from the
RQ4 `agentx-flash-modelos-sample20` window, which offers the same five
requests and completes the same two: 20.20 ms (job
`...1797048012707762264`, e9440bb74, in the 5784b4cad receipt), 20.17 ms
(job `...1797084013060730980`, in the 66855431f receipt) and 20.33 ms (job
`...1797156014586251919`, in the 8c4f0745f receipt), all 93-token
denominators. The commit each later RQ4 job ran is not recorded next to it
in these receipts; the job ID spacing places `...1797084013060730980` ten
hours after the 04:00Z job, i.e. after 5784b4cad (inferred).

Not every receipt after 12-13 follows this pattern. For example
20261213T010011Z-252839b51 has p50 38.78 ms from the 48,064/119 request and
p99 137.44 ms from the 448/24 request, and 20261217T200010Z-680f49c95
completes 448/24 and 48,064/119 (143 tokens) without the 27,648/94 request.
These are further changes in the completed set, which p50/p99 alone cannot
show.

## What is missing

The per-request TTFT and TPOT of every offered request. `figure_inputs()`
now copies `case_id`, `input_tokens`, `output_tokens`, `complete`,
`ttft_ms` and `tpot_ms` from each `window-N-observed.jsonl` into
`native_counters[*].request_timings`, so later receipts can be compared
request by request. Earlier receipts cannot be backfilled from this
repository.
