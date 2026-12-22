<h1 align="center">ModelOS</h1>

<p align="center">
  <b>A bare-metal operating system for LLM inference and training.</b><br>
  Boot it on a GPU machine and it comes up serving models.
</p>

<p align="center">
  <b>English</b> | <a href="README.zh-CN.md">简体中文</a>
</p>

---

ModelOS is an operating system built for models, written in Rust. It has no
processes, no user space and no file system. The machine runs one kernel, and
what that kernel manages are models: their weights, KV caches, experts and GPU
programs. It drives the GPU itself from ring 0, takes its GPU kernels
unchanged from production binaries (cuBLAS, Strata, SGLang), and answers
HTTP/SSE requests with tokenization, batching and GPU launch all on one core.

Give it a GPU, on bare metal or in a KVM guest with the GPU passed through,
and boot it. It is designed for OS-level RSI (recursive self-improvement).
An agent (a program that changes the system on its own) can change settings
and policies of the running OS through one HTTP API, and undo each change (in
review: #269, #273).

<p align="center">
  <img src="docs/architecture.svg" alt="ModelOS architecture: HTTP requests reach one owner core in ring 0. At start, ModelOS boots the GPU without Linux or CUDA by replaying a recording of the NVIDIA driver's boot steps. Model Objects move between VRAM, RAM and NVMe. Every OS part is a Unit, and an agent changes Units through the Tuning API in a cycle of change, measure, and keep or undo." width="100%">
</p>

## Highlights

Measured on one NVIDIA RTX 5090 (32 GB).

- **2.4× llama.cpp's throughput on a batch.** 128 concurrent Qwen3-0.6B
  requests of 128 prompt and 128 output tokens finish a round in 2.39 s on
  ModelOS and in 5.79 s on llama.cpp (BF16 GGUF, CUDA, flash attention);
  llama.cpp's first token comes sooner, at 0.57 s against 1.15 s.
- **2.4× faster short requests than SGLang.** A Qwen3-0.6B request with a
  64-token prompt completes in 2.28 ms against SGLang's 5.48 ms; 1.9× at 512
  tokens and 1.5× at 1,024.
- **1.4× faster first token than vLLM, 1.5× than SGLang.** Qwen3.8-27B streams
  its first token 56 ms after a 128-token request; vLLM takes 80 ms and SGLang
  87 ms.
- **11× faster cold start than SGLang, 4.9× faster than CRIU restore.**
  Qwen3-0.6B streams its first token 4.95 s after the guest starts; a fresh
  SGLang process takes 54.6 s and a CRIU restore 24.5 s.
  Qwen3.8-27B streams its first token 8.0 s after the guest starts, 3.9×
  sooner than llama.cpp's 31.5 s.
- **A parked model is ready again in 1.19 s.** vLLM's sleep mode takes 1.55 to
  1.69 s for the same model.
- **Long contexts for a 27B model on one 32 GB card.** Qwen3.8-27B (NVFP4,
  hybrid Gated DeltaNet attention, MTP) serves a 48,064-token agent request
  with its first token at 8.48 s and 14.9 ms a token after that, and a
  27,648-token request at 5.10 s; SGLang on the same card accepts inputs up to
  15,760 tokens.
- **The whole GPU goes to the model.** 31.44 GiB of the 32 GB is free for
  models after boot; a vLLM process leaves at most 28.85 GiB for weights and
  KV on the same card.
- **Many models on one GPU.** Six models (Qwen3-0.6B and 8B, Qwen3Guard,
  fine-tuned copies) at 0.5 requests a second each complete 1,346 of 1,800
  requests, against 1,169 for the same models in fixed equal VRAM shares.

<details>
<summary>Receipts (job IDs in <code>results/index.jsonl</code>)</summary>

- Against llama.cpp: `bench-qwen3-06b-b128-modelos-1795808782742868044`,
  `bench-qwen3-06b-b128-llamacpp-1795902646967087407`,
  `bench-qwen3-8b-modelos-1795809854682218617`,
  `bench-qwen3-8b-llamacpp-1795905518335081020` (median of five rounds).
- Short requests: `perfaudit-20261106-closed-main-64-1-1`,
  `perfaudit-20261106-closed-main-512-1-1`,
  `perfaudit-20261106-closed-main-1024-1-1`,
  `bench-short-requests-sglang-1794509894231398105` (median of five).
- First token: `bench-qwen38-27b-nvfp4-modelos-1795310631820095057`,
  `bench-qwen38-27b-nvfp4-vllm-client-r1`,
  `bench-qwen38-27b-nvfp4-sglang-client-r1`.
- Cold start: `bench-cold-start-modelos-1795645466122989356`,
  `bench-cold-start-sglang-1794495766669804514`,
  `bench-cold-start-criu-1794495212022526566` (guest start to first token,
  median of five).
- Cold start of the 27B: `bench-cold-start-27b-modelos-sample20-1795867403324364067`
  (median of four), `bench-cold-start-27b-llamacpp-sample20-1795902999743515111`
  (one run).
- Activation: `bench-activation-modelos-qwen-1795892341137307534` (median of five),
  `bench-activation-vllm-sleep1-1794497825108927189`.
- Long context: `bench-agentx-27b-modelos-sample20-1795929554159638903`,
  `bench-agentx-27b-sglang-mtp-sample20-1795873796692119683`.
- Memory: `graph-native-route-co29`, `bench-qwen3-8b-vllm-1794505586996242640`.
- Many models: `bench-rq1-count-6-modelos-1795846638875146452`,
  `bench-rq1-count-6-fixed-modelos-1795854081280648697`.

</details>

## How it works

ModelOS replaces one general-purpose OS abstraction at a time with one built
for models:

- **Pages and page faults → object groups.** Weights, KV, experts, recurrent
  state and GPU programs are Objects in one ledger per tier, placed by the
  compute graph across VRAM, RAM and disk. A long context grows its KV in
  place; several models larger than VRAM share one card.
- **Processes → Images and Instances.** A model ships as an Image whose
  objects have precomputed layouts. Activating it DMAs them into place and
  attaches the recorded programs; parking it keeps its state for the next
  wake.
- **The scheduler → Steps.** A Step is one fenced round of GPU work over a
  model's ready requests, with the request rows as data. Cores take roles that
  can change between Steps.
- **Sockets → TCP and HTTP in the owner loop.** The NIC, TCP, HTTP parsing,
  tokenization, Step scheduling and the GPU launch run on one core in ring 0.
- **Files and the page cache → model objects placed directly.** Weights move
  from disk to RAM to VRAM by DMA, so the memory a Linux stack spends on a
  CUDA context, a caching allocator and a page-cache copy of the weights goes
  to the model.
- **Kernel modules → Units.** In an ordinary kernel, an agent cannot easily
  tell which parts it may change, and one change can be spread over several
  places. Following the plugin design of [DeepSeek Harness
  (DSH)](https://github.com/deepseek-ai/deepseek-harness), each of the 16 OS
  modules is a Unit that declares the Units it depends on and what can be
  changed while it runs: settings, and for the scheduling and placement
  policies also the code. The running system publishes this list over HTTP
  (in review: #273).
- **Per-subsystem knobs → one tuning API.** On Linux, disk, network and
  scheduler settings each have their own interface (sysctl, sysfs, ethtool),
  so a joint change takes several steps. In ModelOS one request such as
  `disk.read_lanes=2&net.ingress=8&owner.pacing_divisor=4` changes disk,
  network and scheduler together. Each of the 58 settings has a minimum and a
  maximum, and one invalid value rejects the whole request. Disk, network and
  Instance settings are on main (#265); scheduler and memory settings are in
  review (#269).
- **In-place edits → reversible changes.** A program that crashes halfway
  through a change leaves an ordinary kernel half old and half new. The
  ModelOS change controller, a program outside the kernel, writes the undo
  steps to disk first, then applies the change, measures it on live traffic, and
  keeps it or undoes it in reverse order. If the controller crashes in the
  middle, it undoes the change when it is started again. In a host-side test,
  116 trials at the limits of the settings each restored all 58 values (in
  review: #273).

```text
  HTTP/SSE ─▶ polled NIC ─▶ TCP ─▶ HTTP ─▶ tokenizer ─▶ Request ─┐
                                                                  ▼
             GPU programs ◀── Step (one round, rows as data) ◀── owner core
                  │
   weights · KV · experts · programs = Objects in VRAM ⇄ RAM ⇄ disk
```

One OS-wide budget spans every model on the machine: each model holds an
equal floor of VRAM and RAM, the rest is lent by demand, idle models park to
RAM, and wakes follow the deadlines of the requests waiting for them.

## Changing a running system

The commands below try a new configuration on a live ModelOS server and return
to the old one unless the result is clearly better. Run them from the
repository root against an active Instance (a running model) that is receiving
traffic.

The scheduler setting in the second `curl` needs #269, and `eval.evolve`
needs #269 and #273; both pull requests are under review.

```sh
export MODELOS_URL=http://127.0.0.1:8000  # address of the running server
export BOOT_ID=boot-1  # any name you choose; use a new one after every boot
curl "$MODELOS_URL/modelos/control/tuning/7"
curl --data 'disk.read_lanes=2&net.ingress=8&owner.pacing_divisor=4' "$MODELOS_URL/modelos/control/tuning"
python3 -m eval.evolve run --url "$MODELOS_URL" --instance 7 --journal "$HOME/modelos-trial-$BOOT_ID.json" --session "$BOOT_ID" --seconds 30 --cycles 4
python3 -m eval.evolve rollback-all --url "$MODELOS_URL" --instance 7 --journal "$HOME/modelos-trial-$BOOT_ID.json" --session "$BOOT_ID"
```

- **The two `curl` lines:** the first lists every setting of Instance 7 with
  its current value and range; the second changes three settings in one
  request. This direct change is not in the journal, so `rollback-all` does not
  undo it; to undo it, send the old values again.
- **`run`:** four rounds, each measuring traffic for 30 seconds, making a
  change, measuring for another 30 seconds, and keeping or undoing the change.
- **`rollback-all`:** undoes every change that `run` kept, using the journal
  file of undo records.

The instance number (7 above) comes from `/modelos/control/stats`, and the
session is any name you choose, renewed after every boot. Some effects cannot
be undone: tokens already sent, DMA transfers already finished, and cache
entries already evicted.

Details are in the [server API](os/server/README.md#joint-runtime-tuning) and
the eval guide section added by
[#273](https://github.com/yunwei37/modelos/pull/273).

## Models

| Model | Weights | Catalog | Status |
|---|---|---|---|
| Qwen3-0.6B, Qwen3-8B | BF16 | `qwen3-0.6b.toml`, `qwen3-8b.toml` | Served over HTTP/SSE; measured in the highlights above |
| Qwen3Guard-Gen 0.6B, 8B | BF16 fine-tunes | `qwen3guard-gen-*.toml` | Served alongside the Qwen3 models (many-model result above) |
| Qwen3.8-27B | NVFP4, MTP draft, hybrid Gated DeltaNet | `qwen3.8-27b-nvfp4.toml` | Served; measured in the highlights above |
| Qwen3.8-Flash-Next | IQ3_S mixture of experts, experts in RAM | `flash.toml` | Served; its composed path is still in development |
| Qwen4-35B-A3B (no MTP) | IQ4_XS GGUF, two shards | `flash.toml` architecture | Assembled with `tools/qwen4_image.py` (four concurrent slots by default, `--batch 4`). Verified live on an RTX 5090 (32 GB) with all experts VRAM-resident (64/64 cache chunks, 10.30 GiB free VRAM): serves OpenAI JSON and SSE chat completions and passes all 12 checks of `tools/smoke_serve.py` alongside Qwen3-0.6B. The MTP draft is out of scope for v1 |

Catalogs are under `models/catalog/`. Qwen4-35B-A3B is assembled differently
from the others; see [Qwen4-35B-A3B Image](#qwen4-35b-a3b-image).

## Quick start

Use Python 3.11+, prepared weights/Programs and a boot receipt from the pinned
build. Initial toolchain, firmware, VFIO/KVM and boot preparation are described
in [getting started](docs/getting-started.md) and [environment](docs/environment.md).
`./modelos build` produces the boot receipt; packing below assembles the model
Image at the location referenced by its ordered `model_disks`. Keep one Image
per model when updating an existing deployment.

1. Pack prepared model inputs (use `pack --dry-run` to inspect the command):

   ```sh
   python3 tools/pack_image.py pack --weights WEIGHTS_DIR --programs PROGRAMS_DIR \
     --numerical NUMERICAL.json --catalog models/catalog/qwen3-0.6b.toml --output IMAGE_DIR
   ```

2. Serve the prepared boot receipt in the foreground:

   ```sh
   python3 tools/serve.py --port 8000 --watchdog
   ```

   Without `--image` it reads `build-done.json` from the configured build
   directory (`build` in `paths.toml`); the receipt selects the boot disk, model
   disks and memory. The command waits
   for readiness before exposing HTTP. `--dry-run` prints its plan; Ctrl-C or
   SIGTERM tears down serving and keeps logs in the reported evidence directory.
   If the VM exits before readiness, the error includes its return code, boot
   log path and last 4 KiB of boot output.

3. Probe readiness, select a registered model, and send a request:

   ```sh
   export MODELOS_URL=http://127.0.0.1:8000
   curl -fsS "$MODELOS_URL/healthz"
   curl -fsS "$MODELOS_URL/readyz"
   curl -fsS "$MODELOS_URL/v1/models"
   export MODEL=Qwen3-0.6B  # replace with an id from /v1/models
   curl -fsS "$MODELOS_URL/v1/models/$MODEL"
   curl -fsSN "$MODELOS_URL/v1/chat/completions" -H 'Content-Type: application/json' \
     -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}],\"max_completion_tokens\":16,\"temperature\":0,\"stream\":true}"
   curl -fsS "$MODELOS_URL/metrics"
   ```

4. Check the running endpoint with a single standard-library command:

   ```sh
   python3 tools/smoke_serve.py "$MODELOS_URL" --model "$MODEL"
   ```

   This checks health, readiness, discovery, metrics, JSON and SSE answers,
   stop handling, concurrent requests and recovery after a client disconnect.
   It prints a JSON report and exits nonzero on failure. No benchmark fixtures
   are required; see [smoke verification](tools/README.md#serving-smoke-verification)
   for timeouts and answer checks.

5. Optionally supervise the endpoint. `--watchdog` on `tools/serve.py` starts
   this for you; standalone, it probes `/healthz` and `/readyz`, retains
   evidence after consecutive failures and runs only a recovery command you
   give it:

   ```sh
   python3 tools/watchdog.py "$MODELOS_URL" --interval 5 --failures 3 \
     --restart-command "RESTART_COMMAND ARGS"
   ```

   Use `--dry-run` to probe and record evidence without running recovery.

For a long-lived deployment (hardware contract, systemd unit, Prometheus), see
[production serving](docs/getting-started.md#production-serving).

Completions return JSON by default; `stream: true` returns SSE ending in
`[DONE]`. Chat supports Qwen ChatML text messages with thinking disabled.
The engine uses greedy decoding (`temperature: 0`, `top_p: 1`); tool calls,
structured output and other sampling values return 400. Unknown models return
404, exhausted admission capacity 429, and unavailable models 503. `/readyz`
returns 503 until a registered Instance is Ready. See the
[server API](os/server/README.md) for supported parameters and the retained
`/generate` API, and [operating tools](tools/README.md) for packing and watchdog
receipts. Local library checks use `./modelos test unit`.

The same Image on stock Linux/CUDA: `eval/linux_image.py` serves a ModelOS model
Image on ordinary Linux with the vendor CUDA driver, using the production Rust
model and composer through the shared library of the `linux-image` example
(`tools/linux_image.rs`, built via `models/Cargo.toml`). The benchmark suite runs
it as the RQ5 stock-Linux control (`eval/bench/suite.py`): a guest worker,
`linux_image.py worker INPUTS OUTPUT`, that reads the Image from `/dev/vda`.
It needs no GSP-RM client or bare-metal guest, only a Linux machine with a
CUDA GPU and the Image on a block device. Limits: requests are served one at a
time (`bounds.max_batch = 1` in `models/src/linux.rs`), and it is a control
path for comparison, not the ModelOS serving path.

### Qwen4-35B-A3B Image

Flash-family GGUF models are not packed with `pack_image.py`. Assemble the
no-MTP Qwen4-35B-A3B parts disk and its serve receipt from an ext4 pack disk
holding the two GGUF shards and a tokenizer directory:

```sh
python3 tools/qwen4_image.py --pack SOURCE_PACK.raw --tokenizer TOKENIZER_DIR \
  --gguf gguf/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --gguf gguf/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  --boot-disk BOOT.raw --output NEW_DIR
python3 tools/serve.py --image NEW_DIR/image.json --profile offload --port 8000 --watchdog
```

`--gguf` paths are inside the pack disk, in shard order, and `NEW_DIR` must
not exist. `--batch` sets the concurrent slots (default 4, range `1..=8`). The
step materializes the BF16 dense weights, compiles the sm_120 decode, prefill, QSA and router kernels (`tools/qwen4_kernels.py`) and
the GGUF catalogue (`tools/gguf_catalog.py`) itself; see
[operating tools](tools/README.md) for each. Serve and smoke-test it exactly
as in the steps above.

## Status

- **Inference** serves complete HTTP/SSE requests for every model above, one
  at a time or side by side on one GPU.
- **Training** has its objects in place: trainable adapters, their Adam
  moments and Step-lived gradients share the Step and device interface of
  serving ([`os/engine/training.rs`](os/engine/training.rs)); the forward and
  backward Steps are in development.
- **Machines:** the numbers above run ModelOS as the operating system of a KVM
  guest that owns the RTX 5090 through VFIO; the image also carries a UEFI
  boot path for physical machines.
- **Runtime changes.** On main: one API for disk, network and Instance
  settings (#265). Under review: scheduler and memory settings (#269, #271),
  Units and reversible trials (#273), and replacing the whole OS image while
  it runs (#270, #272), with rollback to the old image (#270). Image
  replacement is also allowed on a guest with a passed-through GPU; if a
  replacement fails there, the machine restarts into the installed image,
  because QEMU cannot save the GPU's state. Image replacement is tested in a KVM
  guest without a GPU and has not been run on a physical GPU.
- **Against llama.cpp on Qwen3-8B:** 1.19× its throughput at 16 concurrent
  requests (1,118 against 936 tokens a second); at one request llama.cpp is
  1.13× faster (98.5 against 87.0 tokens a second) and streams its first token
  sooner.
- **Next:** the latency of a single request, Flash's composed path, and more
  models through one graph composer.

## Repository

- `os/` the runtime: engine, server, platform, image, memory, devices
- `models/` model adapters (`src/`) beside the Image builders and catalogs
- `kernel/`, `kernels/` source pins, configs and GPU program capture
- `eval/`, `bench/` the guest harness, baselines and benchmark scenes
- `tests/`, `tools/` integration tests, build and receipt tools
- `docs/` design, engineering, guides and reports; `results/` measurements

Start with the [design](docs/design.md), then [engineering](docs/engineering.md).
Contributions are welcome through issues and pull requests; see
[CONTRIBUTING](CONTRIBUTING.md).

## License

MIT ([LICENSE](LICENSE)), with the GPL and third-party exceptions in [NOTICE](NOTICE).
