<h1 align="center">ModelOS</h1>

<p align="center">
  <b>一个直接运行在硬件上、专门做 LLM 推理和训练的操作系统。</b><br>
  在一台带 GPU 的机器上启动它，启动完成后就能对外提供模型服务。
</p>

<p align="center">
  <a href="README.md">English</a> | <b>简体中文</b>
</p>

---

ModelOS 是一个专门为模型设计的操作系统，用 Rust 编写。它没有进程，没有用户态，也没有文件系统。整台机器只运行一个内核，这个内核管理的对象是模型：模型的权重、KV cache（保存已算过的注意力中间结果，避免重复计算）、专家（expert，混合专家模型里的子网络）和 GPU 程序。它在 ring 0（CPU 最高权限级）上自己驱动 GPU，GPU kernel 原样取自生产环境的二进制文件（cuBLAS、Strata、SGLang），并且在同一个 CPU 核上完成分词、组 batch（把多个请求合成一批一起算）和启动 GPU，以此应答 HTTP/SSE 请求。

给它一块 GPU，可以是物理机，也可以是把 GPU 直通进去的 KVM 虚拟机，然后启动即可。它的设计目标是操作系统层面的 RSI（recursive self-improvement，递归自我改进）。agent（一个能自行修改系统的程序）可以通过一个 HTTP API 修改正在运行的操作系统的设置和策略，并且每一次修改都能撤销（审核中：#269、#273）。

<p align="center">
  <img src="docs/architecture.svg" alt="ModelOS 架构：HTTP 请求到达 ring 0 中的一个 owner core。启动时，ModelOS 不依赖 Linux 和 CUDA，而是重放一份记录下来的 NVIDIA 驱动启动步骤来启动 GPU。模型 Object 在 VRAM、RAM 和 NVMe 之间移动。每个操作系统组成部分都是一个 Unit，agent 通过统一调参接口修改 Unit，循环执行修改、测量、保留或撤销。" width="100%">
</p>

## 亮点

以下数据均在一块 NVIDIA RTX 5090（32 GB）上测得。

- **批量请求的吞吐量是 llama.cpp 的 2.4 倍。** 128 个并发的 Qwen3-0.6B 请求，每个请求输入 128 个 token、输出 128 个 token，一轮全部完成在 ModelOS 上用时 2.39 s，在 llama.cpp 上用时 5.79 s（BF16 GGUF、CUDA、flash attention）；llama.cpp 的首 token 更早出现，为 0.57 s，ModelOS 为 1.15 s。
- **短请求比 SGLang 快 2.4 倍。** 一个提示长度为 64 个 token 的 Qwen3-0.6B 请求用时 2.28 ms，SGLang 用时 5.48 ms；提示长度为 512 个 token 时快 1.9 倍，1,024 个 token 时快 1.5 倍。
- **首 token 比 vLLM 快 1.4 倍，比 SGLang 快 1.5 倍。** Qwen3.8-27B 收到一个 128 token 的请求后 56 ms 流式返回首 token；vLLM 需要 80 ms，SGLang 需要 87 ms。
- **冷启动比 SGLang 快 11 倍，比 CRIU 恢复快 4.9 倍。** 虚拟机启动后 4.95 s，Qwen3-0.6B 流式返回首 token；新启动的 SGLang 进程需要 54.6 s，CRIU 恢复需要 24.5 s。Qwen3.8-27B 在虚拟机启动后 8.0 s 流式返回首 token；llama.cpp 需要 31.5 s，是 ModelOS 的 3.9 倍。
- **一个停放（park）的模型 1.19 s 内重新可用。** vLLM 的 sleep 模式对同一个模型需要 1.55 到 1.69 s。
- **一块 32 GB 显卡上，27B 模型也能处理长上下文。** Qwen3.8-27B（NVFP4、混合 Gated DeltaNet 注意力、MTP）处理一个 48,064 token 的 agent 请求，首 token 在 8.48 s 出现，之后每个 token 14.9 ms；处理一个 27,648 token 的请求，首 token 在 5.10 s 出现。同一块显卡上的 SGLang 最多只接受 15,760 token 的输入。
- **整块 GPU 都留给模型。** 启动后 32 GB 中有 31.44 GiB 可供模型使用；在同一块显卡上，一个 vLLM 进程最多只给权重和 KV 留出 28.85 GiB。
- **一块 GPU 上运行多个模型。** 六个模型（Qwen3-0.6B 和 8B、Qwen3Guard、微调副本）各自每秒 0.5 个请求，1,800 个请求中完成 1,346 个；同样这些模型如果按固定的等份划分 VRAM（显存），只完成 1,169 个。

<details>
<summary>实验记录（job ID 见 <code>results/index.jsonl</code>）</summary>

- 与 llama.cpp 对比：`bench-qwen3-06b-b128-modelos-1795808782742868044`、`bench-qwen3-06b-b128-llamacpp-1795902646967087407`、`bench-qwen3-8b-modelos-1795809854682218617`、`bench-qwen3-8b-llamacpp-1795905518335081020`（五轮取中位数）。
- 短请求：`perfaudit-20261106-closed-main-64-1-1`、`perfaudit-20261106-closed-main-512-1-1`、`perfaudit-20261106-closed-main-1024-1-1`、`bench-short-requests-sglang-1794509894231398105`（五次取中位数）。
- 首 token：`bench-qwen38-27b-nvfp4-modelos-1795310631820095057`、`bench-qwen38-27b-nvfp4-vllm-client-r1`、`bench-qwen38-27b-nvfp4-sglang-client-r1`。
- 冷启动：`bench-cold-start-modelos-1795645466122989356`、`bench-cold-start-sglang-1794495766669804514`、`bench-cold-start-criu-1794495212022526566`（从虚拟机启动到首 token，五次取中位数）。
- 27B 冷启动：`bench-cold-start-27b-modelos-sample20-1795867403324364067`（四次取中位数）、`bench-cold-start-27b-llamacpp-sample20-1795902999743515111`（一次）。
- 唤醒：`bench-activation-modelos-qwen-1795892341137307534`（五次取中位数）、`bench-activation-vllm-sleep1-1794497825108927189`。
- 长上下文：`bench-agentx-27b-modelos-sample20-1795929554159638903`、`bench-agentx-27b-sglang-mtp-sample20-1795873796692119683`。
- 显存：`graph-native-route-co29`、`bench-qwen3-8b-vllm-1794505586996242640`。
- 多模型：`bench-rq1-count-6-modelos-1795846638875146452`、`bench-rq1-count-6-fixed-modelos-1795854081280648697`。

</details>

## 工作原理

ModelOS 把通用操作系统的抽象逐个换成为模型设计的抽象：

- **页和缺页 → 对象组。** 权重、KV、专家、循环状态和 GPU 程序都是 Object（对象），每一级存储各有一本账，由计算图决定它们放在 VRAM、RAM（内存）还是磁盘上。长上下文的 KV 原地增长；多个比 VRAM 还大的模型可以共用一块显卡。
- **进程 → Image 和 Instance。** 一个模型以 Image（模型镜像）的形式发布，里面各个对象的布局已经事先算好。激活一个模型时，用 DMA（不经过 CPU 的直接内存传输）把这些对象搬到位，再挂上事先录好的程序；停放时保留它的状态，等下次唤醒。
- **调度器 → Step。** 一个 Step 是对一个模型所有就绪请求做的一轮 GPU 计算，前后有同步屏障隔开，请求的各行作为数据传入。各个 CPU 核承担不同角色，角色可以在 Step 之间切换。
- **Socket → owner 循环里的 TCP 和 HTTP。** NIC（网卡）、TCP、HTTP 解析、分词、Step 调度和 GPU 启动全部在 ring 0 的同一个核上运行。
- **文件和 page cache → 直接放置的模型对象。** 权重通过 DMA 从磁盘到 RAM 再到 VRAM，因此在 Linux 软件栈上花在 CUDA context、缓存分配器和权重的 page cache 副本上的内存，在这里都给了模型。
- **内核模块 → Unit。** 在普通内核里，agent 不容易分清哪些部分可以改，一次修改也可能分散在好几个地方。ModelOS 参照 [DeepSeek Harness（DSH）](https://github.com/deepseek-ai/deepseek-harness) 的插件式设计，把 16 个操作系统模块各做成一个 Unit（单元）。每个 Unit 声明自己依赖哪些 Unit，以及运行时哪些内容可以修改：可以改设置，调度策略和放置策略还可以改代码。运行中的系统通过 HTTP 公开这份清单（审核中：#273）。
- **各子系统各自的调节开关 → 一个统一调参接口。** 在 Linux 上，磁盘、网络和调度器的设置各有各的接口（sysctl、sysfs、ethtool），一次联合修改要分好几步。在 ModelOS 里，一个请求，例如 `disk.read_lanes=2&net.ingress=8&owner.pacing_divisor=4`，就能同时修改磁盘、网络和调度器。58 项设置每一项都有最小值和最大值，只要有一个值不合法，整个请求都会被拒绝。磁盘、网络和 Instance 设置已合入 main（#265），调度器和内存设置在审核中（#269）。
- **原地修改 → 可撤销的修改。** 在普通内核里，如果修改程序在改到一半时崩溃，系统会处于一半旧、一半新的状态。ModelOS 的修改控制程序运行在内核之外，它先把撤销步骤写到磁盘上，再应用修改，在实际流量上测量效果，然后保留修改，或者按相反顺序撤销。如果控制程序中途崩溃，重新启动控制程序时会撤销这次修改。在一次主机端测试中，116 次把设置推到上下限的试验，每一次都把全部 58 个值恢复了原状（审核中：#273）。

```text
  HTTP/SSE ─▶ polled NIC ─▶ TCP ─▶ HTTP ─▶ tokenizer ─▶ Request ─┐
                                                                  ▼
             GPU programs ◀── Step (one round, rows as data) ◀── owner core
                  │
   weights · KV · experts · programs = Objects in VRAM ⇄ RAM ⇄ disk
```

整台机器上的所有模型共用一份操作系统级的预算：每个模型都保有一份相同的 VRAM 和 RAM 下限，其余部分按需求借出，空闲的模型停放到 RAM，唤醒顺序按等待它们的请求的截止时间安排。

## 修改正在运行的系统

下面这组命令在一台正在运行的 ModelOS 服务器上试用一套新配置，除非结果明显变好，否则回到旧配置。请在仓库根目录下运行，对象是一个正在接收流量的活动 Instance（一个正在运行的模型）。

第二条 `curl` 里的调度器设置需要 #269，`eval.evolve` 需要 #269 和 #273；这两个 pull request 都还在审核中。

```sh
export MODELOS_URL=http://127.0.0.1:8000  # 正在运行的服务器地址
export BOOT_ID=boot-1  # 名字任取；每次启动后换一个新名字
curl "$MODELOS_URL/modelos/control/tuning/7"
curl --data 'disk.read_lanes=2&net.ingress=8&owner.pacing_divisor=4' "$MODELOS_URL/modelos/control/tuning"
python3 -m eval.evolve run --url "$MODELOS_URL" --instance 7 --journal "$HOME/modelos-trial-$BOOT_ID.json" --session "$BOOT_ID" --seconds 30 --cycles 4
python3 -m eval.evolve rollback-all --url "$MODELOS_URL" --instance 7 --journal "$HOME/modelos-trial-$BOOT_ID.json" --session "$BOOT_ID"
```

- **两条 `curl` 命令：** 第一条列出 Instance 7 的每一项设置，以及它的当前值和取值范围；第二条在一个请求里修改三项设置。这次直接修改不会记入日志文件，`rollback-all` 不会撤销它；要撤销，请把旧值重新发送一次。
- **`run`：** 执行四轮，每一轮先测量 30 秒流量，做一次修改，再测量 30 秒，然后保留或撤销这次修改。
- **`rollback-all`：** 根据记录撤销信息的日志文件，撤销 `run` 保留下来的所有修改。

Instance 编号（上例中是 7）从 `/modelos/control/stats` 获取；session 是任取的名字，每次启动后更换。有些效果无法撤销：已经发出去的 token、已经完成的 DMA 传输，以及已经被逐出的缓存条目。

详细说明见 [server API](os/server/README.md#joint-runtime-tuning)，以及 [#273](https://github.com/yunwei37/modelos/pull/273) 新增的 eval 指南章节。

## 模型

| 模型 | 权重 | 目录文件 | 状态 |
|---|---|---|---|
| Qwen3-0.6B，Qwen3-8B | BF16 | `qwen3-0.6b.toml`，`qwen3-8b.toml` | 通过 HTTP/SSE 提供服务；数据见上面的亮点 |
| Qwen3Guard-Gen 0.6B，8B | BF16 微调版 | `qwen3guard-gen-*.toml` | 与 Qwen3 模型同时提供服务（见上面的多模型结果） |
| Qwen3.8-27B | NVFP4、MTP 草稿模型、混合 Gated DeltaNet | `qwen3.8-27b-nvfp4.toml` | 提供服务；数据见上面的亮点 |
| Qwen3.8-Flash-Next | IQ3_S 混合专家模型，专家放在 RAM | `flash.toml` | 提供服务；组合执行路径仍在开发中 |
| Qwen4-35B-A3B（不含 MTP） | IQ4_XS GGUF，分两个分片 | `flash.toml` 架构 | 用 `tools/qwen4_image.py` 组装（默认四个并发槽位，`--batch 4`）。已在一块 RTX 5090（32 GB）上实际验证，全部专家常驻 VRAM（64/64 个缓存块，剩余 VRAM 10.30 GiB）：能提供 OpenAI JSON 和 SSE 格式的 chat completions，并且与 Qwen3-0.6B 同时运行时通过 `tools/smoke_serve.py` 的全部 12 项检查。MTP 草稿模型不在 v1 的范围内 |

目录文件放在 `models/catalog/` 下。Qwen4-35B-A3B 的组装方式与其他模型不同，见 [Qwen4-35B-A3B Image](#qwen4-35b-a3b-image)。

## 快速开始

需要 Python 3.11+、准备好的权重和 Program，以及由固定版本构建产生的启动凭据（boot receipt）。工具链、固件、VFIO/KVM 和启动的初始准备见 [getting started](docs/getting-started.md) 和 [environment](docs/environment.md)。`./modelos build` 生成启动凭据；下面的打包步骤把模型 Image 组装到它的有序 `model_disks` 所指的位置。更新已有部署时，每个模型只保留一个 Image。

1. 打包准备好的模型输入（用 `pack --dry-run` 查看将要执行的命令）：

   ```sh
   python3 tools/pack_image.py pack --weights WEIGHTS_DIR --programs PROGRAMS_DIR \
     --numerical NUMERICAL.json --catalog models/catalog/qwen3-0.6b.toml --output IMAGE_DIR
   ```

2. 在前台用准备好的启动凭据提供服务：

   ```sh
   python3 tools/serve.py --port 8000 --watchdog
   ```

   不加 `--image` 时，它从配置好的构建目录（`paths.toml` 中的 `build`）读取 `build-done.json`；启动凭据决定启动盘、模型盘和内存。该命令等系统就绪后才开放 HTTP。`--dry-run` 打印执行计划；Ctrl-C 或 SIGTERM 会关闭服务，并把日志保留在输出中给出的证据目录里。如果虚拟机在就绪前退出，报错信息会包含它的返回码、启动日志路径和启动输出的最后 4 KiB。

3. 探测就绪状态，选一个已注册的模型，发送请求：

   ```sh
   export MODELOS_URL=http://127.0.0.1:8000
   curl -fsS "$MODELOS_URL/healthz"
   curl -fsS "$MODELOS_URL/readyz"
   curl -fsS "$MODELOS_URL/v1/models"
   export MODEL=Qwen3-0.6B  # 换成 /v1/models 返回的某个 id
   curl -fsS "$MODELOS_URL/v1/models/$MODEL"
   curl -fsSN "$MODELOS_URL/v1/chat/completions" -H 'Content-Type: application/json' \
     -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}],\"max_completion_tokens\":16,\"temperature\":0,\"stream\":true}"
   curl -fsS "$MODELOS_URL/metrics"
   ```

4. 用一条只依赖标准库的命令检查正在运行的服务端点：

   ```sh
   python3 tools/smoke_serve.py "$MODELOS_URL" --model "$MODEL"
   ```

   这条命令检查健康状态、就绪状态、模型发现、指标、JSON 和 SSE 应答、停止处理、并发请求，以及客户端断开后的恢复。它输出一份 JSON 报告，失败时以非零状态退出。不需要任何基准测试数据；超时设置和应答检查见 [smoke verification](tools/README.md#serving-smoke-verification)。

5. 可选：监控服务端点。`tools/serve.py` 加上 `--watchdog` 时会自动启动监控；单独运行时，它探测 `/healthz` 和 `/readyz`，连续失败后保留证据，并且只执行你指定的恢复命令：

   ```sh
   python3 tools/watchdog.py "$MODELOS_URL" --interval 5 --failures 3 \
     --restart-command "RESTART_COMMAND ARGS"
   ```

   用 `--dry-run` 只探测并记录证据，不执行恢复。

长期部署（硬件要求、systemd unit、Prometheus）见 [production serving](docs/getting-started.md#production-serving)。

Completions 默认返回 JSON；`stream: true` 时返回以 `[DONE]` 结尾的 SSE。Chat 支持关闭思考模式的 Qwen ChatML 文本消息。引擎使用贪心解码（`temperature: 0`、`top_p: 1`）；工具调用、结构化输出和其他采样参数值返回 400。未知模型返回 404，准入容量用尽返回 429，模型不可用返回 503。在有已注册的 Instance 进入 Ready 状态之前，`/readyz` 返回 503。支持的参数和保留的 `/generate` API 见 [server API](os/server/README.md)，打包和 watchdog 凭据见 [operating tools](tools/README.md)。本地库检查用 `./modelos test unit`。

在普通 Linux/CUDA 上运行同一个 Image：`eval/linux_image.py` 在装有厂商 CUDA 驱动的普通 Linux 上运行 ModelOS 的模型 Image，通过 `linux-image` 示例的共享库（`tools/linux_image.rs`，由 `models/Cargo.toml` 构建）使用生产环境的 Rust 模型和组合器。基准测试套件把它作为 RQ5 的普通 Linux 对照组运行（`eval/bench/suite.py`）：一个虚拟机内的 worker，`linux_image.py worker INPUTS OUTPUT`，从 `/dev/vda` 读取 Image。它不需要 GSP-RM 客户端，也不需要启动运行 ModelOS 的虚拟机，只需要一台带 CUDA GPU 的 Linux 机器，以及放在块设备上的 Image。限制：请求一次只处理一个（`models/src/linux.rs` 中的 `bounds.max_batch = 1`），而且它是用于对比的对照路径，不是 ModelOS 的服务路径。

### Qwen4-35B-A3B Image

Flash 系列的 GGUF 模型不用 `pack_image.py` 打包。不含 MTP 的 Qwen4-35B-A3B，其模型分块盘和服务凭据从一块 ext4 打包盘组装出来，这块盘上放着两个 GGUF 分片和一个 tokenizer 目录：

```sh
python3 tools/qwen4_image.py --pack SOURCE_PACK.raw --tokenizer TOKENIZER_DIR \
  --gguf gguf/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --gguf gguf/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  --boot-disk BOOT.raw --output NEW_DIR
python3 tools/serve.py --image NEW_DIR/image.json --profile offload --port 8000 --watchdog
```

`--gguf` 的路径是打包盘内部的路径，按分片顺序给出；`NEW_DIR` 必须是不存在的目录。`--batch` 设置并发槽位数（默认 4，范围 `1..=8`）。这一步会自己生成 BF16 稠密权重，编译 sm_120 的 decode、prefill、QSA 和 router kernel（`tools/qwen4_kernels.py`），并生成 GGUF 目录文件（`tools/gguf_catalog.py`）；各工具的说明见 [operating tools](tools/README.md)。之后完全按照上面的步骤提供服务并做冒烟测试。

## 状态

- **推理：** 上面列出的每个模型都能完整处理 HTTP/SSE 请求，可以单独运行，也可以在一块 GPU 上同时运行。
- **训练：** 所需的对象已经就位：可训练的 adapter、它们的 Adam 动量和只在一个 Step 内存在的梯度，与推理服务共用 Step 和设备接口（[`os/engine/training.rs`](os/engine/training.rs)）；前向和反向的 Step 还在开发中。
- **机器：** 上面的数据是把 ModelOS 作为 KVM 虚拟机的操作系统运行得到的，该虚拟机通过 VFIO 独占 RTX 5090；镜像里也带有在物理机上用的 UEFI 启动路径。
- **运行时修改：** 已合入 main 的有：磁盘、网络和 Instance 设置的统一 API（#265）。审核中的有：调度器和内存设置（#269、#271），Unit 和可撤销的试验（#273），以及在运行中替换整个操作系统镜像（#270、#272），并能回滚到旧镜像（#270）。直通了 GPU 的虚拟机也允许替换镜像；如果在这种虚拟机里替换失败，机器会重启进入已安装的镜像，因为 QEMU 无法保存 GPU 的状态。镜像替换是在不带 GPU 的 KVM 虚拟机里测试的，还没有在真实的 GPU 上运行过。
- **在 Qwen3-8B 上与 llama.cpp 对比：** 16 个并发请求时吞吐量是 llama.cpp 的 1.19 倍（每秒 1,118 对 936 个 token）；单个请求时 llama.cpp 的速度是 ModelOS 的 1.13 倍（每秒 98.5 对 87.0 个 token），首 token 也更早出现。
- **下一步：** 降低单个请求的延迟，完成 Flash 的组合执行路径，并通过同一个计算图组合器支持更多模型。

## 仓库结构

- `os/` 运行时：引擎、服务器、平台、镜像、内存、设备
- `models/` 模型适配代码（`src/`），以及 Image 构建工具和目录文件
- `kernel/`、`kernels/` 源码版本锁定、配置和 GPU 程序录制
- `eval/`、`bench/` 虚拟机内测试框架、基线和基准测试场景
- `tests/`、`tools/` 集成测试、构建和凭据工具
- `docs/` 设计、工程、指南和报告；`results/` 测量结果

建议先读 [design](docs/design.md)，再读 [engineering](docs/engineering.md)。欢迎通过 issue 和 pull request 参与贡献，见 [CONTRIBUTING](CONTRIBUTING.md)。

## 许可证

MIT（[LICENSE](LICENSE)），GPL 和第三方例外见 [NOTICE](NOTICE)。
