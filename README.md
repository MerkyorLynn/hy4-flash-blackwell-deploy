# Hy4-Flash（NVFP4 + FP8 混合精度）

[中文](#中文) | [English](#english)

<a id="中文"></a>

单卡 **NVIDIA RTX PRO 6000 Blackwell（96 GB，`sm_120`，1.792 TB/s GDDR7）** 上的 Hy4-Flash 开箱即用生产部署方案：41 层自研量化 NVFP4 MoE 专家全常驻显存 + FP8 主干 + FP16 KV，Engram 表常驻 `/dev/shm`（不走 SSD mmap）。推理引擎采用已验证的 Basalt 合并版二进制（`MERGED = P1 + P5 + P6`）。

- **Hugging Face**：[nerkyor/Hy4-Flash-NVFP4-FP8](https://huggingface.co/nerkyor/Hy4-Flash-NVFP4-FP8)
- **ModelScope（魔搭社区）**：[Merkyor/Hy4-Flash-NVFP4-FP8](https://www.modelscope.cn/models/Merkyor/Hy4-Flash-NVFP4-FP8)
- **GitHub 部署脚本与评测图**：[MerkyorLynn/hy4-flash-blackwell-deploy](https://github.com/MerkyorLynn/hy4-flash-blackwell-deploy)
- **预编译引擎 Release**：[v1.0.0](https://github.com/MerkyorLynn/hy4-flash-blackwell-deploy/releases/tag/v1.0.0)（`basalt`，80.17 MiB，SHA256 `a687714e858a428794d38fa02e26c41461eacc32ab433575d1e2119dd4274f59`）
- **社区参考 pack（tokenizer / Engram / 非专家段）**：[`jesdga/Hy4-flash-Basalt`](https://huggingface.co/jesdga/Hy4-flash-Basalt)
- **许可说明**：基座模型许可沿用 [`tencent/Hy4-flash`](https://huggingface.co/tencent/Hy4-flash)（`license: other`）；推理引擎与启动脚本派生自 [Basalt v0.5.7](https://github.com/jesdga95/basalt)（MIT）。

![全链路吞吐演进：从社区约 50 tok/s 到单流 107、八并发 296 tok/s](eval/charts/fig1_throughput_evolution.png)

## 三步上手

### 1. 硬件要求与下载

- **GPU**：RTX PRO 6000 Blackwell（96 GB 显存）
- **主机内存**：`/dev/shm` 可用空间 **≥ 72 GiB**（Engram 约 59 GiB，必须 RAM 常驻）
- **软件环境**：CUDA **13.1** 运行时（`libcudart` / `libcublas`），Python 3.11+

```bash
# Hugging Face 下载
hf download nerkyor/Hy4-Flash-NVFP4-FP8 --local-dir ./Hy4-Flash-NVFP4-FP8
# 或 ModelScope 国内高速下载
# modelscope download --model Merkyor/Hy4-Flash-NVFP4-FP8 --local_dir ./Hy4-Flash-NVFP4-FP8

cd Hy4-Flash-NVFP4-FP8
pip install -r engine/requirements.txt
# 若从 GitHub 克隆不含二进制，可执行：./start.sh fetch-bin
```

也可按 [`engine/patches/README.md`](engine/patches/README.md) 从 Basalt v0.5.7 源码自行编译，产物 SHA256 应与上方一致。

### 2. 稀疏下载社区参考 pack

本仓已包含 `model/fp8-trunk/trunk.fp8` 与 41 层 NVFP4 专家（可通过 `model/SHA256SUMS` 校验）。接着稀疏下载社区参考 pack（自动跳过官方 experts 段，约 70 GiB 有效数据）：

```bash
./start.sh fetch-pack
```

### 3. 一键启动

```bash
./start.sh c1-spec    # 单人交互：单流 --spec 3，约 105 tok/s（甜点位）
# ./start.sh c8       # 批量并发 / 评测：八并发 --spec 0，约 286–296 tok/s
# ./start.sh c1       # 单流关闭投机
# ./start.sh check    # 仅做环境与文件预检
```

`start.sh` 会自动检查 GPU / 显存 / `/dev/shm`、校验引擎 SHA256、按当前目录生成 `model/own-experts.manifest` 绝对路径、设置 `HY4_EXPERT_LAYER_FILES`、清除 `HY4_VERIFY_EXPERT_LOAD`、将参考 pack 稀疏拷贝至 `/dev/shm/hy4` 并挂载 FP8 trunk sidecar。

默认监听 `http://127.0.0.1:8080/v1`（OpenAI 兼容接口）。客户端推荐采样参数：

```json
{ "temperature": 1.0, "reasoning_effort": "max" }
```

`xhigh` 会自动映射为 `max`。**切勿使用 `temperature=0` 跑长思考**，容易触发复读或乱码。

## 推荐运行模式

| 预设 | 命令 | 适用场景 | 实测吞吐（墙钟 / F2L tok/s） |
| --- | --- | --- | --- |
| 交互甜点 | `./start.sh c1-spec`（`--spec 3`） | 单人对话、本地代码助手 | C1：104.95 / 105.28（接受率 49.1%） |
| 极致单流 | `./start.sh c1-spec --spec 7` | 单流极限响应 | C1：106.77 / **107.11**（接受率 49.7%） |
| 批量 / 评测 | `./start.sh c8`（`--spec 0`） | 高并发吞吐、基准评测、数据合成 | C8 扫参：285.15 / 288.18；无投机矩阵峰值 **286.39–295.59** |

> C4 / C8 多并发开启投机反而掉速（约 184 / 272 tok/s）且多占 ~1 GB 显存，批量场景请始终保持 `--spec 0`。

![投机解码扫参：C1 正向，C4/C8 倒挂](eval/charts/fig3_spec_decoding_sweep.png)

## 已验证实测成绩（同一 `MERGED` 二进制）

- 引擎 SHA256：`a687714e858a428794d38fa02e26c41461eacc32ab433575d1e2119dd4274f59`，开关见 `engine/flags.sh`。
- 门禁验证：41 层 unit parity **164/164**、greedy top-1 **16,384/16,384**、端到端文本 **32/32** 全部 100% 通过。
- GPQA 40 题固定集回归：**38/40（95.0%）**，0 截断 / 0 空答；总墙钟 893.96 s，较优化前 1,214.6 s **提速 +33.9%**。

**72K 长上下文全量三套基准（C8 并发 / `max` 推理强度）**

| 基准 | 得分 | 截断 / 空答 | 思考长度 P50 / P70 / P90 (tokens) |
| --- | --- | --- | --- |
| **GPQA Diamond** | **178 / 198（89.9%）** | 0 / 0 | **3,075 / 5,456 / 12,571** |
| **MMLU-Pro** | **470 / 500（94.0%）** | 0 / 0 | **216 / 400 / 2,336** |
| **LiveCodeBench** | **88 / 100（88.0%）** | 1 / 0 | **3,838 / 7,526 / 14,562** |

相比 Coder390，Hy4-Flash 在保持同梯队高分的同时，最大优势之一就是整体思考更加克制精炼、单位有效回答的推理开销更低。

![72K 全量精度与 GPQA 40 题墙钟提速 33.9%](eval/charts/fig4_quality_and_wallclock.png)

![96 GB 显存布局与 Whole-Graph nsys 平均空泡 0.327 ms](eval/charts/fig2_vram_and_nsys_headroom.png)

完整扫参数据见 [`eval/SUMMARY.md`](eval/SUMMARY.md)。

## 仓库目录结构

```text
README.md              中英双语说明与模型卡
start.sh               一键启动 / 拉取二进制与参考 pack
LICENSE                引擎与脚本：MIT
THIRD_PARTY_LICENSES   第三方开源许可声明
model/                 FP8 主干、41 层 NVFP4 专家、SHA256SUMS 与参考 pack 元数据
engine/                Basalt 生产二进制、flags、serve、model_file / tokenizer 与采纳补丁
eval/                  评测汇总与 4 张高清实测图
```

## 常见排障

- **缺少 `engine/bin/basalt`**：运行 `./start.sh fetch-bin` 或从 [Release v1.0.0](https://github.com/MerkyorLynn/hy4-flash-blackwell-deploy/releases/tag/v1.0.0) 下载并校验 SHA256。
- **漏配专家清单**：请通过 `start.sh` 自动生成 `model/own-experts.manifest` 并导出 `HY4_EXPERT_LAYER_FILES`，切勿设置 `HY4_VERIFY_EXPERT_LOAD`。
- **Engram 误放 SSD**：吞吐会从 C1/C8 ~81–83 / 236 tok/s 暴跌至 ~25 / 38 tok/s，必须保证 `/dev/shm` 有 ≥ 72 GiB 可用空间。
- **长思考乱码 / 复读**：检查客户端采样参数是否为 `temperature=1.0`、`reasoning_effort=max`。

---

<a id="english"></a>

## English

Production-ready, out-of-the-box deployment of **Hy4-Flash (NVFP4 MoE experts + FP8 trunk + FP16 KV)** on a single **NVIDIA RTX PRO 6000 Blackwell (96 GB, `sm_120`, 1.792 TB/s GDDR7)**. All 41 custom-quantized NVFP4 MoE expert layers and the FP8 trunk stay resident in VRAM, while the Engram table is staged in `/dev/shm` (avoiding SSD mmap bottlenecks). Powered by the verified merged Basalt binary (`MERGED = P1 + P5 + P6`).

- **Hugging Face**: [nerkyor/Hy4-Flash-NVFP4-FP8](https://huggingface.co/nerkyor/Hy4-Flash-NVFP4-FP8)
- **ModelScope**: [Merkyor/Hy4-Flash-NVFP4-FP8](https://www.modelscope.cn/models/Merkyor/Hy4-Flash-NVFP4-FP8)
- **GitHub (Scripts, Patches & Charts)**: [MerkyorLynn/hy4-flash-blackwell-deploy](https://github.com/MerkyorLynn/hy4-flash-blackwell-deploy)
- **Prebuilt Engine Release**: [v1.0.0](https://github.com/MerkyorLynn/hy4-flash-blackwell-deploy/releases/tag/v1.0.0) (`basalt`, 80.17 MiB, SHA256 `a687714e858a428794d38fa02e26c41461eacc32ab433575d1e2119dd4274f59`)
- **Community Reference Pack (Tokenizer / Engram / Non-Expert Segments)**: [`jesdga/Hy4-flash-Basalt`](https://huggingface.co/jesdga/Hy4-flash-Basalt)
- **License**: Base model weights follow [`tencent/Hy4-flash`](https://huggingface.co/tencent/Hy4-flash) (`license: other`). Engine patches and launcher scripts derive from [Basalt v0.5.7](https://github.com/jesdga95/basalt) (MIT).

### Quick Start (3 Steps)

**1. Requirements & Download**
- **GPU**: NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM)
- **Host RAM**: **≥ 72 GiB** free in `/dev/shm` (Engram table is ~59 GiB and must stay in RAM)
- **Runtime**: CUDA **13.1** (`libcudart` / `libcublas`), Python 3.11+

```bash
# Download from Hugging Face
hf download nerkyor/Hy4-Flash-NVFP4-FP8 --local-dir ./Hy4-Flash-NVFP4-FP8
# Or from ModelScope
# modelscope download --model Merkyor/Hy4-Flash-NVFP4-FP8 --local_dir ./Hy4-Flash-NVFP4-FP8

cd Hy4-Flash-NVFP4-FP8
pip install -r engine/requirements.txt
# If cloning from GitHub without the binary: ./start.sh fetch-bin
```

**2. Sparse-Fetch Reference Pack**
```bash
./start.sh fetch-pack
```
*(Skips official expert segments; downloads ~70 GiB of non-expert/Engram data.)*

**3. Launch Server**
```bash
./start.sh c1-spec    # Interactive single-stream (--spec 3, ~105 tok/s)
# ./start.sh c8       # Batch / eval 8-way concurrency (--spec 0, ~286–296 tok/s)
# ./start.sh c1       # Single-stream without speculation
# ./start.sh check    # Preflight environment & checksum check only
```

Serves an OpenAI-compatible API on `http://127.0.0.1:8080/v1`. Recommended sampling parameters:
```json
{ "temperature": 1.0, "reasoning_effort": "max" }
```
*(Do not use `temperature=0` for long chain-of-thought reasoning; `xhigh` automatically maps to `max`.)*

### Recommended Presets & Throughput

| Preset | Command | Best For | Measured Throughput (Wall / F2L tok/s) |
| --- | --- | --- | --- |
| Interactive | `./start.sh c1-spec` (`--spec 3`) | Single-user chat / coding | C1: 104.95 / 105.28 (49.1% accept) |
| Max C1 | `./start.sh c1-spec --spec 7` | Peak single-stream speed | C1: 106.77 / **107.11** (49.7% accept) |
| Batch / Eval | `./start.sh c8` (`--spec 0`) | High-throughput batch / evals | C8 sweep: 285.15 / 288.18; matrix peak **286.39–295.59** |

> Speculative decoding hurts throughput at C4/C8 (~184 / 272 tok/s) and adds ~1 GB VRAM overhead; always use `--spec 0` for multi-concurrency workloads.

### Verified Accuracy & 72K Long-Context Benchmarks

- **Deterministic Gates**: 41-layer unit parity **164/164**, greedy top-1 **16,384/16,384**, E2E text **32/32** — 100% pass.
- **GPQA 40-Q Regression**: **38/40 (95.0%)**, 0 truncations / 0 empty; wall-clock 893.96 s (**+33.9% faster** than baseline 1,214.6 s).
- **Whole-Graph `nsys` Headroom**: 25.33 ms mean step, only **0.327 ms** true inter-step GPU gap (~98.7% GPU active).

| Benchmark (C8 / 72K / `max`) | Score | Trunc / Empty | Thinking Length P50 / P70 / P90 (tokens) |
| --- | --- | --- | --- |
| **GPQA Diamond** | **178 / 198 (89.9%)** | 0 / 0 | **3,075 / 5,456 / 12,571** |
| **MMLU-Pro** | **470 / 500 (94.0%)** | 0 / 0 | **216 / 400 / 2,336** |
| **LiveCodeBench** | **88 / 100 (88.0%)** | 1 / 0 | **3,838 / 7,526 / 14,562** |

Compared with Coder390, one of Hy4-Flash's biggest advantages is significantly more concise thinking while maintaining top-tier benchmark scores.

### Repository Layout

```text
README.md              Bilingual guide & model card
start.sh               One-command launcher / binary & pack fetcher
LICENSE                MIT (engine & scripts)
THIRD_PARTY_LICENSES   Third-party license notices
model/                 FP8 trunk, 41 NVFP4 expert layers, SHA256SUMS, pack metadata
engine/                Basalt binary, flags, serve/, tools/{model_file,tokenizer}.py, patches
eval/                  Benchmark summary & 4 high-res charts
```
