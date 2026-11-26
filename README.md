# Hy4-Flash · RTX PRO 6000 Blackwell 开箱部署包

单卡 [NVIDIA RTX PRO 6000](https://www.nvidia.com/en-us/products/workstations/rtx-pro-6000/) Blackwell（sm_120，96 GB）上的 Hy4-Flash 生产部署工具包：41 层自研量化 NVFP4 MoE 专家全常驻显存 + FP8 trunk + FP16 KV，Engram 表放在 `/dev/shm`（不要走 SSD mmap）。推理引擎是已验证的 Basalt 合并二进制（`P1 + P5 + P6`）。

本仓库提供 **运行时脚本、预编译引擎（Release 资产）、评测摘要与图**。**不含** 86 GB 权重大文件——权重将另行发布到 ModelScope 与 Hugging Face（见下方占位链接）。

- 仓库：https://github.com/MerkyorLynn/hy4-flash-blackwell-deploy
- 预编译引擎：[Release v1.0.0](https://github.com/MerkyorLynn/hy4-flash-blackwell-deploy/releases/tag/v1.0.0)（`basalt`，SHA256 `a687714e858a428794d38fa02e26c41461eacc32ab433575d1e2119dd4274f59`）
- 权重：
  - ModelScope：（待发布，链接稍后更新）
  - Hugging Face：（待发布，链接稍后更新）
- 社区参考 pack（tokenizer / Engram / 非专家段）：[`jesdga/Hy4-flash-Basalt`](https://huggingface.co/jesdga/Hy4-flash-Basalt)
- 基座模型许可沿用 [`tencent/Hy4-flash`](https://huggingface.co/tencent/Hy4-flash)（`license: other`）。本仓库引擎与脚本派生自 [Basalt v0.5.7](https://github.com/jesdga95/basalt)（MIT）。

![全链路吞吐演进：社区约 50 tok/s 到单流 107、八并发 296 tok/s](eval/charts/fig1_throughput_evolution.png)

## 三步上手

**1. 硬件、依赖，以及预编译引擎**

- GPU：RTX PRO 6000 Blackwell，约 96 GB 显存
- 主机内存：`/dev/shm` 可用空间 **≥ 72 GiB**（Engram 约 59 GiB，必须 RAM 常驻）
- CUDA **13.1** 运行时（`libcudart` / `libcublas`），Python 3.11+

```bash
git clone https://github.com/MerkyorLynn/hy4-flash-blackwell-deploy.git
cd hy4-flash-blackwell-deploy
pip install -r engine/requirements.txt
./start.sh fetch-bin    # 从 Release v1.0.0 下载 basalt 并校验 SHA256
```

也可按 [`engine/patches/README.md`](engine/patches/README.md) 从 Basalt v0.5.7 自行编译，产物 SHA256 必须与上面一致。

**2. 准备权重与参考 pack**

等 ModelScope / Hugging Face 权重仓库发布后，将 `fp8-trunk/trunk.fp8` 与 `moe-experts/layer-01`…`layer-41` 放到 `model/`（校验 `model/SHA256SUMS`）。然后稀疏下载社区参考 pack（跳过官方 experts 段，约 70 GiB 有效数据；不要对稀疏文件比对整包 SHA256）：

```bash
./start.sh fetch-pack
```

**3. 启动**

```bash
./start.sh c1-spec    # 交互：单流 --spec 3，约 105 tok/s
# ./start.sh c8       # 批量 / 评测：八并发 --spec 0，约 286–296 tok/s
# ./start.sh c1       # 单流关闭投机
# ./start.sh check    # 只做环境与文件预检
```

`start.sh` 会：检查 GPU / 显存 / `/dev/shm`、必要时拉取并校验引擎 SHA256、按**实际模型目录**生成 `model/own-experts.manifest`、设置 `HY4_EXPERT_LAYER_FILES`、清除 `HY4_VERIFY_EXPERT_LOAD`、把 pack 稀疏拷到 `/dev/shm/hy4`，并挂上 FP8 trunk sidecar。

默认监听 `http://127.0.0.1:8080/v1`（OpenAI 兼容）。客户端采样必须用：

```json
{ "temperature": 1.0, "reasoning_effort": "max" }
```

`xhigh` 会映射为 `max`。不要用 `temperature=0` 跑长思考，容易乱码或复读。

## 推荐模式

| 预设 | 命令 | 适用 | 实测（墙钟 / F2L tok/s） |
| --- | --- | --- | --- |
| 交互 | `./start.sh c1-spec`（`--spec 3`） | 单人对话、本地助手 | C1：104.95 / 105.28（接受率约 49%） |
| 极致单流 | `./start.sh c1-spec --spec 7` | 再挤一点延迟 | C1：106.77 / **107.11** |
| 批量 / 评测 | `./start.sh c8`（`--spec 0`） | 吞吐、基准、数据合成 | C8 扫参：285.15 / 288.18；无投机矩阵峰值 **286.39–295.59** |

C4 / C8 再开投机反而掉速，且多占约 1 GB 显存，不要在批量模式开 `--spec`。

![投机解码扫参：C1 正向，C4/C8 倒挂](eval/charts/fig3_spec_decoding_sweep.png)

## 已验证成绩（2026-11-26，同一 MERGED 二进制）

引擎 SHA256：`a687714e858a428794d38fa02e26c41461eacc32ab433575d1e2119dd4274f59`。开关见 `engine/flags.sh`。采样：`temperature=1.0`，`reasoning_effort=max`。上下文槽位 73,728 token。

**吞吐（`--spec 0`，F2L tok/s）**

| 并发 | MERGED | 对照 `c1c8` |
| ---: | --- | --- |
| C1 | **91.51–94.87** | 86.42–89.62 |
| C4 | **215.37–219.32** | 213.47–213.65 |
| C8 | **286.39–295.59** | 283.35–285.71 |

**精度**

| 项目 | 条件 | 结果 |
| --- | --- | --- |
| 单元对齐 / greedy / 端到端文本 | 门禁 | 164 项、16,384/16,384、32/32 全部通过 |
| GPQA 40 题回归 | 同题固定集 | **38/40（95.0%）**，0 截断 / 0 空答；墙钟 893.96 s，较优化前 1,214.6 s **快 33.9%** |
| GPQA 全量 | C8 / 72K / max | **178/198（89.9%）** |
| MMLU-Pro | C8 / 72K / max | **470/500（94.0%）** |
| LiveCodeBench | C8 / 72K / max | **88/100**（仅 1 例截断） |

![72K 全量精度与 GPQA 40 题墙钟提速 33.9%](eval/charts/fig4_quality_and_wallclock.png)

![96 GB 显存布局与 Whole-Graph nsys 平均空泡 0.327 ms](eval/charts/fig2_vram_and_nsys_headroom.png)

更完整的扫参表与说明见 [`eval/SUMMARY.md`](eval/SUMMARY.md)。

## 目录

```
README.md          本说明（GitHub 渲染含图）
start.sh           一键启动 / 拉取引擎与参考 pack
LICENSE            本仓库脚本与引擎补丁：MIT
THIRD_PARTY_LICENSES
engine/            flags、serve、model_file / tokenizer、复现补丁
                   预编译 basalt 见 Release v1.0.0，不在 git 中
eval/              评测摘要与图
model/             校验和、参考 pack 元数据、专家清单模板（无权重文件）
```

## 排障

- **缺少 `engine/bin/basalt`**：先跑 `./start.sh fetch-bin`，或从 [Release v1.0.0](https://github.com/MerkyorLynn/hy4-flash-blackwell-deploy/releases/tag/v1.0.0) 下载并校验 SHA256。
- **漏了专家清单**：必须由 `start.sh` 写出 `HY4_EXPERT_LAYER_FILES` 指向的 `own-experts.manifest`。不要手写旧的绝对路径，也不要设置 `HY4_VERIFY_EXPERT_LOAD`。
- **Engram 在 SSD 上**：吞吐会从 C1/C8 约 81–83 / 236 tok/s 掉到约 25 / 38 tok/s。pack 必须稀疏拷到 `/dev/shm`。
- **`model_file` / `tokenizer` 找不到**：工作目录必须是 `engine/`（脚本已处理），且 `engine/tools/` 在 `PYTHONPATH`。
- **二进制校验失败**：不要混用中间实验文件；只要 SHA256 为 `a687714e…4274f59` 的合并版。
- **长思考乱码 / 死循环**：把采样改回 `temperature=1.0`、`reasoning_effort=max`。
- **显存**：C8 无投机约 94.9 GB，C1 `--spec 3` 约 89.8 GB。72K × 8 槽是紧的。

服务启动参数（由 `start.sh` 给出，不必手敲）：

```text
basalt serve <pack> --python <python> --host 127.0.0.1 --port 8080
  --parallel C --max-context C*73728 --kv fp16 --diag-rows 256
  --spec K --vision off --resident-budget-gib 2
```
