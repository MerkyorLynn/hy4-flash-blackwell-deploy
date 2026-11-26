# model/

本 GitHub 仓库**不含**权重大文件。权重将另行发布到 ModelScope 与 Hugging Face（链接待更新）：

- ModelScope：（待发布）
- Hugging Face：（待发布）

发布后，将下列文件放到本目录并校验 `SHA256SUMS`：

- `fp8-trunk/trunk.fp8`（5.16 GiB）与已附带的 `trunk.tsv`
- `moe-experts/layer-01.experts.nvfp4` … `layer-41.experts.nvfp4`（各 1.90 GiB）

然后用根目录的 `./start.sh fetch-pack` 稀疏下载社区参考 pack（`jesdga/Hy4-flash-Basalt` 的 `Hy4-flash-NVFP4.basalt`，跳过官方 experts 段，约 70 GiB 有效数据）。`start.sh` 会按本机绝对路径生成 `own-experts.manifest`，不要手写旧路径。

本目录已附带：`SHA256SUMS`、`reference-pack.json`、`trunk-sidecar.json`、各 manifest、以及 `own-experts.manifest.example`。
