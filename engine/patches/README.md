# 复现构建（可选）

开箱使用请直接跑仓库根目录的 `start.sh`，无需自行编译。

若要从源码重建本包中的二进制：

1. 取 Basalt v0.5.7（上游归档 SHA256 `6cbb5a96fee548dd6992be39b9bf70d4300d04668694a4954cbea71782df0b31`）
2. 按顺序打 `p5-tested.diff`、`p6-tested.diff`、`merged-tested.diff`（后者含 `session.cpp` 的手工冲突处理）
3. 用 CUDA 13.1.2、`CMAKE_CUDA_ARCHITECTURES=120a` 编译 `basalt`
4. 产物 SHA256 必须是 `a687714e858a428794d38fa02e26c41461eacc32ab433575d1e2119dd4274f59`

对应源码提交：`7b7256724b7fd3ba5ba9c5676913c94e9cf4ab53`。`P2` / `P3` / `P4` 补丁未进入最终候选，不在本目录。
