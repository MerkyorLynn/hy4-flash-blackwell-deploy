预编译 `basalt` 不在 git 里，从 GitHub Release [v1.0.0](https://github.com/MerkyorLynn/hy4-flash-blackwell-deploy/releases/tag/v1.0.0) 下载，或按 `engine/patches/README.md` 从源码编译。

```bash
# 在仓库根目录
./start.sh fetch-bin
```

校验 SHA256 必须为：

```
a687714e858a428794d38fa02e26c41461eacc32ab433575d1e2119dd4274f59
```

文件应放到 `engine/bin/basalt` 并设为可执行。`./start.sh` 在启动预检时若发现二进制缺失，也会自动拉取同一 Release。
