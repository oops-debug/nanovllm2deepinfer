# 5.2 实验复核与数据

学习起点 `c32d49e`，验收证据快照 `fba62f8`。两个分支的复核目录使用同一组数据，学习分支只追加记录与复核说明。

| 节 | 课程实验 | 实际实验 | 结果 | 判定 |
|---|---|---|---|---|
| 5.2 | Nsight 里 DeepEP dispatch / GEMM / combine 重叠 | 两卡 NCCL 基线；DeepEP 需 Hopper | 8 次 SendRecv 8.278 ms、grouped 1.327 ms；无重叠数据 | **未覆盖**，硬件受限 |

固定 DeepEP 原生路径需 Hopper 或更新。按课程组合租 8×H100，并预留原生集成时间。

`results.tar.gz` 保存该节已入库的逐项数据与历史服务器原始包。附加服务器包在同一目录列出。`MANIFEST.json` 记录每个归档成员的 SHA-256 与来源快照。

```sh
sha256sum -c SHA256SUMS
tar -xzf results.tar.gz
```
