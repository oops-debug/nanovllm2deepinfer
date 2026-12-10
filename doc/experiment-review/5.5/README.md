# 5.5 实验复核与数据

学习起点 `31caef0`，验收证据快照 `ce0d5fb`。两个分支的复核目录使用同一组数据，学习分支只追加记录与复核说明。

| 节 | 课程实验 | 实际实验 | 结果 | 判定 |
|---|---|---|---|---|
| 5.5 | 64K TTFT、连续生成、YoCo 与 CP | 1/2/4/8 卡 prefill，1/8 卡 64K 续写，双卡 YoCo 张量边界 | 64K prefill 7.41×。本轮 1/8 卡 8 token 一致，7 步 decode 为 425/417 ms | 单次时间不能证明吞吐等价。引擎 follower 与真实 V4.1 YoCo 接入待实现。BucketBuffer 原生路径需 Hopper+ |

另补两组 16K 输入，各做三轮 CP=1/4 对照，30 份逐 rank 续写一致。decode 中位数四卡增加 3.09–5.39%。64K 重复计时和引擎 follower 仍待完成。原生 BucketBuffer 需 H100 或更新。固定 FlashMLA 需 Blackwell SM100/103。

`results.tar.gz` 保存该节已入库的逐项数据与历史服务器原始包。附加服务器包在同一目录列出。`MANIFEST.json` 记录每个归档成员的 SHA-256 与来源快照。

```sh
sha256sum -c SHA256SUMS
tar -xzf results.tar.gz
```
