# 6.3 实验复核与数据

学习起点 `aea392a`，验收证据快照 `e02c75b`。两个分支的复核目录使用同一组数据，学习分支只追加记录与复核说明。

| 节 | 课程实验 | 实际实验 | 结果 | 判定 |
|---|---|---|---|---|
| 6.3 | DP 负载均衡器 | `dp_balance` + `dp_balance_live` | 静态配额 3.7%；动态 p99 降 11–12% | 覆盖 |

A100 已测实际批量解码（每副本峰值 8 条）和按预留 KV 页数与并发联合派发。完成延迟 p99 下降，逐 token 一致性未通过。生产尾延迟需要实际负载与拓扑。

`results.tar.gz` 保存该节已入库的逐项数据与历史服务器原始包。附加服务器包在同一目录列出。`MANIFEST.json` 记录每个归档成员的 SHA-256 与来源快照。

```sh
sha256sum -c SHA256SUMS
tar -xzf results.tar.gz
```

`a100-6.3-batched-routing.tar.gz` 保存两次批量路由实验的完整数据、日志与复跑入口。

`a100-6.3-trace-control.tar.gz` 包含实时调度记录、跨卡重放输出和单卡 prefill 对照。固定调度的 140 条续写逐 token 一致。新增 12 个策略分叉 pair 的完整 cohort 复跑，24 次逐 token 重现原输出；同 rank 控制显示 request 7 在首 token、request 13/17 在 token 索引 3 分叉。
