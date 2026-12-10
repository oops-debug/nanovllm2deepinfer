# 5.5 服务器原始记录

来源为 A100 实验机上的 /local/liujiale/ch51-a100/。在当前目录用 `sha256sum -c SHA256SUMS` 核对下载。

- `results/hardware.csv`
- `results/topology.txt`
- `results/cp-attention/`
- `results/cp-attention/size-2/`
- `results/cp-attention/size-2/rank-1.json`
- `results/cp-attention/size-2/rank-0.json`
- `results/cp-attention/size-4/`
- `results/cp-attention/size-4/rank-1.json`
- `results/cp-attention/size-4/rank-3.json`
- `results/cp-attention/size-4/rank-0.json`
- `results/cp-attention/size-4/rank-2.json`
- `results/cp-attention/size-1/`
- `results/cp-attention/size-1/rank-0.json`
- `results/cp-attention/size-8/`
- `results/cp-attention/size-8/rank-1.json`
- `results/cp-attention/size-8/rank-5.json`
- `results/cp-attention/size-8/rank-3.json`
- `results/cp-attention/size-8/rank-0.json`
- `results/cp-attention/size-8/rank-4.json`
- `results/cp-attention/size-8/rank-7.json`
- `results/cp-attention/size-8/rank-2.json`
- `results/cp-attention/size-8/rank-6.json`
- `results/cp-attention.log`
- `run-ch55-cp.sh`

补测包 `a100-5.5-followup.tar.gz` 来自 `/local/liujiale/ch55-v2/`，包含 `results/size-*/` 的 30 份逐 rank JSON、运行日志与复跑脚本。

补测原始包 `a100-5.5-cp-repeat-20261210.tar.gz` 来自 `115.190.217.184`。归档成员与 SHA-256 见 [本节清单](../../../experiment-review/5.5/MANIFEST.json)。

补测原始包 `a100-5.5-cp64-repeat-20261210.tar.gz` 来自 `115.190.217.184`。归档成员与 SHA-256 见 [本节清单](../../../experiment-review/5.5/MANIFEST.json)。
