# 5.6 服务器原始记录

来源为 A100 实验机上的 /local/liujiale/ch51-a100/。在当前目录用 `sha256sum -c SHA256SUMS` 核对下载。

- `results/hardware.csv`
- `results/topology.txt`
- `results/pd-handoff/`
- `results/pd-handoff/prompt.json`
- `results/pd-handoff/completion.log`
- `results/pd-handoff/prompt.log`
- `results/pd-handoff/normal.log`
- `results/pd-handoff/completion.json`
- `results/pd-handoff/normal.json`
- `results/pd-handoff/status`
- `results/pd-handoff.log`
- `run-ch56-pd.sh`

补测包 `a100-5.6-followup.tar.gz`

- `results/`
- `results/1-normal.json`
- `results/run.log`
- `results/0-split.json`
- `results/0-normal.json`
- `results/first-token.log`
- `results/first-token.json`
- `results/1-split.json`
- `read-ahead/`
- `read-ahead/1-normal.json`
- `read-ahead/run.log`
- `read-ahead/0-split.json`
- `read-ahead/0-normal.json`
- `read-ahead/1-split.json`

补测原始包 `a100-5.6-shape-20261210.tar.gz` 来自 `115.190.217.184`。归档成员与 SHA-256 见 [本节清单](../../../experiment-review/5.6/MANIFEST.json)。

补测原始包 `a100-5.6-overlap-20261210.tar.gz` 来自 `115.190.179.234`。归档成员与 SHA-256 见 [本节清单](../../../experiment-review/5.6/MANIFEST.json)。

补测原始包 `a100-5.6-layer-window-overlap-20261210.tar.gz` 来自 `115.190.179.234`。归档成员与 SHA-256 见 [本节清单](../../../experiment-review/5.6/MANIFEST.json)。

补测包 [`a100-5.6-imported-continuation-20261210.tar.gz`](a100-5.6-imported-continuation-20261210.tar.gz) 来自同一节点，含逐轮 token、复制后导入结果、GPU trace、硬件拓扑、日志、探针及启动脚本，不含权重或 KV 张量。成员哈希见同一清单。
