# 6.2 服务器原始记录

[固定 KV 的解码重放](a100-6.2-decode-isolation-20261211.tar.gz)：请求分组、逐请求输出、KV 摘要、运行脚本、首次失败日志、硬件拓扑与 SHA-256；不含模型权重或 KV 张量。

[单机 32 请求混合长度突发负载](a100-6.2-burst-20261210.tar.gz)：四轮逐请求、流式事件、批次、日志、硬件拓扑、启动脚本与 SHA-256。不含模型权重或 KV 张量。

来源为 A100 实验机上的 /local/liujiale/ch51-a100/。在当前目录用 `sha256sum -c SHA256SUMS` 核对下载。

- `results/hardware.csv`
- `results/topology.txt`
- `results/epd-service.json`
- `results/epd-service.log`

补测包 `a100-6.2-followup.tar.gz`

- `results/epd-concurrent.json`
- `results/epd-concurrent.log`

补测原始包 `a100-6.2-http-20261210.tar.gz` 来自 `115.190.179.234`。归档成员与 SHA-256 见 [本节清单](../../../experiment-review/6.2/MANIFEST.json)。

补测原始包 `a100-6.2-cross-host-20261210.tar.gz` 来自 `115.190.179.234+115.190.183.164`。归档成员与 SHA-256 见 [本节清单](../../../experiment-review/6.2/MANIFEST.json)。

补测原始包 `a100-6.2-cross-host-20261210.tar.gz` 来自 `115.190.179.234+115.190.183.164`。归档成员与 SHA-256 见 [本节清单](../../../experiment-review/6.2/MANIFEST.json)。
