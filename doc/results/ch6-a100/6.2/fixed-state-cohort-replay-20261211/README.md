# 6.2 A100 固定状态 cohort 重放

- 日期：2026-12-11（Asia/Shanghai）
- 硬件：NVIDIA A100-SXM4-80GB，GPU 1，driver 550.144.03
- 模型：DeepSeek-V2-Lite；BF16；greedy；32 个请求；每个输出 12 token
- 进程退出码：0
- 逐请求 prefill KV 哈希、cohort 定义、输出及对照结果保存在[第 6 章归档](../../../archives/README.md)中，与本目录相同的相对路径。
- 四种重放方式（前后各一次单请求、相邻 8 请求分组、交错分组）均与归档串行输出 32/32 一致；均与归档并发输出 29/32 一致。重放内部没有差异。
- 本实验未复现在线并发分叉。结果说明固定状态下这些 cohort 划分不足以解释归档分叉；线上逐步成员/顺序和状态生命周期仍未闭环。

`epd_decode_isolation.py` 是运行脚本。`SHA256SUMS` 覆盖脚本、两份归档 burst 输入和被测 `pd_state.py`。这是固定状态诊断，不是完整在线 E/P/D 服务验收。
