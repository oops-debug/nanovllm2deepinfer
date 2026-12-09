# 2.8 A100 服务器实验记录

归档对应 `validation/2.8` 的验证快照 `258df98`，收录 94 个文件。

```sh
sha256sum -c SHA256SUMS
tar -xzf a100-2.8-server-records.tar.gz
```

- `a100-later/` 下的相对路径来自服务器的 `/local/liujiale`。

## 文件清单

- `a100-later/ch28-233e2f7-dJDL90/online.log`
- `a100-later/ch28-6dae592/results/adaptive-cached.json`
- `a100-later/ch28-6dae592/results/adaptive-cached.log`
- `a100-later/ch28-6dae592/results/adaptive-cold.json`
- `a100-later/ch28-6dae592/results/adaptive-cold.log`
- `a100-later/ch28-6dae592/results/adaptive-n1.json`
- `a100-later/ch28-6dae592/results/adaptive-n1.log`
- `a100-later/ch28-6dae592/results/adaptive-n128.json`
- `a100-later/ch28-6dae592/results/adaptive-n128.log`
- `a100-later/ch28-6dae592/results/adaptive-n16.json`
- `a100-later/ch28-6dae592/results/adaptive-n16.log`
- `a100-later/ch28-6dae592/results/adaptive-n256.json`
- `a100-later/ch28-6dae592/results/adaptive-n256.log`
- `a100-later/ch28-6dae592/results/adaptive-n4.json`
- `a100-later/ch28-6dae592/results/adaptive-n4.log`
- `a100-later/ch28-6dae592/results/adaptive-n64.json`
- `a100-later/ch28-6dae592/results/adaptive-n64.log`
- `a100-later/ch28-6dae592/results/capped-greedy.json`
- `a100-later/ch28-6dae592/results/capped-n1.json`
- `a100-later/ch28-6dae592/results/capped-n1.log`
- `a100-later/ch28-6dae592/results/capped-n128.json`
- `a100-later/ch28-6dae592/results/capped-n128.log`
- `a100-later/ch28-6dae592/results/capped-n16.json`
- `a100-later/ch28-6dae592/results/capped-n16.log`
- `a100-later/ch28-6dae592/results/capped-n256.json`
- `a100-later/ch28-6dae592/results/capped-n256.log`
- `a100-later/ch28-6dae592/results/capped-n4.json`
- `a100-later/ch28-6dae592/results/capped-n4.log`
- `a100-later/ch28-6dae592/results/capped-n64.json`
- `a100-later/ch28-6dae592/results/capped-n64.log`
- `a100-later/ch28-6dae592/results/curve-cache.json`
- `a100-later/ch28-6dae592/results/draft-n1.json`
- `a100-later/ch28-6dae592/results/draft-n1.log`
- `a100-later/ch28-6dae592/results/draft-n128.json`
- `a100-later/ch28-6dae592/results/draft-n128.log`
- `a100-later/ch28-6dae592/results/draft-n16.json`
- `a100-later/ch28-6dae592/results/draft-n16.log`
- `a100-later/ch28-6dae592/results/draft-n256.json`
- `a100-later/ch28-6dae592/results/draft-n256.log`
- `a100-later/ch28-6dae592/results/draft-n4.json`
- `a100-later/ch28-6dae592/results/draft-n4.log`
- `a100-later/ch28-6dae592/results/draft-n64.json`
- `a100-later/ch28-6dae592/results/draft-n64.log`
- `a100-later/ch28-6dae592/results/draft-smoke.log`
- `a100-later/ch28-6dae592/results/ordinary-n1.json`
- `a100-later/ch28-6dae592/results/ordinary-n1.log`
- `a100-later/ch28-6dae592/results/ordinary-n128.json`
- `a100-later/ch28-6dae592/results/ordinary-n128.log`
- `a100-later/ch28-6dae592/results/ordinary-n16.json`
- `a100-later/ch28-6dae592/results/ordinary-n16.log`
- `a100-later/ch28-6dae592/results/ordinary-n256.json`
- `a100-later/ch28-6dae592/results/ordinary-n256.log`
- `a100-later/ch28-6dae592/results/ordinary-n4.json`
- `a100-later/ch28-6dae592/results/ordinary-n4.log`
- `a100-later/ch28-6dae592/results/ordinary-n64.json`
- `a100-later/ch28-6dae592/results/ordinary-n64.log`
- `a100-later/ch28-6dae592/results/pytest-29.log`
- `a100-later/ch28-6dae592/results/pytest.log`
- `a100-later/ch28-6dae592/results/sampler-replay.json`
- `a100-later/ch28-6dae592/results/smoke-draft.json`
- `a100-later/ch28-6dae592/results/smoke-draft.log`
- `a100-later/ch28-6dae592/results/smoke-ordinary.json`
- `a100-later/ch28-6dae592/results/smoke-ordinary.log`
- `a100-later/ch28-baseline-mDXGnO/n1.json`
- `a100-later/ch28-baseline-mDXGnO/n1.jsonl`
- `a100-later/ch28-baseline-mDXGnO/n1.log`
- `a100-later/ch28-baseline-mDXGnO/n16.json`
- `a100-later/ch28-baseline-mDXGnO/n16.jsonl`
- `a100-later/ch28-baseline-mDXGnO/n16.log`
- `a100-later/ch28-baseline-mDXGnO/n256.json`
- `a100-later/ch28-baseline-mDXGnO/n256.jsonl`
- `a100-later/ch28-baseline-mDXGnO/n256.log`
- `a100-later/ch28-baseline-mDXGnO/n4.json`
- `a100-later/ch28-baseline-mDXGnO/n4.jsonl`
- `a100-later/ch28-baseline-mDXGnO/n4.log`
- `a100-later/ch28-baseline-mDXGnO/n64.json`
- `a100-later/ch28-baseline-mDXGnO/n64.jsonl`
- `a100-later/ch28-baseline-mDXGnO/n64.log`
- `a100-later/ch28-fixed-batch-xtwtAU/n1.json`
- `a100-later/ch28-fixed-batch-xtwtAU/n1.jsonl`
- `a100-later/ch28-fixed-batch-xtwtAU/n1.log`
- `a100-later/ch28-fixed-batch-xtwtAU/n16.json`
- `a100-later/ch28-fixed-batch-xtwtAU/n16.jsonl`
- `a100-later/ch28-fixed-batch-xtwtAU/n16.log`
- `a100-later/ch28-fixed-batch-xtwtAU/n256.json`
- `a100-later/ch28-fixed-batch-xtwtAU/n256.jsonl`
- `a100-later/ch28-fixed-batch-xtwtAU/n256.log`
- `a100-later/ch28-fixed-batch-xtwtAU/n4.json`
- `a100-later/ch28-fixed-batch-xtwtAU/n4.jsonl`
- `a100-later/ch28-fixed-batch-xtwtAU/n4.log`
- `a100-later/ch28-fixed-batch-xtwtAU/n64.json`
- `a100-later/ch28-fixed-batch-xtwtAU/n64.jsonl`
- `a100-later/ch28-fixed-batch-xtwtAU/n64.log`
- `a100-later/ch28-online-e747a63-XGZpm4/smoke.json`
