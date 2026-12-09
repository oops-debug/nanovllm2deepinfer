# 2.12 A100 服务器实验记录

归档对应 `validation/2.12` 的验证快照 `958b560`，收录 77 个文件。

```sh
sha256sum -c SHA256SUMS
tar -xzf a100-2.12-server-records.tar.gz
```

- `a100-later/` 下的相对路径来自服务器的 `/local/liujiale`。

## 文件清单

- `a100-later/ch210-eafdfe7/results/replay-eager.json`
- `a100-later/ch210-eafdfe7/results/replay-eager.log`
- `a100-later/ch210-eafdfe7/results/replay-graph.json`
- `a100-later/ch210-eafdfe7/results/replay-graph.log`
- `a100-later/ch212-09a5fb9/results/causal-negative.log`
- `a100-later/ch212-09a5fb9/results/eager.json`
- `a100-later/ch212-09a5fb9/results/eager.log`
- `a100-later/ch212-09a5fb9/results/exact-eager.json`
- `a100-later/ch212-09a5fb9/results/exact-eager.log`
- `a100-later/ch212-09a5fb9/results/exact-graph.json`
- `a100-later/ch212-09a5fb9/results/exact-graph.log`
- `a100-later/ch212-09a5fb9/results/final-merged-pytest.log`
- `a100-later/ch212-09a5fb9/results/final-pytest-86717a3.log`
- `a100-later/ch212-09a5fb9/results/final-pytest-a0fa3d3.log`
- `a100-later/ch212-09a5fb9/results/final-pytest.log`
- `a100-later/ch212-09a5fb9/results/fixed-draft-1.json`
- `a100-later/ch212-09a5fb9/results/fixed-draft-64.json`
- `a100-later/ch212-09a5fb9/results/fixed-ordinary-1.json`
- `a100-later/ch212-09a5fb9/results/fixed-ordinary-64.json`
- `a100-later/ch212-09a5fb9/results/generated-eager.log`
- `a100-later/ch212-09a5fb9/results/generated-graph.log`
- `a100-later/ch212-09a5fb9/results/golden.json`
- `a100-later/ch212-09a5fb9/results/graph.json`
- `a100-later/ch212-09a5fb9/results/graph.log`
- `a100-later/ch212-09a5fb9/results/off-golden.log`
- `a100-later/ch212-09a5fb9/results/perf-false-oCypxj/report.json`
- `a100-later/ch212-09a5fb9/results/perf-false-oCypxj/report.log`
- `a100-later/ch212-09a5fb9/results/perf-false-pUjF2l/report.json`
- `a100-later/ch212-09a5fb9/results/perf-false-pUjF2l/report.log`
- `a100-later/ch212-09a5fb9/results/perf-true-CjngMH/report.json`
- `a100-later/ch212-09a5fb9/results/perf-true-CjngMH/report.log`
- `a100-later/ch212-09a5fb9/results/perf-true-Wx4VbT/report.json`
- `a100-later/ch212-09a5fb9/results/perf-true-Wx4VbT/report.log`
- `a100-later/ch212-09a5fb9/results/pytest.log`
- `a100-later/ch212-6de8333/results/eager.json`
- `a100-later/ch212-6de8333/results/golden.json`
- `a100-later/ch212-6de8333/results/graph.json`
- `a100-later/ch212-7aac653-2KaJlT/eager.json`
- `a100-later/ch212-7aac653-2KaJlT/eager.log`
- `a100-later/ch212-7aac653-2KaJlT/graph.json`
- `a100-later/ch212-7aac653-2KaJlT/graph.log`
- `a100-later/ch212-7aac653-2KaJlT/pytest-d7ad161.log`
- `a100-later/ch212-7aac653-2KaJlT/pytest.log`
- `a100-later/ch212-final/src/results/full-pytest.log`
- `a100-later/ch212-final/src/results/structured-engine.log`
- `a100-later/ch212-invariant-nKVEdA/integrated-a1f3d80.log`
- `a100-later/ch212-invariant-nKVEdA/invariant.log`
- `a100-later/ch212-tiles-5nvM3U/tiles.log`
- `a100-later/ch212-tiles-b992f60-vmZcC8/default-a.json`
- `a100-later/ch212-tiles-b992f60-vmZcC8/default-a.log`
- `a100-later/ch212-tiles-b992f60-vmZcC8/default-b.json`
- `a100-later/ch212-tiles-b992f60-vmZcC8/default-b.log`
- `a100-later/ch212-tiles-b992f60-vmZcC8/eager.json`
- `a100-later/ch212-tiles-b992f60-vmZcC8/eager.log`
- `a100-later/ch212-tiles-b992f60-vmZcC8/graph.json`
- `a100-later/ch212-tiles-b992f60-vmZcC8/graph.log`
- `a100-later/ch212-tiles-b992f60-vmZcC8/pytest.log`
- `a100-later/ch212-tiles-b992f60-vmZcC8/tuned-a.json`
- `a100-later/ch212-tiles-b992f60-vmZcC8/tuned-a.log`
- `a100-later/ch212-tiles-b992f60-vmZcC8/tuned-b.json`
- `a100-later/ch212-tiles-b992f60-vmZcC8/tuned-b.log`
- `a100-later/integrated-218bd22-PgYCSV/pytest.log`
- `a100-later/integrated-fd887b9-meAwQX/curve.json`
- `a100-later/integrated-fd887b9-meAwQX/pytest.log`
- `a100-later/specpair-32f5a1d-ucazNA/full.log`
- `a100-later/specpair-32f5a1d-ucazNA/latest-full.log`
- `a100-later/specpair-32f5a1d-ucazNA/paired.log`
- `a100-later/specpair-32f5a1d-ucazNA/parity-eager.json`
- `a100-later/specpair-32f5a1d-ucazNA/parity-graph.json`
- `a100-later/specpair-32f5a1d-ucazNA/parity-paired.json`
- `a100-later/zspec-52aa1d6-Y3BGsQ/directed.log`
- `a100-later/zspec-52aa1d6-Y3BGsQ/full.log`
- `a100-later/zspec-52aa1d6-Y3BGsQ/perf-eager-overlap.log`
- `a100-later/zspec-52aa1d6-Y3BGsQ/perf-eager.log`
- `a100-later/zspec-52aa1d6-Y3BGsQ/perf-graph-overlap.log`
- `a100-later/zspec-52aa1d6-Y3BGsQ/perf-graph.log`
- `a100-later/zspec-bff1c80-M13v2d/full.log`
