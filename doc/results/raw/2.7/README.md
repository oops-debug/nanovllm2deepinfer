# 2.7 A100 服务器实验记录

归档对应 `validation/2.7` 的验证快照 `f38472d`，收录 68 个文件。

```sh
sha256sum -c SHA256SUMS
tar -xzf a100-2.7-server-records.tar.gz
```

- `a100-later/` 下的相对路径来自服务器的 `/local/liujiale`。

## 文件清单

- `a100-later/ch27-583060f/results/kv_pressure-false.json`
- `a100-later/ch27-583060f/results/kv_pressure-false.jsonl`
- `a100-later/ch27-583060f/results/kv_pressure-false.log`
- `a100-later/ch27-583060f/results/kv_pressure-true.json`
- `a100-later/ch27-583060f/results/kv_pressure-true.jsonl`
- `a100-later/ch27-583060f/results/kv_pressure-true.log`
- `a100-later/ch27-583060f/results/many_small-false.json`
- `a100-later/ch27-583060f/results/many_small-false.jsonl`
- `a100-later/ch27-583060f/results/many_small-false.log`
- `a100-later/ch27-583060f/results/many_small-true.json`
- `a100-later/ch27-583060f/results/many_small-true.jsonl`
- `a100-later/ch27-583060f/results/many_small-true.log`
- `a100-later/ch27-583060f/results/mixed_long_short-false.json`
- `a100-later/ch27-583060f/results/mixed_long_short-false.jsonl`
- `a100-later/ch27-583060f/results/mixed_long_short-false.log`
- `a100-later/ch27-583060f/results/mixed_long_short-true.json`
- `a100-later/ch27-583060f/results/mixed_long_short-true.jsonl`
- `a100-later/ch27-583060f/results/mixed_long_short-true.log`
- `a100-later/ch27-583060f/results/parallel_sampling_fork-false.json`
- `a100-later/ch27-583060f/results/parallel_sampling_fork-false.jsonl`
- `a100-later/ch27-583060f/results/parallel_sampling_fork-false.log`
- `a100-later/ch27-583060f/results/parallel_sampling_fork-true.json`
- `a100-later/ch27-583060f/results/parallel_sampling_fork-true.jsonl`
- `a100-later/ch27-583060f/results/parallel_sampling_fork-true.log`
- `a100-later/ch27-8cee375/results/zos.log`
- `a100-later/ch27-921702a/results/final-pytest.log`
- `a100-later/ch27-921702a/results/pytest.log`
- `a100-later/ch27-921702a/results/sync-50-export.log`
- `a100-later/ch27-921702a/results/sync-50.jsonl`
- `a100-later/ch27-921702a/results/sync-50.log`
- `a100-later/ch27-921702a/results/sync-50.nsys-rep`
- `a100-later/ch27-921702a/results/sync-50.sqlite`
- `a100-later/ch27-921702a/results/sync-8b.json`
- `a100-later/ch27-921702a/results/sync-8b.jsonl`
- `a100-later/ch27-921702a/results/sync-8b.log`
- `a100-later/ch27-921702a/results/sync-a.json`
- `a100-later/ch27-921702a/results/sync-a.jsonl`
- `a100-later/ch27-921702a/results/sync-a.log`
- `a100-later/ch27-921702a/results/sync-b.json`
- `a100-later/ch27-921702a/results/sync-b.jsonl`
- `a100-later/ch27-921702a/results/sync-b.log`
- `a100-later/ch27-921702a/results/zos-50-export.log`
- `a100-later/ch27-921702a/results/zos-50.jsonl`
- `a100-later/ch27-921702a/results/zos-50.log`
- `a100-later/ch27-921702a/results/zos-50.nsys-rep`
- `a100-later/ch27-921702a/results/zos-50.sqlite`
- `a100-later/ch27-921702a/results/zos-8b.json`
- `a100-later/ch27-921702a/results/zos-8b.jsonl`
- `a100-later/ch27-921702a/results/zos-8b.log`
- `a100-later/ch27-921702a/results/zos-a.json`
- `a100-later/ch27-921702a/results/zos-a.jsonl`
- `a100-later/ch27-921702a/results/zos-a.log`
- `a100-later/ch27-921702a/results/zos-b.json`
- `a100-later/ch27-921702a/results/zos-b.jsonl`
- `a100-later/ch27-921702a/results/zos-b.log`
- `a100-later/ch27-921702a/results/zos-golden.log`
- `a100-later/ch27-921702a/results/zos-kv_pressure.json`
- `a100-later/ch27-921702a/results/zos-kv_pressure.jsonl`
- `a100-later/ch27-921702a/results/zos-kv_pressure.log`
- `a100-later/ch27-921702a/results/zos-mixed_long_short.json`
- `a100-later/ch27-921702a/results/zos-mixed_long_short.jsonl`
- `a100-later/ch27-921702a/results/zos-mixed_long_short.log`
- `a100-later/ch27-921702a/results/zos-parallel_sampling_fork.json`
- `a100-later/ch27-921702a/results/zos-parallel_sampling_fork.jsonl`
- `a100-later/ch27-921702a/results/zos-parallel_sampling_fork.log`
- `a100-later/ch27-921702a/results/zos.json`
- `a100-later/ch27-921702a/results/zos.jsonl`
- `a100-later/ch27-921702a/results/zos.log`
