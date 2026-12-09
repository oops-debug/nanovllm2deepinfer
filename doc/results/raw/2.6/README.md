# 2.6 A100 服务器实验记录

归档对应 `validation/2.6` 的验证快照 `f70b507`，收录 62 个文件。

```sh
sha256sum -c SHA256SUMS
tar -xzf a100-2.6-server-records.tar.gz
```

- `a100-later/` 下的相对路径来自服务器的 `/local/liujiale`。

## 文件清单

- `a100-later/ch26-926f13a/3f8d494/results/cpp-50-export.log`
- `a100-later/ch26-926f13a/3f8d494/results/cpp-50.jsonl`
- `a100-later/ch26-926f13a/3f8d494/results/cpp-50.log`
- `a100-later/ch26-926f13a/3f8d494/results/cpp-50.nsys-rep`
- `a100-later/ch26-926f13a/3f8d494/results/cpp-50.sqlite`
- `a100-later/ch26-926f13a/3f8d494/results/cpp-a.json`
- `a100-later/ch26-926f13a/3f8d494/results/cpp-a.jsonl`
- `a100-later/ch26-926f13a/3f8d494/results/cpp-a.log`
- `a100-later/ch26-926f13a/3f8d494/results/cpp-b.json`
- `a100-later/ch26-926f13a/3f8d494/results/cpp-b.jsonl`
- `a100-later/ch26-926f13a/3f8d494/results/cpp-b.log`
- `a100-later/ch26-926f13a/3f8d494/results/cpp-golden.log`
- `a100-later/ch26-926f13a/3f8d494/results/kv_pressure.json`
- `a100-later/ch26-926f13a/3f8d494/results/kv_pressure.jsonl`
- `a100-later/ch26-926f13a/3f8d494/results/kv_pressure.log`
- `a100-later/ch26-926f13a/3f8d494/results/many_small.json`
- `a100-later/ch26-926f13a/3f8d494/results/many_small.jsonl`
- `a100-later/ch26-926f13a/3f8d494/results/many_small.log`
- `a100-later/ch26-926f13a/3f8d494/results/mixed_long_short.json`
- `a100-later/ch26-926f13a/3f8d494/results/mixed_long_short.jsonl`
- `a100-later/ch26-926f13a/3f8d494/results/mixed_long_short.log`
- `a100-later/ch26-926f13a/3f8d494/results/native-engine-pytest.log`
- `a100-later/ch26-926f13a/3f8d494/results/parallel_sampling_fork.json`
- `a100-later/ch26-926f13a/3f8d494/results/parallel_sampling_fork.jsonl`
- `a100-later/ch26-926f13a/3f8d494/results/parallel_sampling_fork.log`
- `a100-later/ch26-926f13a/3f8d494/results/pytest.log`
- `a100-later/ch26-926f13a/3f8d494/results/python-50-export.log`
- `a100-later/ch26-926f13a/3f8d494/results/python-50.jsonl`
- `a100-later/ch26-926f13a/3f8d494/results/python-50.log`
- `a100-later/ch26-926f13a/3f8d494/results/python-50.nsys-rep`
- `a100-later/ch26-926f13a/3f8d494/results/python-50.sqlite`
- `a100-later/ch26-926f13a/3f8d494/results/python-a.json`
- `a100-later/ch26-926f13a/3f8d494/results/python-a.jsonl`
- `a100-later/ch26-926f13a/3f8d494/results/python-a.log`
- `a100-later/ch26-926f13a/3f8d494/results/python-b.json`
- `a100-later/ch26-926f13a/3f8d494/results/python-b.jsonl`
- `a100-later/ch26-926f13a/3f8d494/results/python-b.log`
- `a100-later/ch26-926f13a/772254a/results/many_small.json`
- `a100-later/ch26-926f13a/772254a/results/many_small.jsonl`
- `a100-later/ch26-926f13a/772254a/results/many_small.log`
- `a100-later/ch26-926f13a/a7542d3/results/many_small.log`
- `a100-later/ch26-926f13a/replay-PVkpNI/correctness.log`
- `a100-later/ch26-926f13a/replay-PVkpNI/kv_pressure.json`
- `a100-later/ch26-926f13a/replay-PVkpNI/kv_pressure.jsonl`
- `a100-later/ch26-926f13a/replay-PVkpNI/kv_pressure.log`
- `a100-later/ch26-926f13a/replay-PVkpNI/mixed_long_short.json`
- `a100-later/ch26-926f13a/replay-PVkpNI/mixed_long_short.jsonl`
- `a100-later/ch26-926f13a/replay-PVkpNI/mixed_long_short.log`
- `a100-later/ch26-926f13a/replay-PVkpNI/parallel_sampling_fork.json`
- `a100-later/ch26-926f13a/replay-PVkpNI/parallel_sampling_fork.jsonl`
- `a100-later/ch26-926f13a/replay-PVkpNI/parallel_sampling_fork.log`
- `a100-later/ch26-926f13a/results/baseline-a.json`
- `a100-later/ch26-926f13a/results/baseline-a.jsonl`
- `a100-later/ch26-926f13a/results/baseline-a.log`
- `a100-later/ch26-926f13a/results/baseline-b.json`
- `a100-later/ch26-926f13a/results/baseline-b.jsonl`
- `a100-later/ch26-926f13a/results/baseline-b.log`
- `a100-later/ch26-926f13a/results/baseline-cprofile.json`
- `a100-later/ch26-926f13a/results/baseline-cprofile.jsonl`
- `a100-later/ch26-926f13a/results/baseline-cprofile.log`
- `a100-later/ch26-926f13a/results/baseline-cprofile.prof`
- `a100-later/ch26-926f13a/results/hardware.txt`
