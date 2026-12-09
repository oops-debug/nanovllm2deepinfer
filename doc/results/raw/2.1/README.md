# 2.1 A100 服务器实验记录

归档对应 `validation/2.1` 的验证快照 `9695df8`，收录 57 个文件。

```sh
sha256sum -c SHA256SUMS
tar -xzf a100-2.1-server-records.tar.gz
```

- `a100-early/` 下的相对路径来自服务器的 `~/nanovllm2deepinfer-ch2.1/out`。

## 文件清单

- `a100-early/a100-ch2-4-cont/a100-ch2-summary.py`
- `a100-early/a100-ch2-4-cont/a100-ch21-22-repeat.sh`
- `a100-early/a100-ch2-4-cont/a100-ch21-fixed.sh`
- `a100-early/a100-ch2-4-cont/results/ch21-after-a.json`
- `a100-early/a100-ch2-4-cont/results/ch21-after-a.jsonl`
- `a100-early/a100-ch2-4-cont/results/ch21-after-a.log`
- `a100-early/a100-ch2-4-cont/results/ch21-after-b.json`
- `a100-early/a100-ch2-4-cont/results/ch21-after-b.jsonl`
- `a100-early/a100-ch2-4-cont/results/ch21-after-b.log`
- `a100-early/a100-ch2-4-cont/results/ch21-before-a.json`
- `a100-early/a100-ch2-4-cont/results/ch21-before-a.jsonl`
- `a100-early/a100-ch2-4-cont/results/ch21-before-a.log`
- `a100-early/a100-ch2-4-cont/results/ch21-before-b.json`
- `a100-early/a100-ch2-4-cont/results/ch21-before-b.jsonl`
- `a100-early/a100-ch2-4-cont/results/ch21-before-b.log`
- `a100-early/a100-ch2-4-cont/results/ch21-fixed-after-a.json`
- `a100-early/a100-ch2-4-cont/results/ch21-fixed-after-a.jsonl`
- `a100-early/a100-ch2-4-cont/results/ch21-fixed-after-a.log`
- `a100-early/a100-ch2-4-cont/results/ch21-fixed-after-b.json`
- `a100-early/a100-ch2-4-cont/results/ch21-fixed-after-b.jsonl`
- `a100-early/a100-ch2-4-cont/results/ch21-fixed-after-b.log`
- `a100-early/a100-ch2-4-cont/results/ch21-fixed-before-a.json`
- `a100-early/a100-ch2-4-cont/results/ch21-fixed-before-a.jsonl`
- `a100-early/a100-ch2-4-cont/results/ch21-fixed-before-a.log`
- `a100-early/a100-ch2-4-cont/results/ch21-fixed-before-b.json`
- `a100-early/a100-ch2-4-cont/results/ch21-fixed-before-b.jsonl`
- `a100-early/a100-ch2-4-cont/results/ch21-fixed-before-b.log`
- `a100-early/edge-a100/a.log`
- `a100-early/edge-a100/b.log`
- `a100-early/edge-a100/c1.log`
- `a100-early/edge-a100/c2.log`
- `a100-early/edge-a100/run.log`
- `a100-early/validation-5Wu0vB/after21-kv_pressure.json`
- `a100-early/validation-5Wu0vB/after21-kv_pressure.jsonl`
- `a100-early/validation-5Wu0vB/after21-kv_pressure.log`
- `a100-early/validation-5Wu0vB/after21-many_small.json`
- `a100-early/validation-5Wu0vB/after21-many_small.jsonl`
- `a100-early/validation-5Wu0vB/after21-many_small.log`
- `a100-early/validation-5Wu0vB/after21-mixed_long_short.json`
- `a100-early/validation-5Wu0vB/after21-mixed_long_short.jsonl`
- `a100-early/validation-5Wu0vB/after21-mixed_long_short.log`
- `a100-early/validation-5Wu0vB/after21-steady_decode.json`
- `a100-early/validation-5Wu0vB/after21-steady_decode.jsonl`
- `a100-early/validation-5Wu0vB/after21-steady_decode.log`
- `a100-early/validation-5Wu0vB/before21-kv_pressure.json`
- `a100-early/validation-5Wu0vB/before21-kv_pressure.log`
- `a100-early/validation-5Wu0vB/before21-many_small.json`
- `a100-early/validation-5Wu0vB/before21-many_small.log`
- `a100-early/validation-5Wu0vB/before21-mixed_long_short.json`
- `a100-early/validation-5Wu0vB/before21-mixed_long_short.log`
- `a100-early/validation-5Wu0vB/before21-steady_decode.json`
- `a100-early/validation-5Wu0vB/before21-steady_decode.log`
- `a100-early/validation-5Wu0vB/edge-a.log`
- `a100-early/validation-5Wu0vB/edge-b.log`
- `a100-early/validation-5Wu0vB/edge-c1.log`
- `a100-early/validation-5Wu0vB/edge-c2.log`
- `a100-early/validation-5Wu0vB/tests-2.1.log`
