# 3.2 A100 服务器实验记录

归档对应 `validation/3.2` 的验证快照 `ec3f23e`，收录 34 个文件。

```sh
sha256sum -c SHA256SUMS
tar -xzf a100-3.2-server-records.tar.gz
```

- `a100-later/` 下的相对路径来自服务器的 `/local/liujiale`。
- 大型 HF/BF16 `.pt` 参考张量仍存放在服务器原实验目录。压缩包保留 JSON 数值对照和复跑脚本。

## 文件清单

- `a100-later/ch3-final.sh`
- `a100-later/ch3-official.sh`
- `a100-later/ch3-perf/out/full-a100/decode-grouped.json`
- `a100-later/ch3-perf/out/full-a100/decode-grouped.log`
- `a100-later/ch3-perf/out/full-a100/decode-latent.json`
- `a100-later/ch3-perf/out/full-a100/decode-latent.log`
- `a100-later/ch3-perf/out/full-a100/prefill-grouped.json`
- `a100-later/ch3-perf/out/full-a100/prefill-grouped.log`
- `a100-later/ch3-perf/out/full-a100/prefill-latent.json`
- `a100-later/ch3-perf/out/full-a100/prefill-latent.log`
- `a100-later/ch3-publish.sh`
- `a100-later/v2-fp8/out/chapter3/grouped.json`
- `a100-later/v2-fp8/out/chapter3/hf.json`
- `a100-later/v2-fp8/out/chapter3/latent.json`
- `a100-later/v2-fp8/out/mini-v2/grouped.json`
- `a100-later/v2-fp8/out/mini-v2/hf.json`
- `a100-later/v2-fp8/out/mini-v2/latent.json`
- `a100-later/v2-matrix/out/chapter3/grouped.json`
- `a100-later/v2-matrix/out/chapter3/grouped.log`
- `a100-later/v2-matrix/out/chapter3/latent.json`
- `a100-later/v2-matrix/out/chapter3/latent.log`
- `a100-later/v2-matrix/out/final/grouped.json`
- `a100-later/v2-matrix/out/final/grouped.log`
- `a100-later/v2-matrix/out/final/hf.json`
- `a100-later/v2-matrix/out/final/latent.json`
- `a100-later/v2-matrix/out/final/latent.log`
- `a100-later/v2-matrix/out/official/grouped.json`
- `a100-later/v2-matrix/out/official/grouped.log`
- `a100-later/v2-matrix/out/official/latent.json`
- `a100-later/v2-matrix/out/official/latent.log`
- `a100-later/v2-matrix/out/publish/grouped.json`
- `a100-later/v2-matrix/out/publish/grouped.log`
- `a100-later/v2-matrix/out/publish/latent.json`
- `a100-later/v2-matrix/out/publish/latent.log`
