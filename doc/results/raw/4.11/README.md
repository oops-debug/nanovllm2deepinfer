# 4.11 A100 服务器实验记录

归档对应 `validation/4.11` 的验证快照 `cce70fe`，收录 16 个文件。

```sh
sha256sum -c SHA256SUMS
tar -xzf a100-4.11-server-records.tar.gz
```

- `a100-later/` 下的相对路径来自服务器的 `/local/liujiale`。
- `archive-reruns/` 保存集成快照 `5a29d92` 的逐节复跑输出，原有日志与时间线保留原文件名。

## 文件清单

- `a100-later/ch411-regression.log`
- `a100-later/ch411/a100-ch4-archive-rerun.sh`
- `a100-later/ch411/a100-index-profile.py`
- `a100-later/ch411/out/archive-reruns/4.11.log`
- `a100-later/ch411/out/archive-reruns/hardware.csv`
- `a100-later/ch411/out/archive-reruns/v41-swa-smoke.json`
- `a100-later/ch411/out/index-profile/torch.log`
- `a100-later/ch411/out/index-profile/torch.nsys-rep`
- `a100-later/ch411/out/index-profile/torch.sqlite`
- `a100-later/ch411/out/index-profile/torch_cuda_gpu_kern_sum.csv`
- `a100-later/ch411/out/index-profile/triton.log`
- `a100-later/ch411/out/index-profile/triton.nsys-rep`
- `a100-later/ch411/out/index-profile/triton.sqlite`
- `a100-later/ch411/out/index-profile/triton_cuda_gpu_kern_sum.csv`
- `a100-later/ch411/regression-repeat.log`
- `a100-later/ch411/run-a100-regression.sh`
