# 4.2 A100 服务器实验记录

归档对应 `validation/4.2` 的验证快照 `b6eb7b8`，收录 5 个文件。

```sh
sha256sum -c SHA256SUMS
tar -xzf a100-4.2-server-records.tar.gz
```

- `a100-later/` 下的相对路径来自服务器的 `/local/liujiale`。
- `archive-reruns/` 保存集成快照 `5a29d92` 的逐节复跑输出，原有日志与时间线保留原文件名。

## 文件清单

- `a100-later/ch411/a100-ch4-archive-rerun.sh`
- `a100-later/ch411/out/archive-reruns/4.2.log`
- `a100-later/ch411/out/archive-reruns/hardware.csv`
- `a100-later/ch411/out/archive-reruns/v41-swa-smoke.json`
- `a100-later/ch42-regression.log`
