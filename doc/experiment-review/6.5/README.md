# 6.5 实验复核与数据

学习起点 `efb85c2`，验收证据快照 `991e0f6`。两个分支的复核目录使用同一组数据，学习分支只追加记录与复核说明。

| 节 | 课程实验 | 实际实验 | 结果 | 判定 |
|---|---|---|---|---|
| 6.5 | 多协议编解码与流式解析 | `recipe_replay` + 本机 HTTP SSE | 9 组协议回放、逐字节切片、截断检测；DSML 工具调用 | 覆盖；V4.1 特殊 token 待 tokenizer |

token ID 解码使用 V2-Lite tokenizer。V4.1 prompt 编码和用户正文的字面控制标记测试已在服务器 CPU 验证通过。真实模型生成的工具调用仍待联测。

`results.tar.gz` 保存该节已入库的逐项数据与历史服务器原始包。附加服务器包在同一目录列出。`MANIFEST.json` 记录每个归档成员的 SHA-256 与来源快照。

```sh
sha256sum -c SHA256SUMS
tar -xzf results.tar.gz
```

`v41-tokenizer-followup.tar.gz` 含固定 tokenizer 与两份服务器回放 JSON。
