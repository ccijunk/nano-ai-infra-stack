# 010 · C2 协议审查（v1 → v1.1）+ root 线撞号修正

日期：2026-10-02

## 决策

1. **C2 审查基准**：用户问 "does this follow the common protocol?"——以 OpenAI API v1
   官方约定 + repos/vllm 生产实现为双重证据锚点：
   - `vllm/entrypoints/openai/completion/protocol.py:61,64,281-282`：max_tokens 默认 16、
     seed 存在、temperature/top_p 缺省 → 1.0
   - `vllm/entrypoints/serve/engine/protocol.py:79-83`：ErrorInfo = message/type/param/code
2. **v1.1 修订**（T3/T4 未实现，无消费者破坏）：
   - temperature 默认 0 → **1.0**（对齐；greedy 显式传 0）
   - 错误体补 `param`（可空）
   - 404/422/503 显式 code（model_not_found / context_length_exceeded / engine_overloaded）
   - 补 `/v1/models` 响应 schema（v1 缺失的真实缺口）
   - 新增「与 OpenAI 协议的差异点」节：字段子集/max_tokens 256 上限/503 语义显式化——
     差异必须声明，静默偏离 = 假兼容
3. **root 线撞号修正**：007 ×2（t1a_design / t0b）→ 按 commit 顺序重命名
   t0b→008、t1a impl→009（内容仅标题号一行对齐，快照正文未动）。
   教训：**线内并行 = 撞号**——「一次一个 Topic」在线内同样硬性；多 agent 并行的
   单位是线，不是线内 Topic。

## 意外

- repos/vllm 为近期版本，OpenAI 协议文件已迁移至 `entrypoints/openai/completion/`、
  `entrypoints/serve/engine/`（不是旧的 `entrypoints/openai/protocol.py` 单文件）——
  源码映射按新路径。

## 验证

- [x] server_api.md v1.1 四项修订 + 差异点节落位
- [x] impl-record/root/ 序号 001–010 连续无重复
- [x] 差异点全部「显式声明」且有理由（原则 3 概念忠实：偏差可见才可辩护）

## 教训

写「OpenAI 兼容」契约时，默认值是最容易静默偏离的部分（0 vs 1.0 这种一行字）——
兼容性声明必须逐字段对表生产实现，差异集中显式列出。
