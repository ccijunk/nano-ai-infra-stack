# 004 · 依赖分析修订——T1a 契约冻结为唯一串行根，四线并行

日期：2026-10-02

## 决策

1. **用户裁决（原话）**："i think all the topic, T0 T1 T2.... are parallel? if not find the interface that make them sequential"——复审确认：上一版甘特图把「一次一个 Topic」学习纪律错画成技术依赖链。
2. **真串行接口 = 三条契约，全在 T1a 冻结**：
   - **C1 权重契约**（safetensors key/shape/dtype）→ 消费者 T2/T3/T4
   - **C2 server 契约**（OpenAI API + /metrics schema，落 `doc/contracts/server_api.md`）→ 消费者 T3/T4/T5
   - **C3 registry 接口**（AttentionLayer/FFN + KV 组织声明）→ 消费者 T1b–e/T3
   外加 T0b→T2/T5/T6（minikube 交付形态）与 全部镜像→T6 两条形式依赖。
3. **删除的假边**（原甘特图错误）：T1e→T2（T2 只训 GQA，不需要 MoE/变体收口）；T2→T3（T3 消费权重格式 C1，不消费 T2 的 checkpoint）；T3→T4（契约对齐，无代码依赖；仅 T4 的 VERIFY 跨引擎一致性对比需要 T3 存在）；T3→T5（T5 可对 mock engine 按 C2 开发）。
4. **PLAN 落地**：T1a 更名「核心切片 + 契约冻结（全栈依赖根）」并列出 C1/C2/C3；T3 改造点 ②③ 改为实现 C2（非自行定义）；T4 改造点改为「实现同一 C2，无代码依赖」；T5 加 mock engine 起步路径；甘特图改为 DAG 五 section（契约根/训练线/T1 变体线/引擎线/平台线）。
5. **执行纪律不变**：一次仍只推进一个 Topic（project-loop）；DAG 表达的是就绪关系，不是要求同时开工。

## 意外

无。

## 验证

- [x] 甘特图每个任务条的依赖可追溯到 C1/C2/C3 或 T0b/镜像完备之一
- [x] mermaid 语法自查：任务名无 ASCII 逗号、id 唯一、`after` 依赖闭合
- [x] T1a bullet / T3 ②③ / T4 / T5 文本与 DAG 一致（契约编号引用正确）
