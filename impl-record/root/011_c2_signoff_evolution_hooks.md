# 011 · C2 sign-off + 演进预留钩子（v1.2）

日期：2026-10-03 ｜ 线：root ｜ 前序：root/010

## 决策

1. **C2 v1.1 sign-off**（用户确认，2026-10-03）——completions 子集 + /metrics schema 冻结。
2. **sign-off 附带条件：「架构应为 Responses 留扩展位」** → 按契约变更流程升 v1.2（schema 零变更），新增「演进预留」节（H1–H4）：
   - H1 路由策略可插拔：T5 router = 策略接口 `route(request, pods) → pod`，session-affinity 作为未来策略（参照 repos/aibrix `pkg/plugins/gateway/algorithms/simple_session_affinity.go`，含 client-carried session ID 与 rendezvous hashing 两种无网关状态机制）
   - H2 error code 开放命名空间（新增值非破坏性）
   - H3 id 前缀形态稳定（`cmpl-`，未来 `resp-` 同构）
   - H4 引擎保持请求作用域：T3/T4 不实现跨请求状态，未来有状态语义全部上移网关层
3. 依据链：vllm `/v1/responses` 状态层为进程内 dict（作者自标 HACK + memory leak FIXME，`vllm/entrypoints/openai/responses/serving.py:168-177`）→ 有状态语义属于网关/平台层职责（affinity 路由或外置 store），非引擎职责。

## 教学支线纠偏（T6 纪律）

root/010 支线中「404 → 客户端改发全量历史重试」被误标为**源码事实**，经用户质疑（T8）撤回，重分类为**推测**：
- 源码事实仅覆盖：服务端 404（serving.py:344-345）；API 双输入通道（`previous_input_messages` 与 `previous_response_id` 互斥，serving.py:263-270）
- 「客户端会重试」的行为不在任何可查仓库/文档中，无证据
- 补充半可靠事实：OpenAI `store: true` 响应有 30 天 TTL（OpenAI 员工社区论坛答复，非正式文档）——状态丢失（TTL/删除/驱逐）是有状态 API 契约的一部分；生产客户端被官方建议自持历史

## 甘特图回写

`c`（冻结 C2）→ done；四线（train / variants / engine / platform）解锁并行。
