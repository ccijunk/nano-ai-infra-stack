# C2 · server 契约（OpenAI 兼容 API + /metrics）

状态：**已冻结 sign-off（2026-10-03，root/011）**（DESIGN 2026-10-02；v1.1 按 OpenAI 协议审查修订；v1.2 新增 Responses 演进预留钩子）｜实现方：T3（nano-vllm）、T4（mini-sglang）｜消费者：T5（网关/autoscaler）、demos/ 压测
参照对齐：OpenAI API v1（completions 子集）；字段默认值以生产实现为证据锚点——repos/vllm `vllm/entrypoints/openai/completion/protocol.py:61,64,281-282`（max_tokens=16、seed、temperature/top_p→1.0）、`vllm/entrypoints/serve/engine/protocol.py:79-83`（ErrorInfo: message/type/param/code）。
指标命名自定 `nano_*` 前缀（生产 AIBrix 消费 vllm/sglang 的 Prometheus 指标，同构思路）。

## 端点

| 方法/路径 | 语义 |
|---|---|
| `POST /v1/completions` | 补全生成（见请求/响应） |
| `GET /v1/models` | 模型列表（见响应 schema） |
| `GET /health` | 200 `{"status":"ok"}`；就绪判定由实现方定义 |
| `GET /metrics` | Prometheus text format 0.0.4 |

非目标：`/v1/chat/completions`（chat 模板）、**`/v1/responses`**（OpenAI 2025+ 有状态继任方向，vllm 已实现——但其 item 结构/`previous_response_id`/`store` 会话状态预设 message 模板与有状态服务端，与 nano 无模板模型及 T5 无状态路由目标不匹配，见 root/010；演进预留见「演进预留」节）、流式 SSE、logprobs、工具调用。demos/ 压测只用 completions。

## POST /v1/completions

请求（字段约束 = 契约，实现方须校验并按错误格式返回）：

```json
{
  "model": "nano-model",            // 必填；不匹配 → 404 code="model_not_found"
  "prompt": "abc",                  // 必填；string
  "max_tokens": 16,                 // 可选；int 1..256（nano 上限，见差异点），默认 16
  "temperature": 1.0,               // 可选；0..2，默认 1.0（对齐 OpenAI；greedy 显式传 0）
  "top_p": 1.0,                     // 可选；0..1，默认 1.0
  "seed": 42                        // 可选；int；同 seed 同输出 = 跨引擎一致性验证依据
}
```

响应 200：

```json
{
  "id": "cmpl-<uuid>", "object": "text_completion", "created": 1234567890,
  "model": "nano-model",
  "choices": [{"index": 0, "text": "<生成文本>", "finish_reason": "length|stop"}],
  "usage": {"prompt_tokens": 3, "completion_tokens": 16, "total_tokens": 19}
}
```

## GET /v1/models

响应 200（OpenAI list 约定）：

```json
{
  "object": "list",
  "data": [{"id": "nano-model", "object": "model", "created": 1234567890, "owned_by": "nano-ai-infra-stack"}]
}
```

错误响应（所有非 2xx 同构，OpenAI 风格；param 可空）：

```json
{"error": {"message": "...", "type": "invalid_request_error", "param": null, "code": "model_not_found"}}
```

| 状态码 | 场景 | code |
|---|---|---|
| 400 | 字段缺失/超界/类型错 | null |
| 404 | model 不匹配 | "model_not_found" |
| 422 | prompt 编码后超 max_position_embeddings | "context_length_exceeded" |
| 503 | 引擎过载（排队超限）——T5 autoscaler 依此触发扩容的信号之一 | "engine_overloaded" |

## 与 OpenAI 协议的差异点（显式声明，非遗漏）

1. **字段子集**：排除 stream/echo/logprobs/stop/n/suffix/logit_bias/best_of/chat——教学契约保持最小；`top_k` 不收（非 OpenAI 字段，是 vllm 扩展）。
2. **max_tokens 上限 256**：nano 尺度保护（OpenAI 无此硬上限）。
3. **503/422 语义**：OpenAI 未定义 queue 上限语义；此处显式化为 autoscaler 信号。
4. 其余（字段名、默认值、响应包络、错误体结构、finish_reason 枚举）与 OpenAI/vllm 实现一致。

## GET /metrics（schema）

实现方必须暴露（名称/类型/标签为契约；数值语义实现自定）：

| 指标 | 类型 | 标签 | 语义 |
|---|---|---|---|
| `nano_request_total` | counter | engine, status | 请求计数（status: ok/error） |
| `nano_request_prompt_tokens` / `nano_request_completion_tokens` | counter | engine | token 吞吐 |
| `nano_ttft_seconds` | histogram | engine | 首 token 延迟 |
| `nano_tpot_seconds` | histogram | engine | 每 output token 延迟 |
| `nano_queue_depth` | gauge | engine | 当前排队请求数 |
| `nano_running_batch` | gauge | engine | 当前批内请求数 |
| `nano_kv_cache_utilization` | gauge | engine | KV 池占用率 0..1（T5 扩容核心信号） |

公共标签：`engine`（"nano-vllm" | "mini-sglang"）、`model`。类型/基数变更 = 破坏性，走契约变更流程。

## 演进预留（v1.2 新增，sign-off 条件：为 Responses API 留扩展位）

`/v1/responses` 本版不实现，但四处不得在实现时锁死（否则未来引入需破坏性变更）：

| # | 钩子 | 约束 | 锁死后果 |
|---|---|---|---|
| H1 | 路由策略可插拔 | T5 router = 策略接口 `route(request, pods) → pod`，算法不内联；session-affinity（参照 repos/aibrix `pkg/plugins/gateway/algorithms/simple_session_affinity.go`）作为未来策略加入 | 有状态路由无法引入 |
| H2 | error code 开放命名空间 | `code` 为开放字符串枚举：新增值（如 `previous_response_not_found`）非破坏性；错误体结构不变 | 新语义挤不进错误通道 |
| H3 | id 前缀形态稳定 | 响应 id 保持 `<type>-<uuid>`（现 `cmpl-`；未来 `resp-` 同构） | 客户端无法按类型分派 |
| H4 | 引擎保持请求作用域 | T3/T4 不实现任何跨请求状态；未来有状态语义全部上移网关层（full-input 翻译或 affinity 路由） | 引擎内嵌状态破坏 T5 无状态扩缩容 |

依据：vllm `/v1/responses` 的状态层为进程内 dict（作者自标 HACK + memory leak FIXME，`serving.py:168-177`）；生产方向 = affinity 路由或外置 store，均属网关/平台层职责（root/011）。

## 变更流程

C2 属 root 线写域；改本文件 = root 线 Topic（升版本、通知 T3/T4/T5）。

| 版本 | 日期 | 变更 |
|---|---|---|
| 1 | 2026-10-02 | 初版（T1a DESIGN） |
| 1.1 | 2026-10-02 | OpenAI 协议审查：temperature 默认 1.0、错误体补 param、404/422/503 显式 code、补 /v1/models 响应 schema、新增差异点声明（root/010） |
| 1.2 | 2026-10-03 | **sign-off（root/011）**：新增「演进预留」节（H1–H4），其余 schema 零变更 |
