# C2 · server 契约（OpenAI 兼容 API + /metrics）

状态：T1a 冻结（DESIGN 2026-10-02，VERIFY 通过后生效）｜实现方：T3（nano-vllm）、T4（mini-sglang）｜消费者：T5（网关/autoscaler）、demos/ 压测
参照对齐：OpenAI API v1（completions 子集）；指标命名自定 `nano_*` 前缀（生产 AIBrix 消费 vllm/sglang 的 Prometheus 指标，同构思路）。

## 端点

| 方法/路径 | 语义 |
|---|---|
| `POST /v1/completions` | 补全生成（见请求/响应） |
| `GET /v1/models` | 模型列表（id = config.json 的 model_name） |
| `GET /health` | 200 `{"status":"ok"}`；就绪判定由实现方定义 |
| `GET /metrics` | Prometheus text format 0.0.4 |

非目标：`/v1/chat/completions`（chat 模板）、流式 SSE、logprobs、工具调用。demos/ 压测只用 completions。

## POST /v1/completions

请求（字段约束 = 契约，实现方须校验并按错误格式返回）：

```json
{
  "model": "nano-model",            // 必填；不匹配 → 404
  "prompt": "abc",                  // 必填；string
  "max_tokens": 16,                 // 可选；int 1..256，默认 16
  "temperature": 0.0,               // 可选；0..2，默认 0（0=greedy）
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

错误响应（所有非 2xx 同构，OpenAI 风格）：

```json
{"error": {"message": "...", "type": "invalid_request_error", "code": null}}
```

| 状态码 | 场景 |
|---|---|
| 400 | 字段缺失/超界/类型错 |
| 404 | model 不匹配 |
| 422 | prompt 编码后超 max_position_embeddings |
| 503 | 引擎过载（排队超限）——T5 autoscaler 依此触发扩容的信号之一 |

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

## 变更流程

C2 属 root 线写域；改本文件 = root 线 Topic（升版本、通知 T3/T4/T5）。

| 版本 | 日期 | 变更 |
|---|---|---|
| 1 | 2026-10-02 | 初版（T1a DESIGN） |
