# C2 v1.3 · 流式 SSE（`stream: true`）与全链路流式治理

> 线：root（契约升级）→ engine（`nano-vllm` / `mini-sglang`）→ platform（`nano-aibrix` gateway + autoscaler）。
> 关联：[server_api.md](../contracts/server_api.md)（C2 v1.2 → v1.3）、[issue #37](https://github.com/ccijunk/nano-ai-infra-stack/issues/37)。

## 1. what / why

C2 v1.2 将流式 SSE（`stream`）列为非目标，导致整栈在真实 MaaS 场景存在三处结构性失真：

1. **客户端感知的首字延迟退化**：引擎必须等所有 `max_tokens` 生成完毕才能一次返回 JSON，无法观测真实流式 TTFT，也无法验证网关不攒包（no-buffering）逐 token 透传。
2. **网关总超时与连接取消失效**：`nano-aibrix` gateway 当前使用整包 `http.Client{Timeout: 30s}` + `io.ReadAll`，对长耗时生成流语义错误（总耗时受限而非帧间空闲受限）；且客户端中途断开 SSE 时，网关未向引擎透传取消，引擎继续跑完剩余 decode 浪费 KV 与计算槽位（僵尸请求）。
3. **缩零期间在途保护缺失**：`autoscaler` 的 `DownscaleGuard` 否决插槽目前为 `nil`（`cmd/autoscaler/main.go:118`）；当 `nano_queue_depth == 0` 但仍有长 SSE 流在输出时，缺乏基于活跃流/在途 batch 的缩容保护。

## 2. 契约升级（C2 v1.2 → v1.3）

1. **请求字段**：`POST /v1/completions` 新增可选字段 `stream: bool = False`。
   - `stream=false`（或省略）：行为与 v1.2 完全一致。
   - `stream=true`：
     - **流前校验不变**：`400`（参数/词表）、`404`（`model_not_found`）、`422`（`context_length_exceeded`）、`503`（`engine_overloaded`）必须在开启 SSE 流前以标准 JSON `error_body` 返回，保证网关 `503` failover 对流式请求继续生效。
     - **响应头**：`200 OK`，`Content-Type: text/event-stream; charset=utf-8`，`Cache-Control: no-cache`，`X-Accel-Buffering: no`。
     - **增量帧**（每个生成 step/token 发出）：
       ```json
       data: {"id":"cmpl-<uuid>","object":"text_completion","created":1234567890,"model":"nano-model","choices":[{"index":0,"text":"<delta>","finish_reason":null}]}

       ```
     - **结束帧**（最后一 token 带非空 `finish_reason` = `"length"` | `"stop"`）：
       ```json
       data: {"id":"cmpl-<uuid>","object":"text_completion","created":1234567890,"model":"nano-model","choices":[{"index":0,"text":"<delta>","finish_reason":"length"}]}

       ```
     - **尾随 `usage` 帧**（对齐 vLLM `CompletionStreamResponse` `choices: []` 约定）：
       ```json
       data: {"id":"cmpl-<uuid>","object":"text_completion","created":1234567890,"model":"nano-model","choices":[],"usage":{"prompt_tokens":3,"completion_tokens":16,"total_tokens":19}}

       ```
     - **流终止符**：`data: [DONE]\n\n`。
2. **断连中止语义**：客户端在 `[DONE]` 前断开 SSE 连接时，网关必须取消上游请求上下文，引擎必须中止对应在途请求并释放其 KV blocks 与 batch 槽位；指标复用既有 `nano_request_total{engine,model,status}`（记 `status="aborted"`），不改变 C2 `/metrics` 的 8 个指标名（零破坏性变更）。

## 3. 接口签名与各线改动

### 3.1 Engine 线：`nano-vllm` & `mini-sglang`

| 组件 | 位置 | 签名 / 变化 |
|---|---|---|
| `nano-vllm` | `nanovllm/engine/scheduler.py` | `Scheduler.abort(seq_id: int) -> bool`：从 `waiting` 或 `running` 摘除序列，调用 `block_manager.deallocate(seq)` 回收 KV 块并置 `FINISHED` |
| `nano-vllm` | `nanovllm/server.py` | `CompletionRequest.stream: bool = False`；`_Entry` 增加 `loop` + `asyncio.Queue` 逐 token 推送；`EngineService.abort(seq_id)` 线程安全中止并记 `status="aborted"`；`create_app` 改 `async def completions(req, request)`，SSE 分支检测 `request.is_disconnected()` / `finally` 中止 |
| `mini-sglang` | `python/minisgl/server/api_server.py` | `C2CompletionRequest.stream: bool = False`；`c2_completions` 当 `req.stream` 为真时返回 `StreamingResponse(state.stream_with_cancellation(...), media_type="text/event-stream")`，复用既有 `AbortMsg` 链路并按 C2 v1.3 格式输出帧 + `usage` + `[DONE]` |

### 3.2 Platform 线：`nano-aibrix` gateway & autoscaler

| 组件 | 位置 | 签名 / 变化 |
|---|---|---|
| gateway | `internal/gateway/gateway.go` | 移除整包 `http.Client.Timeout`（置 0），保留 `dialTimeout=2s`、`headerTimeout=25s`；新增可配置 `streamIdleTimeout`（默认 `30s`，CLI `--stream-idle-timeout`）；`http.NewRequestWithContext(r.Context(), ...)` 透传客户端取消；响应为 `text/event-stream` 时逐帧读取并调用 `http.Flusher.Flush()` 无缓冲转发；新增 gateway 自身指标 `nano_gateway_active_streams`（gauge） |
| autoscaler | `internal/autoscaler/{hpa,prometheus,reconcile}.go` + `cmd/autoscaler/main.go` | `MetricsSnapshot` 新增 `RunningBatch float64`（`max(nano_running_batch{model=...})`）与 `ActiveStreams float64`（`sum(nano_gateway_active_streams)`）；新增 `ActiveStreamGuard` 实现 `DownscaleGuard`（`RunningBatch > 0 || ActiveStreams > 0` 时返回 `false` 触发 `downscale_veto`）；`cmd/autoscaler/main.go` 默认挂载之（`--guard-active-streams=true`） |

## 4. Production Mapping（C7 §2 必填）

| nano 组件 | 生产对标（`file:line`） | 宿主进程 | 生产语言 | nano 语言 | 降级声明 |
|---|---|---|---|---|---|
| `nano-vllm` SSE 分帧与 `usage` 尾帧 | `repos/vllm/vllm/entrypoints/openai/completion/protocol.py:730-765`, `serving.py:505-625` | API server（FastAPI） | Python | Python | 仅支持 `n=1`、无 `logprobs`、无 `stream_options` 开关（固定发尾随 `usage` 帧）；因 C2 仅做单文本补全测试，单条输出语义不变，若开放 `n>1`/`best_of` 需扩展 `choices` 索引 |
| `nano-vllm` / `mini-sglang` 断连中止 | `mini-sglang/python/minisgl/server/api_server.py:252-272` (`stream_with_cancellation` + `AbortMsg`)；`repos/vllm` `async_llm` abort | API server + scheduler | Python | Python | `nano-vllm` 引擎 loop 在单线程+锁内步进，通过 `Scheduler.abort(seq_id)` 直接摘队列释放块；无跨进程 ZMQ 前端，极高并发时锁竞争边界高于 `mini-sglang` |
| `nano-aibrix` 流式无缓冲透传 + 空闲超时 | `repos/aibrix/pkg/plugins/gateway/gateway_rsp_body.go:87,271`、`pd_disaggregation.go:315`；Envoy `stream_idle_timeout` + 关 response buffer | gateway（Envoy ext_proc / 代理） | Go + Envoy | Go (`net/http` + `Flusher`) | nano 网关直接承担数据面反向代理（无独立 Envoy sidecar），用 `http.Flusher` + `time.Timer` 空闲超时模拟 Envoy 逐帧透传与 `stream_idle_timeout`；百万级连接时单 Go 代理受限于单进程 FD/TLS，不代表 Envoy 数据面扩展性 |
| `nano-aibrix` `ActiveStreamGuard` | `repos/aibrix/pkg/controller/podautoscaler/` + 本仓 `reconcile.go:44-49,193-196` | autoscaler daemon | Go | Go | 通过 Prometheus 抓取 `nano_running_batch` 与 `nano_gateway_active_streams` 否决缩容（存在 5s scrape 滞后窗），而非直连 gateway gRPC 查询；在极短 <5s 瞬时流末尾依赖 `stabilization-window` 兜底 |

**降级声明三问总结**：砍掉了 `n>1`/`logprobs`/Envoy sidecar 数据面与控制器直连；nano 尺度下单文本补全、单 Go 反向代理与 5s Prometheus 抓取足以忠实验证「逐 token 透传 / 帧间空闲超时 / 断连回收 / 缩容防误杀」四条核心语义；当并发长连接数跨万级、或缩零窗口短于 scrape 间隔（<5s）时，需回退 Envoy 数据面与直连健康探测。

## 5. 验证标准（C5）

- **LV1（离线容器内）**：
  - `nano-vllm`（`nano-stack/engine:vllm` `--network none --gpus all`）：`pytest` 验证 `stream=true` 输出逐帧解析、拼接文本与 `stream=false` 一致、尾随 `usage` 与 `[DONE]` 完整；预校验 `400`/`404`/`422`/`503` 仍返回 JSON；客户端中途断连后 `nano_request_total{status="aborted"}` 递增且 KV 块全部归还（`kv_cache_utilization == 0`）。
  - `mini-sglang`（`nano-stack/engine:sglang` `--network none --gpus all`）：`test_t4d.py` 增补 C2 `stream=true` 合规与断连中止用例全绿。
  - `nano-aibrix`（`golang:1.27-bookworm` `--network none`）：`go vet ./... && go test ./...` 全绿，覆盖：逐帧无缓冲立即送达（首帧远早于流结束，且流总时长可超过 `streamIdleTimeout`）、帧间卡死触发 `streamIdleTimeout`、下游断连取消上游、预流 `503` 仍触发 failover、`ActiveStreamGuard` 触发 `downscale_veto`。
- **LV2（`minikube -p nano-stack`）**：
  - 构建并加载 `nano-stack/engine:vllm`、`nano-stack/gateway:t5`、`nano-stack/autoscaler:t5`。
  - 端到端通过 `gateway` 发起 `stream=true` 请求，验证首帧早于完成时间到达且拼接一致；验证客户端断连后引擎日志/指标确认中止；验证长流或 `running_batch > 0` 期间 autoscaler 日志出现 `downscale_veto` 不缩零，流结束后按窗口缩零；原有 `deploy/t6/verify_t6.sh` E1–E6 全绿。
