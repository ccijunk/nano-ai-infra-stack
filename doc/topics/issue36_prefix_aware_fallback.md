# issue-36 · 带 KV/队列有界回退的 Prefix-Aware 路由与热点倾斜治理

> 来源：[issue #36](https://github.com/ccijunk/nano-ai-infra-stack/issues/36)、[issue #30](https://github.com/ccijunk/nano-ai-infra-stack/issues/30)（B 案）、[issue #31](https://github.com/ccijunk/nano-ai-infra-stack/issues/31)（KV 粒度契约）。
> 归属 platform 线（`nano-aibrix/internal/{strategy,gateway}`）。

## 1. what / why

`nano-vllm` 已通过 `BlockManager` 实现基于 `xxhash` 的全池 prefix cache（块大小 `kvcache_block_size = 256`），但 `nano-aibrix` 网关仅有 `round_robin`、`least_queue`、`session_affinity`：

1. **无前缀感知的代价**：`least_queue` 在多副本下把共享同一长 system prompt 的请求分散到不同副本，重复计算 prefill。
2. **纯前缀亲和的热点倾斜**：当大量请求共享同一热点前缀时，纯前缀亲和把流量全部打到首个命中的副本 `Pod A`，导致 `Pod A` 队列与 KV 飙升，而 `Pod B` 空转（`#30` 核心不等式：亲和省下的固定 prefill 收益有上界，而排队代价随并发无上界）。
3. **块粒度对齐约束（`#31`）**：`nano-vllm/nanovllm/engine/block_manager.py:181-183` 只对完整 `256`-token 块做哈希（`start == end: return`）。不足 256 token 的短 prompt 不会产生可复用前缀块，网关若按任意短长度或不同粒度切块会产生假命中。

本设计在 `nano-aibrix` 落地 **256-token 块对齐 + 有界负载回退的 `prefix_aware` 路由**（同时保留纯亲和对照组 `prefix_affinity`）：热点前缀在亲和副本队列超差（`affinityQ - bestQ > threshold`）或临近 KV 悬崖（`kv >= 0.85`）时回退至空闲副本，并把新副本纳入该前缀的影子副本集，实现热点前缀按负载需求自然扩散到多副本。

## 2. 接口签名与改动

| 位置 | 变化 |
|---|---|
| `internal/strategy/strategy.go` | `RouteRequest` 新增 `Prompt string`；新增 `RunningBatchMetric = "nano_running_batch"`、`PrefixBlockSize = 256`、`DefaultQueueImbalanceThreshold = 2.0`、`ReasonRouter` 接口 |
| `internal/strategy/prefix_aware.go` | 新增 `PrefixAware` 策略：注册 `prefix_aware`（`QueueImbalanceThreshold: 2.0`）与纯亲和对照组 `prefix_affinity`（`math.Inf(1)`）；按 `256` 字符块对齐计算 FNV-1a 64-bit 前缀块哈希序列（从最长对齐前缀向下查找），维护有界容量（`maxEntries = 4096`）的 `prefixHash -> set[podAddr]` 影子索引；以 `effectiveLoad = nano_queue_depth + nano_running_batch` 衡量副本负载（连续批处理引擎下请求会直接从 `waiting` 进入 `running`），当亲和副本与最低负载副本差值超过阈值或 `kv >= 0.85` 时回退并将空闲副本纳入该前缀副本集；`RouteWithReason` 返回 `hit` / `fallback` / `miss` |
| `internal/gateway/gateway.go` | `handleCompletions` 从 JSON 提取 `prompt` 传给 `routeOrder(model, prompt, r.Header)`；暴露 `nano_gateway_prefix_routing_total{outcome="hit|fallback|miss"}`（当策略实现 `ReasonRouter` 接口时计数） |

## 3. Production Mapping（C7 §2 必填）

| nano 组件 | 生产对标（`file:line`） | 宿主进程 | 生产语言 | nano 语言 | 降级声明 |
|---|---|---|---|---|---|
| `PrefixAware` 256-char 块对齐前缀索引 | `repos/aibrix/pkg/plugins/gateway/algorithms/prefix_cache.go` + `pkg/utils/prefixcacheindexer/` | gateway | Go | Go | 用 `len(prompt) / 256` 字符块切片代替 BPE tokenizer（因 `nano-model` 为 1:1 char-level tokenizer）；若后续接入 BPE 模型必须同步引入分词器对齐，否则触发 `#31` 静默失配 |
| 有界负载回退 + 热点扩散 | `repos/aibrix/pkg/plugins/gateway/algorithms/load_balance.go:215` (`ApplyLoadImbalanceGate`)、`prefix_cache.go:50-51` (`prefix_match` / `least_request_fallback`) | gateway | Go | Go | 用进程内影子映射 + 2s Prometheus/scrape 指标做负载判定，无 ZMQ KV 事件反向同步（`BlockRemoved` 驱逐事件不回传网关）；影子过期后按最坏一次重算优雅降级，并靠 TTL/容量上限防无限膨胀 |
| `prefix_aware` vs `prefix_affinity` vs `least_queue` 指标 | `repos/aibrix/pkg/plugins/gateway/algorithms/prefix_cache.go:82-90` | gateway | Go | Go | 单 CounterVec `nano_gateway_prefix_routing_total{outcome}` 代替 5 个分指标 |

**降级声明三问总结**：砍掉了网关侧独立 BPE 分词器与引擎 ZMQ `BlockStored/Removed` 反向订阅；在 `nano-model`（1 char = 1 token）与 `kvcache_block_size = 256` 下对齐完全精确，且足以验证热点倾斜拐点与回退扩散；当引擎出现高频 LRU 驱逐（影子高度陈旧）或接入变长分词器时，需补齐 ZMQ KV 事件同步与同构 tokenizer。

## 4. 验证标准（C5）

- **LV1（`golang:1.27-bookworm` `--network none`）**：
  - `go vet ./... && go test -race ./...`（含新增单测）：
    1. 未超阈值时（`podA(q=1)` 持热点前缀、`podB(q=0)` 空闲，`diff=1 <= 2`）稳定命中 `podA`；
    2. 超阈值倾斜时（`podA(q=4)` vs `podB(q=0)`，`diff=4 > 2`）触发 `fallback` 选中 `podB`，且随后将 `podB` 纳入该前缀副本集；
    3. `podA` 高 KV 水位（`q=0, kv=0.90`）vs `podB(q=1, kv=0.30)` 触发 `fallback` 避开 KV 悬崖；
    4. `< 256` token 短 prompt 不入前缀索引，直接走 `least_queue`（对齐 `#31`）；
    5. `gateway` `/metrics` 正确统计 `nano_gateway_prefix_routing_total{outcome="hit|fallback|miss"}`。
- **LV2（`minikube -p nano-stack` 多副本实测）**：
  - 按 `#10` 显存预算前置，在单卡 `4GB` 3050 Ti 上同时拉起 **2 个 `nano-vllm-engine` 副本**（`--gpu-memory-utilization 0.30 --max-num-kvcache-blocks 64`）；
  - 发送高并发共享长前缀负载（`550` chars > `256` 块），对比 `least_queue` vs `prefix_affinity` vs `prefix_aware` 三组的网关路由分布（`nano_gateway_routed_total`）与端到端 TTFT/耗时，证明 `prefix_affinity` 全部塌缩到单副本（100%/0% 倾斜），而 `prefix_aware` 在保留前缀命中的同时将流量均衡扩散到双副本并显著收敛尾延迟。
