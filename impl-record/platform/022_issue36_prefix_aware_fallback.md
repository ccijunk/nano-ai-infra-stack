# platform/022 · issue-36：`prefix_aware` 有界负载回退与双副本热点倾斜 LV2 实测

- **日期**: 2026-11-22
- **线**: platform
- **相关设计**: [doc/topics/issue36_prefix_aware_fallback.md](../../doc/topics/issue36_prefix_aware_fallback.md)、[issue #36](https://github.com/ccijunk/nano-ai-infra-stack/issues/36)、[issue #30](https://github.com/ccijunk/nano-ai-infra-stack/issues/30)、[issue #31](https://github.com/ccijunk/nano-ai-infra-stack/issues/31)

## 交付与决策

1. **256-token 块对齐 + 副本集扩散型 `prefix_aware`（[strategy.go](../../nano-aibrix/internal/strategy/strategy.go)、[prefix_aware.go](../../nano-aibrix/internal/strategy/prefix_aware.go)）**：
   - `RouteRequest` 新增 `Prompt string` 与 `ReasonRouter`（返回 `hit|fallback|miss`）；注册 `prefix_aware`（`DefaultQueueImbalanceThreshold = 2.0`）与纯亲和对照组 `prefix_affinity`（`+Inf`）。
   - 对齐 `nano-vllm` `kvcache_block_size = 256`（`#31`），`<256` token 短 prompt 不入前缀索引直接按负载分发；长 prompt 按 256 块累计 FNV-1a 哈希做最长前缀匹配。
   - 当亲和副本发生过载或接近 KV 悬崖（`kv >= 0.85`）时回退至 `bestLoad` 并将其纳入该前缀副本集，使热点前缀按负载需求扩散到多副本。
2. **Continuous Batching 在途批负载感知（LV2 实测发现并修复）**：
   - 首轮 LV2 实测发现 `nano-vllm`（`max_num_seqs=512`）下并发请求立即从 `waiting` 进入 `running`，仅看 `nano_queue_depth` 无法暴露热副本的在途负载倾斜。
   - 随即将负载口径升级为 `effectiveLoad = nano_queue_depth + nano_running_batch`（`nano_running_batch` 缺省按 0 回退兼容旧单测），对应生产 AIBrix `ApplyLoadImbalanceGate`（`load_balance.go:205`）统计 running-request load 的做法。
3. **网关指标观测（[gateway.go](../../nano-aibrix/internal/gateway/gateway.go)）**：
   - `handleCompletions` 提取 `prompt` 传入策略层，并暴露 `nano_gateway_prefix_routing_total{strategy,outcome}`。

## 验收证据

- **LV1（`golang:1.27-bookworm` `--network none` `go vet ./... && go test -race`）**：
  - `internal/strategy` **12/12 passed (`1.007s`)**，含 `TestPrefixAwareHitFallbackAndReplicaWarmup`、`TestPrefixAwareKVCliffAndShortPromptAlignment`（覆盖轻度倾斜保留命中、重度队列/在途批倾斜触发 `fallback` + 副本扩散、`kv>=0.85` 避让、`<256` 短 prompt 跳过及 `prefix_affinity` 对照）。
  - `internal/gateway` 新增 `TestGatewayPrefixRoutingMetrics`（验证 `miss=1, hit=1, fallback=1`）及全部 SSE/no-upstream 用例全绿（`1.212s`）。
- **LV2（`minikube -p nano-stack`，单卡 4GB 3050 Ti 同开 2 个 `nano-vllm-engine` GPU 副本 `--gpu-memory-utilization 0.30 --max-num-kvcache-blocks 64`，160 并发共享 630-char 前缀请求 / `concurrency=20` / `max_tokens=160` / `200 OK = 160/160`）**：
  - **`prefix_affinity`（无界对照组）**：路由 `10.244.0.163:8000 = 160` vs `10.244.0.162:8000 = 1`（热点塌缩至单副本），`elapsed_s = 12.996s`、`throughput = 12.31 req/s`、`p50 = 0.9307s`、`p95 = 5.5226s`、`p99 = 5.7877s`。
  - **`prefix_aware`（有界回退 + 副本扩散）**：触发 `fallback = 1` 后迅速扩散到双副本（`hit = 158, miss = 2`），路由分布 **`10.244.0.162:8000 = 89` vs `10.244.0.163:8000 = 72`**，`elapsed_s = 7.903s`（-39.2%）、`throughput = 20.24 req/s`（**+64.4%**）、`p50 = 0.7679s`、`p95 = 2.031s`（-63.2%）、`p99 = 2.3854s`（**-58.8%**）。

## 教训

- **Continuous Batching 下 `queue_depth` 盲区**：若只采集 `waiting` 队列深度，高 `max_num_seqs` 引擎会把积压全吞进 `running` batch，导致网关以为热副本 `queue_depth=0` 而拒绝回退；必须叠加 `nano_running_batch` 才能在字节级/批级反映真实负载。
- **测试语料词表约束**：tiny-shakespeare 字符表不含多数标点/数字，`loadgen` 类压测构造唯一尾缀必须限定在 `[a-z .]`，否则 400 OOV 会污染吞吐结论（本次修正为 `chr(ord('a') + i % 26)` 后达成 160/160 `200 OK`）。
