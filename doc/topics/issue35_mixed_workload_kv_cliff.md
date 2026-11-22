# issue-35 · 长短上下文混跑下的 Prefill HoL 阻塞与 KV 抢占悬崖治理

> 来源：[issue #35](https://github.com/ccijunk/nano-ai-infra-stack/issues/35)。
> 归属 engine 线（`nano-vllm`）+ platform 线（`nano-aibrix/internal/strategy`）。

## 1. what / why

在 MaaS 多租户混跑场景中，长 Prompt 请求与短对话请求共享同一套推理引擎与 KV 池时存在两类典型性能悬崖：

1. **Prefill Head-of-Line（HoL）阻塞**：`nano-vllm/nanovllm/engine/scheduler.py` 采用严格的 prefill 优先调度（只要 `waiting` 非空即返回 `is_prefill=True` 跳过全部 `running` decode），叠加默认 `max_num_batched_tokens = 16384`，导致连续长 Prompt 到达时在途请求的 decode 步被完全饥饿，TPOT P99 急剧放大。
2. **KV 抢占悬崖（Preemption Cliff）**：
   - 默认 `gpu_memory_utilization = 0.8` 在 1.5M 参数 nano 模型上分配 ~20,705 个 KV blocks（约 5.3M tokens），掩盖了生产模型的 KV 水位压力；需要可配置的 KV 块预算上限（`--max-num-kvcache-blocks`）以复现真实显存受限场景（同时满足 `#10` 多副本显存预算前置）。
   - 当 KV 耗尽时，`Scheduler.preempt()` 直接释放整条序列的 KV 并退回 `waiting` 走全量 recompute，而网关 `least_queue` 只看 `nano_queue_depth` 不看 `nano_kv_cache_utilization`，引擎准入也只看 `max_waiting_seqs`，导致高 KV 副本继续接流量并陷入级联重算。

## 2. 接口签名与改动

### 2.1 Engine 线（`nano-vllm`）

| 位置 | 变化 |
|---|---|
| `nanovllm/config.py` `Config` | 新增 `max_num_kvcache_blocks: int = 0`（`>0` 时限制全池分配块数上限）与 `schedule_policy: str = "prefill_first"`（支持 `"prefill_first"` \| `"interleave"`） |
| `nanovllm/engine/model_runner.py` `allocate_kv_cache` | 当 `config.max_num_kvcache_blocks > 0` 时对 `config.num_kvcache_blocks` 取 `min(..., config.max_num_kvcache_blocks)` |
| `nanovllm/engine/scheduler.py` `Scheduler` | 新增 `self.num_preemptions: int = 0` 在 `preempt()` 递增；`schedule()` 支持 `interleave` 策略（当 `waiting` 与 `running` 同时非空且上一拍为 prefill 时，优先调度一拍 decode，将长 prefill 的 chunk 间 decode 饥饿上界收敛为 1 个 chunk） |
| `nanovllm/server.py` | 暴露 `nano_preemptions_total` Counter；`EngineService` 新增 `kv_admission_watermark: float = 1.0`（`<1.0` 且 `kv_utilization >= watermark` 时对新 `submit()` 抛 `OverloadedError` 返回 `503 engine_overloaded`）；CLI 暴露 `--max-num-batched-tokens`、`--max-num-kvcache-blocks`、`--schedule-policy`、`--kv-admission-watermark` |

### 2.2 Platform 线（`nano-aibrix`）

| 位置 | 变化 |
|---|---|
| `internal/strategy/strategy.go` | 新增 `KVUtilMetric = "nano_kv_cache_utilization"` 与 `KVWatermark = 0.85`、`KVPenalty = 1000.0` |
| `internal/strategy/least_queue.go` | 评分引入高 KV 水位惩罚：当 `nano_kv_cache_utilization >= KVWatermark` 时叠加 `KVPenalty`，使接近抢占悬崖的副本（即使 `queue_depth == 0`）让位于健康副本；保持缺指标 `+Inf` 与 `Addr` 确定性 tie-break 不变 |

## 3. Production Mapping（C7 §2 必填）

| nano 组件 | 生产对标（`file:line`） | 宿主进程 | 生产语言 | nano 语言 | 降级声明 |
|---|---|---|---|---|---|
| `Scheduler` decode-prefill `interleave` + `max_num_batched_tokens` | `repos/vllm/vllm/v1/core/sched/scheduler.py:761-785`（先调度 `running` 再吃 `token_budget` 做 chunked prefill） | EngineCore | Python | Python | `nano-vllm` 的 `ModelRunner` 分离 `prepare_prefill`/`prepare_decode`，无法同 batch 混跑 prefill token 与 decode token，因此用 step 级奇偶交替（1 chunk prefill ↔ 1 decode step）模拟混合调度；当每拍 decode 数极小且 chunk 很大时，chunk 本身耗时仍计入单步延迟上界 |
| `Scheduler.num_preemptions` + KV 水位准入保护 | `repos/vllm/vllm/v1/core/sched/scheduler.py:1853,1870`、`v1/metrics/loggers.py:753` (`vllm:num_preemptions`) | EngineCore / API server | Python | Python | 仅做 recompute 抢占与入口 `503` 水位保护，不做 swap-to-CPU；在单副本且无备用副本时 `503` 会直接暴露给客户端（需要网关重试或扩容配合） |
| `LeastQueue` 高 KV 水位惩罚 | `repos/aibrix/pkg/plugins/gateway/algorithms/router.go` + `vllm:kv_cache_usage_perc` 路由权重 | gateway | Go | Go | 使用固定水位阈值 `0.85` + 常数惩罚 `1000.0`（而非连续多维加权拟合）；假设单卡 KV 接近 `0.85` 均属于高风险区，模型长度分布极端异构时需把阈值做成按模型配置 |

**降级声明三问总结**：砍掉了同 batch prefill+decode 混合 kernel 与 swap 抢占，用 step 交替 + `503` 水位保护 + 固定 KV 惩罚代替；nano 尺度下足以准确复现 HoL 饥饿、Preemption Cliff 与网关避让三条核心机制；在单副本高并发或超异构 KV 分布下需引入动态阈值与弹性扩容。

## 4. 验证标准（C5）

- **LV1（容器内离线）**：
  - `nano-vllm`（`nano-stack/engine:vllm` `--gpus all --network none`）：
    1. **HoL 对比**：连续长 Prompt（`600` tokens）注入期间测量并发短请求（`max_tokens=48`）最大单步间隔 / TPOT P99，验证 `interleave + max_num_batched_tokens=128` 显著低于 `prefill_first + 16384`。
    2. **KV 抢占悬崖对比**：`max_num_kvcache_blocks=8` 下并发投入超预算请求，验证 `kv_admission_watermark=1.0` 触发 `num_preemptions > 0`，而开启 `kv_admission_watermark=0.75` 时实现 `num_preemptions == 0` 且超额请求收到 `503 engine_overloaded`。
  - `nano-aibrix`（`golang:1.27-bookworm` `--network none`）：`go test -race ./...` 验证 `least_queue` 在 Pod A（`queue=0, kv=0.90`）与 Pod B（`queue=1, kv=0.30`）之间优先选择 Pod B。
- **LV2（`minikube -p nano-stack`）**：
  - 重建并加载 `nano-stack/engine:vllm` 与 `nano-stack/gateway:t5`；在集群内实测默认 `prefill_first` vs 调优 `interleave` 长短混跑 TPOT/端到端 P99 对比，以及受限 KV 下 `503` failover / `nano_preemptions_total` 观测。
