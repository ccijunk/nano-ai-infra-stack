# TCB Sign-Off & Model-to-Source Mapping · Elastic LLM Gateway

> **阶段**：Stage 2 (`formal-model`)
> 凡被 `ElasticLLMGateway.tla` **假设成立、但 TLC 无法检查**的外部组件与真实代码边界，全部登记于下表并绑定实证测试。

---

## 1. Trusted Computing Base (TCB) 签字表

| TCB-ID | 组件 / 边界 | 模型假设契约 | 若假设失效会打破哪条保证 | 绑定的实证测试（Given/When/Then） | 状态 |
|---|---|---|---|---|---|
| `TCB-01` | Informer Pod Readiness 与异步指标抓取（`nano-aibrix/internal/pool/informer.go:180-236,270-337`） | 非 Ready / Terminating Pod 不进入路由池；`/metrics` 刷新失败时退避而非伪造 0 负载 | `NoDispatchToUnready`、`NoThunderingHerdBeyondDodge` | `nano-aibrix/internal/pool::TestInformerExcludesNotReadyAndTerminating`, `TestInformerScrapeUpdatesAndBacksOff` | `verified` |
| `TCB-02` | Gateway 503 仅在首 SSE chunk 前重试（`nano-aibrix/internal/gateway/gateway.go:285-355`） | `streamSSE` 写出首行后永不回到 failover 循环；pre-stream 503 换机重试 | `NoRetryAfterStream`、`SingleOwner` | `nano-aibrix/internal/gateway::TestSSEPreStream503Failover`, `TestSSEStreamingNoBufferAndLongDuration` | `verified` |
| `TCB-03` | Autoscaler `ActiveStreamGuard` 缩容否决与安全排空（`nano-aibrix/internal/autoscaler/reconcile.go:60-71,185-218`） | `RunningBatch > 0` 或 `ActiveStreams > 0` 时否决缩容；存在无上游需求时保底 `desired >= 1`（注：模型 `ScaleIn` 抽象为目标 Pod 级安全排空，不建模 K8s 缩容与 TCP 在途包的 TOCTOU 竞态） | `ActiveStreamGuardSafety`、`EventualDrain` | `nano-aibrix/internal/autoscaler::TestReconcileGuardVeto`, `TestReconcileDemandFloorFromZero` | `verified` |
| `TCB-04` | Engine L4 KV Watermark 准入预留与 `preempt()` 释放块（`nano-vllm/nanovllm/server.py:111-128`, `scheduler.py:53,104-109`） | 入口 `kv_utilization >= watermark` 返回 503；`preempt()` 完整归还序列 KV 块。**重要抽象声明**：当前 `server.py:submit()` 仅检查已分配 KV 而把块分配延迟到 `scheduler._schedule_prefill()`（`max_waiting_seqs > 1` 时存在多请求并发越过 watermark 缺口），模型 `PodAdmit` 假设准入即预留 1 prompt 块（记为后续实现 Topic 必补不变量）；`ReAdmitPreempted` 按 1 块抽象重算而非 `1 + reqDecoded` 全量块 | `KVBounded`、`KVAccountingExact`、`NoPreemption`（有界前提） | `nano-vllm/tests/test_issue35_mixed_cliff.py::test_kv_preemption_cliff_and_watermark_guard` | `verified` |

---

## 2. Model-to-Source 映射表（C7 Production Mapping）

| TLA+ 变量 / 动作 | 本仓库代码（`file:line`） | 生产参照（`repos/...`） | 宿主进程 / 语言 | 降级与抽象说明 |
|---|---|---|---|---|
| `ScaleOut` / `ScaleIn` + `ActiveStreamGuardSafety` | `nano-aibrix/internal/autoscaler/reconcile.go:60-71,161-224` | `repos/aibrix/pkg/controller/podautoscaler/workload_scale.go:212` | autoscaler / Go | 4 状态抽象 Pod 冷启动/退出；`GWQueued` 为目标态扩展；`ScaleIn` 抽象为已隔离在途流量的安全排空 |
| `SyncMetrics` + `obsKV` / `obsQ` | `nano-aibrix/internal/pool/informer.go:180-236,270-337` | `repos/aibrix/pkg/cache/informers.go:69-95` | gateway / Go | 非确定性抓取模拟 500ms 延迟；刻意拆分 `obsKV` 与 `podKV` |
| `RouteFromGW` + `unseenAdmitted` / `InflightCount` + `podCooldown` | `nano-aibrix/internal/strategy/least_queue.go:29-53`、`gateway/gateway.go:244-313` | `repos/aibrix/pkg/plugins/gateway/algorithms/router.go` | gateway / Go | 目标态 L2 乐观记账与 L3 中央队列；不含 Prefix Cache 哈希亲和 |
| `PodAdmit` / `PodReject503` / `DecodeStep` / `Preempt` | `nano-vllm/nanovllm/server.py:111-128`、`scheduler.py:53,63-109` | `repos/vllm/vllm/v1/core/sched/scheduler.py:761-785,1853` | EngineCore / Python | 1-block 抽象单位（`KVCap=6`）；准入即预留 prompt 块（强于当前 `server.py` 延迟分配）；仅建 recompute 不建 swap |
