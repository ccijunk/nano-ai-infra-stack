# platform/021 · issue-35：`least_queue` 引入高 KV 水位惩罚（避让抢占悬崖）

- **日期**: 2026-11-22
- **线**: platform
- **相关设计**: [doc/topics/issue35_mixed_workload_kv_cliff.md](../../doc/topics/issue35_mixed_workload_kv_cliff.md)、[issue #35](https://github.com/ccijunk/nano-ai-infra-stack/issues/35)

## 交付与决策

- [strategy.go](../../nano-aibrix/internal/strategy/strategy.go) 新增 `KVUtilMetric = "nano_kv_cache_utilization"`、`KVWatermark = 0.85`、`KVPenalty = 1000.0`。
- [least_queue.go](../../nano-aibrix/internal/strategy/least_queue.go) 将 `queueDepth` 升级为 `podScore`：保留缺 `nano_queue_depth` 惩罚 `+Inf`（issue #1）与 `Addr` 确定性 tie-break；当副本 `nano_kv_cache_utilization >= 0.85` 时叠加 `KVPenalty`，避免网关向即将触发抢占重算的副本继续分配新请求（即使其 `queue_depth == 0`）。

## 验收证据

- **LV1（`golang:1.27-bookworm` `--network none` `go vet ./... && go test -race -v ./internal/strategy/...`）**：10/10 passed（`1.008s`），含新增 `TestLeastQueueAvoidsHighKVWatermark`（`p1(queue=0, kv=0.90)` vs `p2(queue=2, kv=0.30)` 稳定选中 `p2`）。
- **镜像构建**：重建 `nano-stack/gateway:t5`（`55c743a04185`）载入 `minikube -p nano-stack` 并滚动上线，配合 `engine:vllm` 完成 LV2 SSE 混跑验证。
