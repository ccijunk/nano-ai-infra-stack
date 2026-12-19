# Topic · 弹性网关四层背压控制面 TLA+ 形式化模型与容器化 TLC 验证

> **归属**：platform 线（`nano-aibrix/formal/`）
> **工作流**：首场实战演练 `.agents/skills/formal-dev/`（Mode A 正向 PDD + TLA+/TLC 后端）
> **意图签字**：[nano-aibrix/formal/intent.md](../../nano-aibrix/formal/intent.md)（`DC-01~DC-04` + Q1 已于 2026-12-19 签字）

## 1. what / why

单机 vLLM 背压（watermark + 有限队列 + 503）要与弹性网关、异步指标抓取和自动扩缩容接成闭环，必须将排队与流控上移至网关层，形成严格递增的四层防线：**L1 提前扩容 < L2 单机避让 < L3 中央队列缓冲 < L4 单机 503 熔断**。

但在分布式异步环境下，仅靠自然语言方案极易漏掉三类隐蔽并发 Bug：
1. **陈旧快照惊群竞态**：Prometheus / Informer 抓取存在延迟，若网关在 `SyncMetrics` 时把乐观在途计数 `optInflight` 朴素清零，已发出但尚未被快照捕获的在途请求会从记账中消失，导致瞬间超额派发击穿 `L2Dodge`。
2. **扩缩容盲区死锁**：引入 L3 中央队列保护后端后，vLLM 侧 KV/队列被压在低位；若 L1 扩缩容漏看 `GWQueued`，系统会在所有 Pod 饱和且请求永久积压在网关时拒绝扩容。
3. **流式半路重试与错误缩容**：SSE 已吐出首 token 后不得再换机重试；L1 缩容不得杀死仍有在途/流式请求的 Pod。

本 Topic 在 `nano-aibrix/formal/` 落地完整的 TLA+ 控制面模型 `ElasticLLMGateway.tla` 与容器化 TLC 离线验证套件，在动 Go 代码前先用纯 CPU 穷举验证控制面正确性并机械复现两类经典并发反例。

## 2. 接口签名与产物布局

`nano-aibrix/formal/`：
- `intent.md`：Stage 1 签字意图、决策卡与 Guarantee Edges
- `tcb.md`：TCB 签字表与 C7 Production Mapping
- `review.md`：独立只读 Reviewer 审校报告（Builder–Reviewer 分离）
- `ElasticLLMGateway.tla`：四层背压状态机、安全性不变式、动作属性与活性公式
- 6 组模型检测配置：
  - `MC_Safety.cfg`（`SYMMETRY`，预期 `PASS`）
  - `MC_Liveness.cfg`（关闭 `SYMMETRY`，`WF_vars`，预期 `PASS`）
  - `MC_Preemption_Bounded.cfg`（`MaxDecode=1, Watermark=2`，验证严格零抢占，预期 `PASS`）
  - `MC_Preemption_Probe.cfg`（`MaxDecode=2, Watermark=1`，预期 `FAIL` 抓出最短抢占反例）
  - `MC_Bug_StaleReset.cfg`（`BuggyResetOpt=TRUE`，预期 `FAIL` 抓出 `NoThunderingHerdBeyondDodge` 违规）
  - `MC_Bug_AutoscalerBlindSpot.cfg`（`AutoscalerSeesGWQ=FALSE`，预期 `FAIL` 抓出 `ScaleOutBreaksSaturation` 活性死循环）
- `spec.lock.json`：`check_formal_scope.py lock` 生成的 SHA-256 冻结锁
- `Dockerfile.tla` + `verify_tla.py`：C5 容器化 TLC 执行器，输出 `verify_out.json` 与单行 `VERIFY_JSON`
- `receipt.md`：Verification Receipt 收据

## 3. Production Mapping（C7 §2 必填）

| TLA+ 模型元素 | `nano-ai-infra-stack` 代码（`file:line`） | 生产参照（`repos/...`） | 宿主进程 / 语言 | 降级与抽象声明 |
|---|---|---|---|---|
| `podState` (`off/booting/ready/draining`) + `ScaleOut`/`ScaleIn` | `nano-aibrix/internal/autoscaler/reconcile.go:60-71,161-224` | `repos/aibrix/pkg/controller/podautoscaler/workload_scale.go:212` | autoscaler / Go | 用 4 状态抽象 K8s Pod 冷启动与优雅退出；省略 KPA 滑动窗口时间轴，聚焦 `ActiveStreamGuard` 与 `GWQueued` 需求可见性 |
| `obsKV` / `obsQ` + `SyncMetrics(p)` | `nano-aibrix/internal/pool/informer.go:180-236,270-337` | `repos/aibrix/pkg/cache/informers.go:69-95` | gateway / Go | 非确定性异步抓取模拟 500ms 延迟；拆分真实 `podKV` 与陈旧 `obsKV` 暴露惊群竞态 |
| `inFlightSet` / `optInflight` + `RouteFromGW` + `podCooldown` | `nano-aibrix/internal/strategy/least_queue.go:29-53`、`gateway/gateway.go:244-313` | `repos/aibrix/pkg/plugins/gateway/algorithms/router.go` | gateway / Go | 建模目标态 L2 乐观记账 + L3 中央队列（待后续 Go 实现 Topic 落地）；不含 Prefix Cache 哈希亲和 |
| `PodAdmit` / `PodReject503` / `DecodeStep` / `Preempt` | `nano-vllm/nanovllm/server.py:104-128`、`engine/scheduler.py:63-109` | `repos/vllm/vllm/v1/core/sched/scheduler.py:761-785,1853` | EngineCore / Python | 1 block 粒度小整数 KV 池（`KVCap=6`）；仅建 recompute 抢占不建 swap-to-CPU；不建模挂钟耗时 |

**降级声明三问总结**：砍掉了真实 token/挂钟分布、Prefix 哈希表与 KPA 滑动窗，保留了异步指标抓取、乐观在途记账、中央队列/重试、流式边界、主动缩容否决与单机抢占全部核心状态转移；在 2 Pod / 3 Req / `KVCap=6` 尺度下足以穷举暴露竞态与活锁；定量阈值调优与 P99 延迟需由后续 SimPy 仿真与 LV2 集群压测覆盖。

## 4. 验证标准（C5 LV1 — 纯 CPU 离线容器）

- **首次构建验证镜像**：
  ```bash
  docker build -f nano-aibrix/formal/Dockerfile.tla -t nano-stack/verify:tla nano-aibrix/formal
  ```
- **LV1-a 离线执行 TLC 全量 6 组配置**：
  ```bash
  docker run --rm --network none \
    -v "$PWD":/w -w /w/nano-aibrix/formal \
    nano-stack/verify:tla python3 verify_tla.py
  ```
  判据：退出码 `0`，stdout 打印 `VERIFY_JSON {"backend": "tlc", "pass": true, ...}`，3 组正常配置全 `PASS`，3 组 Mutant/Probe 配置全部触发**目标性质**反例（`caught: true`）。
- **LV1-b 机械门禁验收（Stage 3 & Stage 4）**：
  ```bash
  docker run --rm --network none \
    -v "$PWD":/w -w /w \
    nano-stack/base:py312-slim \
    python3 .agents/skills/formal-dev/scripts/check_formal_scope.py check \
      --base-dir nano-aibrix/formal \
      --lock-file nano-aibrix/formal/spec.lock.json \
      --stage deliver \
      --verify-json nano-aibrix/formal/verify_out.json \
      --receipt nano-aibrix/formal/receipt.md
  ```
  判据：退出码 `0`，G1/G2/G3 零违规。
- **LV1-c 既有 TCB 实证测试复核**：
  ```bash
  docker run --rm --network none \
    -v "$PWD":/w -w /w/nano-aibrix \
    -v "$PWD/.cache/go-mod":/go/pkg/mod \
    golang:1.27-bookworm go test -race ./...
  ```
  判据：全部 Go 单测通过（覆盖 `TCB-01`~`TCB-03` 实证绑定）。
