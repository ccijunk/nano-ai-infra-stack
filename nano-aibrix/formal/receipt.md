# Verification Receipt · Elastic LLM Gateway 四层背压控制面（TLA+）

> **阶段**：Stage 4 (`formal-deliver`) — 评审者先看本收据与 [intent.md](intent.md)，再按需抽查模型细节。
> **冻结锁**：[spec.lock.json](spec.lock.json)（7 个规约文件 SHA-256 冻结，由 `check_formal_scope.py` 验证 Statement-Preservation 未被篡改）
> **独立审校**：[review.md](review.md)（独立只读 Subagent 捕获并消清 3 BLOCKER + 7 WARNING）

---

## 1. Formally Proved / Model-Checked（已形式化验证）

全部运行于离线纯 CPU 容器 `nano-stack/verify:tla`（`--network none`，TLC2 Version `2026.12.16`）：

| 配置 | 验证性质 | 状态数（总 / 去重） | 耗时 | 模型界限 | 结论 |
|---|---|---:|---:|---|---|
| `MC_Safety` | `TypeOK`, `KVBounded`, `SingleOwner`, `KVAccountingExact`, `NoDispatchToUnready`, `ActiveStreamGuardSafety`, `RetryBudgetRespected`, `NoThunderingHerdBeyondDodge`, `NoRetryAfterStream` | `1,001,518` / `193,812` | `3.131s` | `Pods=2, Reqs=3, KVCap=6, Watermark=1, L2Dodge=2, MaxDecode=2`（`SYMMETRY`） | `PASS` |
| `MC_Liveness` | `TypeOK`, `KVBounded`, `SingleOwner`, `ActiveStreamGuardSafety`, `NoThunderingHerdBeyondDodge`, `NoRetryAfterStream`, `EventualDrain`, `ScaleOutBreaksSaturation` | `8,642` / `2,542` | `1.560s` | `Pods=2, Reqs=2, KVCap=4, Watermark=1, L2Dodge=1, MaxDecode=1`（关 `SYMMETRY`，`Fairness` + `SF_vars(FinishReq)`） | `PASS` |
| `MC_Preemption_Bounded` | `TypeOK`, `KVBounded`, `NoPreemption`（`~preempted`） | `383,302` / `76,187` | `1.954s` | `Pods=2, Reqs=3, KVCap=6, Watermark=3, MaxDecode=1`（`SYMMETRY`） | `PASS` |

---

## 2. Empirically Checked（实证检验：Mutant 必红 + TCB 测试）

### 2.1 Anti-Vibe-Verification（3 组 Mutant / Probe 全部捕获目标反例）

| Mutant / Probe | 故意注入的缺陷 / 违背前提 | 目标捕获性质 | 实际结果 | 状态数 / 耗时 |
|---|---|---|---|---|
| `MC_Preemption_Probe` | `Watermark=1, MaxDecode=2`（预留不足覆盖在途 decode 增长） | `NoPreemption` | `CAUGHT (NoPreemption)` | `29,554` / `1.186s` |
| `MC_Bug_StaleReset` | `BuggyResetOpt=TRUE`（`SyncMetrics` 朴素清零 `optInflight`） | `NoThunderingHerdBeyondDodge` | `CAUGHT (NoThunderingHerdBeyondDodge)` | `912` / `0.847s` |
| `MC_Bug_AutoscalerBlindSpot` | `AutoscalerSeesGWQ=FALSE`（L1 扩缩容漏看 L3 中央队列） | `EventualDrain`, `ScaleOutBreaksSaturation` | `CAUGHT (EventualDrain and ScaleOutBreaksSaturation)` | `9,562` / `1.317s` |

### 2.2 既有真实代码测试与反例说明

- 本 Topic 为纯控制面形式化模型验证（尚未修改 Go/Python 业务代码），因此无新的意外实现反例；但独立审校在 `TCB-04` 标记了一项**架构级前置发现**：当前 `nano-vllm/nanovllm/server.py:submit()` 仅检查已分配 KV 而把块分配延迟到 `scheduler._schedule_prefill()`（`max_waiting_seqs > 1` 时并发请求可能越过 watermark），已记为后续实现 Topic 的强制不变量。
- Go 侧既有 TCB 实证测试（离线容器 `golang:1.27-bookworm --network none`）：
  - `internal/pool`（`TCB-01`）、`internal/autoscaler`（`TCB-03`）、`internal/strategy`、`internal/metrics`、`cmd/*`：`go test -race` 全部通过；
  - `internal/gateway`（`TCB-02`）：`go test -race -v ./internal/gateway -run "TestSSEPreStream503Failover|TestSSEStreamingNoBufferAndLongDuration"` 全部通过（`1.115s`）；另备注：全包 `go test -race ./...` 期间观测到与本 Topic 无关的既有 `TestV9SessionAffinity`（`gateway_test.go:328`）因随机端口排序硬编码偶发失败（未在本 Topic 改动 Go 代码）。

---

## 3. Trusted Boundaries (TCB)

| TCB-ID | 假设摘要 | 绑定实证测试 | 状态 |
|---|---|---|---|
| `TCB-01` | Informer 过滤非 Ready/Terminating Pod；抓取失败退避不伪造 0 负载 | `nano-aibrix/internal/pool::TestInformerExcludesNotReadyAndTerminating`, `TestInformerScrapeUpdatesAndBacksOff` | `verified` |
| `TCB-02` | Gateway 仅在首 SSE chunk 前对 503 重试，流式开始后绝不回退 | `nano-aibrix/internal/gateway::TestSSEPreStream503Failover`, `TestSSEStreamingNoBufferAndLongDuration` | `verified` |
| `TCB-03` | Autoscaler `ActiveStreamGuard` 在活跃批次/流期间否决缩容；无上游需求保底拉起 | `nano-aibrix/internal/autoscaler::TestReconcileGuardVeto`, `TestReconcileDemandFloorFromZero` | `verified` |
| `TCB-04` | Engine L4 Watermark 准入拒单与 `preempt()` 释放 KV 块（含延迟分配前置声明见 `tcb.md`） | `nano-vllm/tests/test_issue35_mixed_cliff.py::test_kv_preemption_cliff_and_watermark_guard` | `verified` |

---

## 4. Not Promised / Guarantee Edges（明确不承诺）

- 不承诺具体线上定量参数（如 `--watermark 0.15`、`L2=0.75`）对特定流量分布的统计抢占率或 SLO。
- 不承诺真实挂钟延迟、GPU 60s 冷启动期间的 P99 TTFT 或吞吐量（交由后续 SimPy 仿真器与 LV2 压测验证）。
- 不承诺 Prefix Cache 哈希命中率或 K8s API Server / 网络分区下的 Byzantine 容错。
- 不承诺无界生成长度下的零抢占，亦不覆盖 K8s 缩容与 TCP 在途 HTTP 包之间的底层 TOCTOU 竞态。

---

## 5. 机器可读证据（C5 R4）

- TLC 汇总：[verify_out.json](verify_out.json)
- `verify_tla.py` 输出：`VERIFY_JSON {"backend": "tlc", "pass": true, ...}`（6/6 全通过）
- `check_formal_scope.py --stage deliver`：`VERIFY_JSON {"gate": "check_formal_scope", "mutant_count": 3, "pass": true, "spec_count": 7, "stage": "deliver", "tcb_count": 4, "violations": []}`
