# platform/023 · 弹性网关四层背压控制面 TLA+ 形式化模型与容器化 TLC 验证

> **线**：platform（`nano-aibrix/formal/`）
> **分支 / worktree**：`feat/tla-elastic-gateway`（`.worktree/tla-elastic-gateway`，基于 `feat/pdd-formal-workflow`）
> **设计文档**：[doc/topics/tla_elastic_gateway.md](../../doc/topics/tla_elastic_gateway.md)
> **完整验证收据**：[nano-aibrix/formal/receipt.md](../../nano-aibrix/formal/receipt.md)

## 1. 关键决策（首场实战 `formal-dev` 工作流）

1. **严格按 `formal-dev` Mode A 四阶段执行**：
   - `formal-intent`：先签字锁定 `DC-01~DC-04` 与理解确认题 `Q1`（[intent.md](../../nano-aibrix/formal/intent.md)），把 Prefix Cache 与挂钟延迟明确划入 `Not Promised`。
   - `formal-model`：编写四层控制面模型 [ElasticLLMGateway.tla](../../nano-aibrix/formal/ElasticLLMGateway.tla) + 6 组 `.cfg` + [tcb.md](../../nano-aibrix/formal/tcb.md)；派发独立只读 Reviewer Subagent 审校（[review.md](../../nano-aibrix/formal/review.md)），修复全部问题后由 `check_formal_scope.py lock` 生成 SHA-256 冻结锁 [spec.lock.json](../../nano-aibrix/formal/spec.lock.json)。
   - `formal-verify`：在纯 CPU 离线容器 `nano-stack/verify:tla`（`eclipse-temurin:21-jre-alpine` + `tla2tools.jar v1.8.0`）内跑通全部 6 组 TLC 配置，输出 [verify_out.json](../../nano-aibrix/formal/verify_out.json)。
   - `formal-deliver`：通过 `check_formal_scope.py --stage deliver`（G1/G2/G3 零违规），归档 [receipt.md](../../nano-aibrix/formal/receipt.md)。
2. **安全乐观记账 vs 朴素清零**：将网关乐观记账拆分为 `InflightCount(p)`（按请求 `PodAdmit`/`PodReject503` 确认扣减）与 `unseenAdmitted[p]`（仅由 `SyncMetrics(p)` 吸收进 `obsKV[p]` 时清零），TLC 证明 `NoThunderingHerdBeyondDodge` 在 100 万状态内恒成立；开启 `BuggyResetOpt=TRUE` 时仅 `912` 状态即复现惊群越界反例。
3. **扩缩容盲区复现**：`MC_Liveness`（`AutoscalerSeesGWQ=TRUE`，关闭 `SYMMETRY`）证明 `EventualDrain` 与 `ScaleOutBreaksSaturation`；开启 `AutoscalerSeesGWQ=FALSE` 时 TLC 仅 6 步即打印“缩容归零后 `GWQueued` 永久卡死”反例。
4. **有界零抢占数学前提**：`MC_Preemption_Bounded`（`KVCap=6, Watermark=3, MaxDecode=1`）穷举 `383,302` 状态证明 `~preempted`；`MC_Preemption_Probe`（`Watermark=1, MaxDecode=2`）精准抓出 `NoPreemption` 反例。

## 2. 意外与独立 Reviewer 捕获的高价值缺陷

- **Builder–Reviewer 分离立大功**：独立只读 Reviewer 在跑 TLC 前一次性抓出 **3 个 BLOCKER + 7 个 WARNING**：
  1. 漏导入 `TLC` 模块导致 `Permutations` 未定义；
  2. 终止闲置态无 `AllTerminated` 自环导致 TLC 默认死锁检查误报，且劫持 `MC_Bug_AutoscalerBlindSpot` 使其未进活性检查器就中止（修复：主规约加 `AllTerminated`，保持 PASS 配置开启死锁检测，仅在 `MC_Bug_AutoscalerBlindSpot.cfg` 设 `CHECK_DEADLOCK FALSE`）；
  3. **`NoThunderingHerdBeyondDodge` 参数空洞**：初稿 `|Reqs|=3 < L2Dodge=4` 使该不变式恒真（典型 Vibe Verification 隐患！），收紧为 `L2Dodge=2` 后变成非空洞强约束；
  4. `NoRetryAfterStream` 补强了 `reqOwner'` 不可变性检查，`Preempt` 补强了非自抢占条件并将 `FinishReq` 升级为强公平性 `SF_vars`；
  5. **架构级前置发现（`TCB-04`）**：`nano-vllm/nanovllm/server.py:submit()` 仅检查已分配 KV 而把块分配延迟到 `scheduler._schedule_prefill()`，当 `max_waiting_seqs > 1` 时并发请求可能越过 watermark——已记入 `tcb.md` 作为后续 Go/Python 实现 Topic 的必补不变量。
- **TLC 2026 输出格式与 trace 清理**：`tla2tools.jar v1.8.0`（内含 TLC2 2026.12.16）将违反的时序属性名直接打印在 `Error: Temporal properties <names> were violated.` 中且默认写出 `*_TTrace_*.tla`；更新 `verify_tla.py` 正则并在 `finally` 清理临时 trace（全程未改动任何锁定规约文件）。
- **TCB Go 复核意外**：`go test -race ./...` 期间观测到与本 Topic 无关的既有 `TestV9SessionAffinity`（`gateway_test.go:328`）因随机端口排序硬编码偶发失败；`TCB-01/02/03` 全部对应包与 SSE 单测均实测通过。

## 3. 验证结论（C5 LV1 — 纯 CPU 离线容器）

- **TLC 全量验证**（`docker run --rm --network none ... nano-stack/verify:tla python3 verify_tla.py`）：
  - `MC_Safety`：`PASS`（`1,001,518` states / `193,812` distinct, `3.131s`）
  - `MC_Liveness`：`PASS`（`8,642` states / `2,542` distinct, `1.560s`）
  - `MC_Preemption_Bounded`：`PASS`（`383,302` states / `76,187` distinct, `1.954s`）
  - `MC_Preemption_Probe`：`CAUGHT (NoPreemption)`（`29,554` states, `1.186s`）
  - `MC_Bug_StaleReset`：`CAUGHT (NoThunderingHerdBeyondDodge)`（`912` states, `0.847s`）
  - `MC_Bug_AutoscalerBlindSpot`：`CAUGHT (EventualDrain and ScaleOutBreaksSaturation)`（`9,562` states, `1.317s`）
- **机械门禁**（`check_formal_scope.py --stage deliver`）：
  - `VERIFY_JSON {"gate": "check_formal_scope", "mutant_count": 3, "pass": true, "spec_count": 7, "stage": "deliver", "tcb_count": 4, "violations": []}`
- **TCB Go 实证复核**：`internal/pool`、`internal/autoscaler`、`internal/strategy` 及 `TestSSEPreStream503Failover` / `TestSSEStreamingNoBufferAndLongDuration` 全绿。

本 Topic 完成，待回写甘特图
