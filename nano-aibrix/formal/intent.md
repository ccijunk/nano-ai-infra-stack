# Intent · Elastic LLM Gateway 四层背压控制面（TLA+ 形式化模型）

> **阶段**：Stage 1 (`formal-intent`)
> **模式**：Mode A（正向 PDD）
> **后端**：`TLA+ / TLC`（参考 `.agents/skills/formal-dev/references/backends/tla.md`）
> **状态**：`SIGNED (2026-12-19)`

---

## 1. Rough Work（顶部活草稿图）

### 1.1 四层背压与弹性扩缩容闭环

```mermaid
flowchart LR
    Client["Client Request (new)"] --> L3["L3 网关中央队列 (gw)<br/>有界重试 + Retry Budget"]
    L3 -->|"L2 避让检查:<br/>obsKV + optInflight < L2Dodge<br/>& obsQ < L2QueueMax & 未冷却"| Inf["In-flight (inflight)"]
    Inf -->|"L4 准入通过:<br/>podKV + 1 <= KVCap - Watermark<br/>& podWaitQ < MaxPodQueue"| Adm["Pod Admitted (admitted)"]
    Inf -->|"L4 熔断 503:<br/>标记 podCooldown"| L3
    Inf -->|"重试耗尽 / 预算耗尽"| Rej["Rejected (rej)"]
    Adm -->|"首 token 发出"| Str["Streaming SSE (streaming)<br/>严禁再回退重试"]
    Str -->|"DecodeStep (KV+1)"| Str
    Str -->|"KV 撞上限 -> preempt() (同机重算, 保持 streaming)"| Str
    Str -->|"完成释放 KV"| Done["Done (done)"]
    L1["L1 Autoscaler<br/>观测池 KV + GWQueued"] -->|"ScaleOut"| Boot["Pod booting -> ready"]
    L1 -->|"ScaleIn (ActiveStreamGuard)"| Off["Pod draining -> off"]
```

### 1.2 Spec Landscape（验证版图）

| 关注点 | 归类 | 说明 / 手段 |
|---|---|---|
| 不丢请求、不重复路由、单归属 | `Proved / Model-Checked` | TLA+ Safety 不变式 `SingleOwner`、`TypeOK` |
| 单机 KV 不越界、不向未就绪 Pod 派发 | `Proved / Model-Checked` | TLA+ Safety 不变式 `KVBounded`、`NoDispatchToUnready` |
| 活跃流/在途请求期间绝不缩容 | `Proved / Model-Checked` | TLA+ Safety 不变式 `ActiveStreamGuardSafety` |
| 发出首 SSE token 后绝不回退重试 | `Proved / Model-Checked` | TLA+ 动作属性 `NoRetryAfterStream` |
| 安全乐观在途计数杜绝陈旧指标惊群越界 | `Proved / Model-Checked` | TLA+ 不变式 `NoThunderingHerdBeyondDodge` + 必红 Mutant `MC_Bug_StaleReset` |
| 停发后必排空 & 全池饱和必触发扩容 | `Proved / Model-Checked` | TLA+ Liveness `EventualDrain`、`ScaleOutBreaksSaturation`（`WF_vars`，关 `SYMMETRY`）+ 必红 Mutant `MC_Bug_AutoscalerBlindSpot` |
| 有界 decode 下的零抢占数学前提 | `Proved / Model-Checked` | `MC_Preemption_Bounded`（PASS）vs `MC_Preemption_Probe`（必抓抢占反例） |
| Informer readiness / 503 pre-stream 语义 / ActiveStreamGuard / Engine Watermark | `Trusted (TCB) + Empirical Test` | 登记于 `tcb.md`，绑定真实 Go/Python 单测 |
| Prefix Cache 哈希命中率、量化阈值最优解、60s 冷启动 P99 TTFT | `Out of Scope / Not Promised` | 留给独立 SimPy 离散事件仿真器与 LV2 压测 |

---

## 2. Immutable Decision Cards（追加只读，不静默覆写）

### DC-01 · 建模边界（Proved vs Not Promised）
- **状态**：`SIGNED (2026-12-19)`
- **Supersedes**：无
- **当前代码现状**：`nano-aibrix` 已落地 `informer.go` 500ms 异步抓取、`least_queue.go` 高 KV 惩罚（`KVWatermark=0.85`）、`gateway.go` 连接失败/503 failover 与 `streamSSE` 透传、`reconcile.go` `ActiveStreamGuard`；但尚无 L2 乐观在途计数与 L3 中央队列，也未将 `GWQueued` 喂给扩缩容。
- **待决歧义**：是否将 Prefix Cache 亲和回退与挂钟耗时一并塞进本 `.tla` 状态机？
- **选项与代价**：
  - A（推荐）：聚焦 **L1 扩缩容 + L2 陈旧指标/乐观在途 + L3 中央队列/有界重试 + L4 水位/抢占** 四层控制面；Prefix Cache 与挂钟延迟放入 `Not Promised`。
  - B：把 Prefix Cache 纳入同一状态机（状态空间剧增）。
- **最终决定**：**选 A**（用户于 2026-12-19 签字确认）。

### DC-02 · 双向活性要求（Safety + Liveness）
- **状态**：`SIGNED (2026-12-19)`
- **Supersedes**：无
- **当前代码现状**：`reconcile.go` 仅观测引擎指标与 `no_upstream`，引入 L3 队列后若漏接 `GWQueued` 会产生扩缩容盲区。
- **待决歧义**：只验证 Safety 会放过“网关队列永久卡死、永不派发也永不扩容”的退化实现。
- **选项与代价**：
  - A（推荐）：除核心 Safety 外，同时在关闭 `SYMMETRY` + 弱公平性 `WF_vars` 下证明 `EventualDrain` 与 `ScaleOutBreaksSaturation`。
  - B：仅验证 Safety。
- **最终决定**：**选 A**（用户于 2026-12-19 签字确认）。

### DC-03 · 抢占与 Watermark 语义
- **状态**：`SIGNED (2026-12-19)`
- **Supersedes**：无
- **当前代码现状**：`nano-vllm/nanovllm/server.py` 入口按 `kv_admission_watermark` 拒单，`scheduler.py:104-109` 在 decode 显存耗尽时调用 `preempt()` 释放 KV 并退回 `waiting`。
- **待决歧义**：准入时输出长度未知，直接要求全局 `~preempted` 必然失败。
- **选项与代价**：
  - A（推荐）：主 `MC_Safety` 允许长 decode 触发抢占；另设 `MC_Preemption_Bounded`（有界 `MaxDecode` + 足够 `Watermark` 证明严格零抢占）与 `MC_Preemption_Probe`（Watermark 不足时必抓最短抢占反例）。
  - B：主 `MC_Safety` 强锁 `~preempted`。
- **最终决定**：**选 A**（用户于 2026-12-19 签字确认）。

### DC-04 · 目录位置、必红 Mutant 与容器化 TLC
- **状态**：`SIGNED (2026-12-19)`
- **Supersedes**：无
- **当前代码现状**：宿主无 Java/TLC；C5 要求离线容器验证并输出 `VERIFY_JSON`。
- **待决歧义**：模型归属位置及需要固化哪些反 Vibe Verification 变异用例。
- **选项与代价**：
  - A（推荐）：落盘 `nano-aibrix/formal/`（`platform` 线）；至少固化 `MC_Bug_StaleReset`（`SyncMetrics` 朴素清零 `optInflight`）与 `MC_Bug_AutoscalerBlindSpot`（扩缩容漏看 `GWQueued`）两个必红 Mutant + `MC_Preemption_Probe`；构建 `nano-stack/verify:tla` 离线跑 TLC。
  - B：放在仓库根目录或仅写正常 PASS 配置。
- **最终决定**：**选 A**（用户于 2026-12-19 签字确认）。

---

## 3. Guarantee Edges / Not Promised（保证边界）

### 3.1 建模前提假设（Assumptions）
- 小范围模型常数：`Pods = {p1, p2}`，`Reqs = {r1, r2, r3}`，`KVCap = 6`，以单个抽象 KV block 为单位（每条请求 prompt 占 1 block，每步 decode 增 1 block）。
- 网关对单个 Pod 的状态跃迁按消息原子事件建模（`RouteFromGW` → `PodAdmit` / `PodReject503`），不建模 TCP 半开包重传细节。
- Liveness 依赖逐动作弱公平性 `Fairness`（并在 `FinishReq` 上使用强公平性 `SF_vars` 防止抢占反复启停导致假活锁；且新请求到达数量有限）。

### 3.2 明确不承诺（Not Promised）
- 不承诺具体线上定量参数（如 `--watermark 0.15`、`L2=0.75`）对特定流量分布达到 99% 零抢占。
- 不承诺真实挂钟耗时、GPU 60s 冷启动期间的 P99 TTFT 或吞吐量（交由后续 SimPy 仿真器与 LV2 压测验证）。
- 不承诺 Prefix Cache 哈希命中率或外部 K8s API Server / 网络分区下的 Byzantine 容错。
- 不承诺无界生成长度（`MaxDecode` 无限）下的零抢占。

---

## 4. Comprehension Check（理解确认题）

1. **Q1**：假设请求 `r1` 已被派发至 `p1` 并进入 `streaming`（已吐出首 token），此时 `p1` 的真实 KV 撞上上限。按我们的规约，网关能否把 `r1` 退回中央队列重试到 `p2`？
   - **预期答案（已确认 2026-12-19）**：**不能**。`NoRetryAfterStream` 禁止流式开始后回退重试；只能由 `p1` 自身继续 decode 或走单机 `preempt()` / 终止流。
