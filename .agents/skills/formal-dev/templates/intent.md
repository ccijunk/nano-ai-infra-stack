# Intent · <Topic 名称>

> **阶段**：Stage 1 (`formal-intent`)
> **模式**：Mode A（正向 PDD）
> **后端**：`TLA+ / TLC`（参考 `references/backends/tla.md`）
> **状态**：`DRAFT` / `SIGNED (YYYY-MM-DD)`

---

## 1. Rough Work（顶部活草稿图）

### 1.1 系统流程 / 状态机草图

```mermaid
flowchart LR
    Client["Client"] --> GW["Gateway / Router"]
    GW --> Pod["Engine Pod"]
```

### 1.2 Spec Landscape（验证版图）

| 关注点 | 归类 | 说明 / 手段 |
|---|---|---|
| <核心属性 1> | `Proved / Model-Checked` | <如 TLA+ Safety 不变式> |
| <外部依赖 1> | `Trusted (TCB) + Empirical Test` | <列入 `tcb.md`，配单测> |
| <量化阈值 / 延迟> | `Out of Scope / Not Promised` | <留给 SimPy 或 LV2 压测> |

---

## 2. Immutable Decision Cards（追加只读，不静默覆写）

### DC-01 · <决策标题>
- **状态**：`PENDING` | `SIGNED (YYYY-MM-DD)`
- **Supersedes**：无
- **当前代码现状**：<简述并附 `file:line`，让人不翻源码也能决策>
- **待决歧义**（排查“仅当” vs “当且仅当” / Safety vs Liveness）：<说明缺失的一半假设会导致什么退化实现>
- **选项与代价**：
  - A（推荐）：<选项 A 与取舍>
  - B：<选项 B 与取舍>
- **最终决定**：<签字后填入>

---

## 3. Guarantee Edges / Not Promised（保证边界）

### 3.1 建模前提假设（Assumptions）
- <如小范围界限、原子性粒度、公平性条件 `WF_vars`>

### 3.2 明确不承诺（Not Promised）
- <如真实挂钟耗时 / P99 TTFT>
- <如无界生成长度下的严格零抢占>
- <如外部时钟 / K8s API Server / 网络底层可靠性>

---

## 4. Comprehension Check（理解确认题）

1. **Q1**：<具体边界场景问题，验证双方语义对齐>
   - **预期答案**：<签字时确认>
