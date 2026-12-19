---
name: "formal-intent"
description: "Stage 1 of the formal-dev workflow: aligns human intent with formalizable properties before any spec or code is written. Reads source code first, builds a Rough Work diagram and Spec Landscape, issues immutable Decision Cards (checking bidirectional completeness), declares Guarantee Edges / Not Promised boundaries, and asks comprehension check questions. Invoke at the start of Mode A forward PDD or when escalating a spec conflict from formal-verify / formal-deliver."
---

# Formal Intent — 意图对齐与不可变决策卡（Stage 1）

方法论依据：[`githubnext_chopin.md`](../../../doc/reference/githubnext_chopin.md)（不可变 Decision Cards + 活草稿图）、[`githubnext_pdd_kit.md`](../../../doc/reference/githubnext_pdd_kit.md)（双向需求排查 + Spec Landscape + 理解自测题）、[`anthropic_formal_verification.md`](../../../doc/reference/anthropic_formal_verification.md)（Guarantee Edges）。

## 0. 何时用 / 不用

**用**：
- **Mode A（正向 PDD）** 启动新协议 / 控制面特性之前
- `formal-verify` 或 `formal-deliver` 发现**设计冲突**需要人重新拍板时（升级回本阶段追加决策卡，禁止就地改松规约）

**不用**：
- Mode B 纯存量找 Bug 且已有明确待查性质（直接从 `formal-model` 开始）

## 1. 硬门禁（Hard Gate）

> **人工签字确认所有 Decision Cards 之前，严禁编写形式化规约（`*.tla` 等）或修改业务代码。**

决策卡采用 **Append-Only（只追加、不静默覆写）** 纪律：后续若推翻旧决策，必须新增 `DC-0X` 并标注 `Supersedes: DC-0Y` 与原因。

## 2. 四步执行流程

### Step 1 · 先读源码，再提问题
- 先定位并阅读目标组件的真实源码（例如 `nano-aibrix/internal/{gateway,autoscaler,strategy,pool}/`、`nano-vllm/nanovllm/`）。
- 提每张 Decision Card 时，必须先用 2–4 句话说明**当前代码实际怎么做的**（附 `file:line`），让人无需自己翻源码也能拍板。

### Step 2 · 起草 `intent.md`（使用共享模板）
复制并填充 [`../formal-dev/templates/intent.md`](../formal-dev/templates/intent.md) 到 `<component>/formal/intent.md`，必须包含以下四块：

1. **Rough Work（顶部全景摘要）**：
   - Mermaid 流程图/状态机，把关键状态、组件边界和数据流一图看清；
   - **Spec Landscape 表**：把所有关注点划进三栏——`Proved / Model-Checked`、`Trusted (TCB) + Empirical Test`、`Out of Scope / Not Promised`。
2. **Immutable Decision Cards（`DC-01`, `DC-02`, ...）**：
   - 专门排查**双向完备性（Bidirectional Completeness）**：例如“仅当（Only if，安全性）”往往漏掉了“当且仅当 / 必须有响应（If and only if，活跃性/可用性）”。反例教材：一个拒绝所有请求的登录实现完美满足“错误密码绝不发 token”，但违背“正确密码一定能拿到 token”。
   - 每张卡包含：`代码现状` / `待决歧义` / `选项与代价` / `推荐项` / `签字状态`。
3. **Guarantee Edges / Not Promised（保证边界）**：
   - 显式写清本次建模依赖的前提假设（小范围界限、并发粒度、消息模型）；
   - 显式列出**不承诺**的内容（例如挂钟延迟 P99、外部 DB/时钟可靠性、真实网络丢包分布、无界输出的零抢占）。
4. **Comprehension Check（理解自测题）**：
   - 给出 1–2 个具体边界场景小问题（如“若请求已发送首 token 后遭遇 503 应如何处理？”），确保人与 Agent 对最终签字的语义理解完全一致。

### Step 3 · 向用户呈现并等待签字
- 把核心 Decision Cards 与理解自测题简洁呈现给用户确认。
- 用户确认后，将决策卡状态更新为 `SIGNED (YYYY-MM-DD)`。

### Step 4 · 交接至 `formal-model`
- 将已签字的 `intent.md` 交给 [`../formal-model/SKILL.md`](../formal-model/SKILL.md)，同时明确选定的验证后端（默认 `references/backends/tla.md`）。

## 3. 反模式清单

- 不读源码直接向用户抛抽象哲学问题
- 只写 Safety（“坏事不发生”）而不询问 Liveness（“好事最终会不会发生”）
- 未声明 `Not Promised`，让读者误以为形式化验证等于“绝对无 Bug / 性能达标”
- 在长对话里口头改需求却不回写追加 `DC-xx`
