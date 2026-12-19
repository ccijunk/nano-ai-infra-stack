---
name: "formal-dev"
description: "Orchestrates the optional PDD-inspired formal-verification development workflow (Mode A: forward PDD from intent to code; Mode B: bug hunting on existing code). Coordinates formal-intent, formal-model, formal-verify, and formal-deliver with pluggable backends (TLA+/TLC first), SHA-256 spec locking, mandatory mutation checks, and verification receipts. Invoke when designing or auditing high-risk concurrent control planes, state machines, KV allocators, or distributed protocols in nano-ai-infra-stack."
---

# Formal Dev — 形式化验证开发工作流（总控入口）

面向 `nano-ai-infra-stack` 中**高风险并发控制面、状态机协议、资源分配器与背压链路**的可选高保证工作流，与 `kernel-opt` 平级、兼容 `project-loop` / **C5（容器化离线验证 + `VERIFY_JSON`）** / **C7（Production Mapping）**。

> 方法论全景与依据见 [`doc/reference/README.md`](../../../doc/reference/README.md)（Chopin、PDD Kit、Waterpine/GiantPandaLLM、Anthropic Frontier Red Team、Humanize arXiv:2610.08900）。

## 0. 何时用 / 不用

**用**：
- 新增或改造分布式控制面、调度协议、扩缩容闭环、流控/重试状态机（**Mode A：正向 PDD 开发**）
- 对存量引擎或网关代码系统排查并发竞态、资源泄漏、双重释放、死锁（**Mode B：存量代码找 Bug，Waterpine 模式**）
- 需要在昂贵的 GPU / LV2 minikube 压测前，先在 **纯 CPU 容器** 上穷举边界并把反例固化为回归测试

**不用**：
- 普通的配置增删、日志/文档修改、纯数值微调 → 走默认 `project-loop`
- 纯 GPU kernel 性能优化 → 走 `.agents/skills/kernel-opt/`
- 仅做概念学习笔记 → 走 `notes/`

## 1. 双模式分发

```mermaid
flowchart LR
    Entry["formal-dev<br/>选择模式 & 后端"]
    S1["formal-intent<br/>不可变决策卡 + TCB 边界"]
    S2["formal-model<br/>建模 + 独立审校 + 哈希冻结"]
    S3["formal-verify<br/>CPU 容器验证 + Mutant 必红 + 反例转测试"]
    S4["formal-deliver<br/>冻结规约下实现/修复 + TCB 测试 + 收据"]

    Entry -- "Mode A: 正向 PDD" --> S1 --> S2
    Entry -- "Mode B: 存量找 Bug" --> S2
    S2 --> S3 --> S4
    S3 -. "反例暴露设计缺陷" .-> S1
```

| 模式 | 适用场景 | 阶段链 | 入口条件 |
|---|---|---|---|
| **Mode A · 正向 PDD** | 新机制 / 新协议从需求出发 | `formal-intent` → `formal-model` → `formal-verify` → `formal-deliver` | 有粗需求或 `doc/topics/*.md` 草案 |
| **Mode B · 存量找 Bug** | 审计现有代码（如 `nano-vllm` / `nano-aibrix`） | `formal-model` → `formal-verify` → `formal-deliver` | 已锁定目标源码路径与要核查的性质 |

## 2. 标准工作区布局

每个采用本工作流的 Topic 在所属组件下建独立工作目录（例如 `nano-aibrix/formal/` 或 `nano-vllm/formal/`）：

```text
<component>/formal/
├── intent.md          # Stage 1 产出：Rough Work + 不可变决策卡 + Guarantee Edges（模板见 templates/intent.md）
├── tcb.md             # Stage 2 产出：Trusted Computing Base 签字表（模板见 templates/tcb.md）
├── review.md          # Stage 2 产出：独立只读 Reviewer 审校报告（Builder–Reviewer 分离）
├── spec.lock.json     # Stage 2 产出：check_formal_scope.py lock 生成的 SHA-256 冻结锁
├── <Model>.tla / ...  # Stage 2 产出：后端形式化规约与配置（正常 PASS + 必红 Mutant）
├── verify_out.json    # Stage 3 产出：验证器机器可读 VERIFY_JSON 汇总
└── receipt.md         # Stage 4 产出：Verification Receipt 收据（模板见 templates/receipt.md）
```

## 3. 插件化后端（第一版落地 TLA+/TLC）

流程与具体验证工具解耦：四个阶段 Skill 描述通用纪律，后端细节存放在 `references/backends/`：

- **已落地**：[`references/backends/tla.md`](references/backends/tla.md) — TLA+ / TLC（分布式控制面、并发状态机、活性与竞态）
- **预留扩展口**（按需新增对应参考卡即可复用全部 4 个阶段）：
  - `references/backends/z3.md` — SMT 约束求解（索引边界、BlockManager 块分配/重复释放）
  - `references/backends/dafny.md` — 代码级契约证明（函数前后置条件、`requires` / `ensures`）

## 4. 三条全局铁律（机械门禁兜底）

1. **Statement-Preservation（不许偷偷改松规约）**：`formal-model` 审校通过后以 `spec.lock.json` 锁定规约文件 SHA-256；`formal-verify` / `formal-deliver` 阶段改动即红（Humanize + Anthropic）。
2. **Anti-Vibe-Verification（不许空洞假绿灯）**：每条核心性质必须至少配 1 个恶意 Mutant / Bug 开关配置；验证器必须抓出反例，零 Mutant 或逃逸 Mutant 直接失败（PDD Kit）。
3. **TCB 显式化 + C5 容器离线验证**：不可证明的外部依赖全部写进 `tcb.md` 并绑上实证测试；验证命令一律以 `docker run --rm --network none` 开头并输出 `VERIFY_JSON`（PDD Kit + C5）。

## 5. 共享资产速查

- **机械裁判脚本**：[`scripts/check_formal_scope.py`](scripts/check_formal_scope.py)（纯标准库；支持 `lock` 与 `check --stage verify|deliver`）
- **结构化模板**：
  - [`templates/intent.md`](templates/intent.md)
  - [`templates/tcb.md`](templates/tcb.md)
  - [`templates/receipt.md`](templates/receipt.md)
- **后端指南**：[`references/backends/tla.md`](references/backends/tla.md)
- **阶段 Skills**：
  - [`../formal-intent/SKILL.md`](../formal-intent/SKILL.md)
  - [`../formal-model/SKILL.md`](../formal-model/SKILL.md)
  - [`../formal-verify/SKILL.md`](../formal-verify/SKILL.md)
  - [`../formal-deliver/SKILL.md`](../formal-deliver/SKILL.md)
