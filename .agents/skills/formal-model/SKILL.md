---
name: "formal-model"
description: "Stage 2 of the formal-dev workflow: translates signed intent (Mode A) or existing source code (Mode B) into a pluggable formal model/specification with plain-language property comments, TCB sign-off table, model-to-source mapping, and mandatory mutant/bug-toggle configs. Enforces Builder-Reviewer separation via an independent read-only subagent review before freezing spec.lock.json. Invoke after formal-intent sign-off or at the start of Mode B bug hunting."
---

# Formal Model — 形式化建模、独立审校与规约冻结（Stage 2）

方法论依据：[`waterpine_formal_verification_coding_agents.md`](../../../doc/reference/waterpine_formal_verification_coding_agents.md)（小范围建模 + 生成审查分离）、[`githubnext_pdd_kit.md`](../../../doc/reference/githubnext_pdd_kit.md)（自然语言子句注释 + 显式 TCB 签字表）、[`humanize_judgement_engineering.md`](../../../doc/reference/humanize_judgement_engineering.md)（Builder–Reviewer 分离 + Statement-Preservation 锁定）。

## 0. 前置条件

- **Mode A**：`<component>/formal/intent.md` 中所有 Decision Cards 均已标 `SIGNED`。
- **Mode B**：已确定要审计的源码文件与待查性质清单。
- 先阅读所选后端的参考文档（如 [`../formal-dev/references/backends/tla.md`](../formal-dev/references/backends/tla.md)）。

## 1. 五步执行流程

### Step 1 · 编写形式化规约与模型
- 遵循**小范围假设（Small-Scope Hypothesis）**：用足以触发并发/边界故障的最小参数集（例如 TLA+ 用 2 Pod / 3 Req / KVCap=6），避免状态空间爆炸。
- **每条性质/子句必须附一行自然语言注释**（让人不精通形式化语言也能审规约）。
- 若涉及外部观测或状态延迟（如指标抓取），刻意拆开**真实状态**与**陈旧快照**（如 `podKV` vs `obsKV`），让验证器主动攻击竞态窗口。
- 产出物落在 `<component>/formal/`。

### Step 2 · 编写 `tcb.md` 与源码映射表
- 复制并填充 [`../formal-dev/templates/tcb.md`](../formal-dev/templates/tcb.md) 到 `<component>/formal/tcb.md`：
  - 为每条模型依赖但验证器无法覆盖的外部行为分配唯一 ID（`TCB-01`, `TCB-02`, ...）；
  - 写明**假设契约**、**若假设不成立会打破哪条保证**、以及**计划绑定的实证测试名**（此时可标 `planned`，交付前必须变绿）；
  - 附 **Model-to-Source 映射表**（满足 **C7 Production Mapping**，精确到 `file:line`）。

### Step 3 · 编写恶意 Mutant / Bug 开关配置（反 Vibe Verification）
- **强制要求**：至少为每条核心 Safety / Liveness 性质准备 1 个预期**失败（必抓反例）**的变异配置或 Bug 开关（例如 TLA+ 的 `MC_Bug_StaleReset.cfg`、`MC_Bug_AutoscalerBlindSpot.cfg`）。
- 命名清晰、在 `spec.lock.json` 中显式注册为 `--mutant <name>`。

### Step 4 · 独立 Reviewer 审校（强制 Builder–Reviewer 分离）
> **写模型的 Agent 禁止自审自批。**

必须派发一个**独立只读 Subagent**（如 `research` 类型或全新的只读上下文），把 `<component>/formal/` 下的模型、`intent.md`、`tcb.md` 和目标源码路径交给它，要求核查四项：
1. **Intent 覆盖度**：`intent.md` 中已签字的每条需求是否都有对应形式化性质？是否有漏掉的反向子句？
2. **Model–Code Drift**：模型中的动作、原子性边界、初始状态是否与真实源码（`file:line`）一致？
3. **Hidden Assumptions**：是否悄悄引入了不现实的原子操作、过窄参数或隐式公平性来“掩盖”竞态？
4. **Mutant 有效性**：所配置的 Mutant 是否真正针对目标性质，而非因语法/类型错误提前失败？

将审校结论落盘至 `<component>/formal/review.md`。凡标为 `BLOCKER` 的问题必须修正后重审，直到无 `BLOCKER`。

### Step 5 · 生成冻结锁 `spec.lock.json`
审校通过后，运行纯标准库脚本锁定所有规约与 Mutant 配置的 SHA-256：

```bash
python3 .agents/skills/formal-dev/scripts/check_formal_scope.py lock \
  --base-dir <component>/formal \
  --lock-file <component>/formal/spec.lock.json \
  --spec <Model>.tla \
  --spec MC_Safety.cfg \
  --spec MC_Liveness.cfg \
  --spec MC_Bug_Example.cfg \
  --mutant MC_Bug_Example \
  --tcb TCB-01 --tcb TCB-02
```

锁文件生成后，进入 [`../formal-verify/SKILL.md`](../formal-verify/SKILL.md)。**此后严禁未经重新走 `formal-intent` 人工签字就私自修改被锁文件。**

## 2. 反模式清单

- 按真实线上规模建模（如 32K tokens / 256 并发）导致 TLC 跑不完
- 写模型的 Agent 自己审查自己的 `review.md`
- 没有任何 Mutant / Bug 开关配置（无法证明规约不是空洞废话）
- 模型中把“异步抓取 + 在途请求”简化成瞬间同步读取，掩盖最危险的竞态
