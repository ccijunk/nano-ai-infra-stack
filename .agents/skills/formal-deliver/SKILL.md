---
name: "formal-deliver"
description: "Stage 4 of the formal-dev workflow: implements or fixes production code under a frozen spec (no goalpost moving, no reward hacking), writes Given/When/Then empirical tests for every TCB entry, generates a structured Verification Receipt (Formally Proved / Empirically Checked / Trusted TCB / Not Promised), enforces check_formal_scope.py --stage deliver, and records results before git commit. Invoke after formal-verify passes."
---

# Formal Deliver — 受控实现、TCB 实证测试与验证收据（Stage 4）

方法论依据：[`githubnext_pdd_kit.md`](../../../doc/reference/githubnext_pdd_kit.md)（PR Verification Receipt + TCB 实证测试）、[`anthropic_formal_verification.md`](../../../doc/reference/anthropic_formal_verification.md)（防 Reward Hacking）、[`humanize_judgement_engineering.md`](../../../doc/reference/humanize_judgement_engineering.md)（Statement-Preservation Gate），以及本仓库 [`kernel-opt`](../kernel-opt/SKILL.md) 的文件分权纪律。

## 0. 文件分权硬约束

| 路径类别 | 权限 | 说明 |
|---|---|---|
| 冻结规约文件（`spec.lock.json` 列出的所有文件） | **只读（严禁改动）** | 防止 No Goalpost Moving；撞墙必须升级回 `formal-intent` |
| 业务实现代码（如 `nano-aibrix/internal/...`） | 可写 | 按冻结规约实现或修复；**禁止删除/短路核心业务逻辑换安全**（No Reward Hacking） |
| 实证测试 / 回归测试 | 可写 | 仅用于新增 TCB 绑定测试与反例回归测试，禁止削弱既有断言 |
| `receipt.md` 与 `impl-record/{track}/` | 可写 | 记录验证收据、决策与意外 |

## 1. 五步执行流程

### Step 1 · 受控实现或修复代码
- 若本 Topic 仅产出形式化模型（纯设计验证），跳过代码修改，直接进入 Step 2 核对 TCB 现状映射。
- 若涉及代码实现/修复，逐条对照 `tcb.md` 的 Model-to-Source 映射表落地改动。
- 若发现真实代码约束与冻结规约冲突，**立即停手**并升级回 `formal-intent` 追加 Decision Card，绝不私自修改 `spec.lock.json` 覆盖的规约文件。

### Step 2 · 编写并运行 TCB 实证测试与回归测试
- 对 `tcb.md` 中**每一条** `TCB-xx`，绑定至少一个可运行的 Given/When/Then 实证测试（纯模型验证阶段若目标代码尚未存在，在 `tcb.md` 与 `receipt.md` 中显式注明现存证据测试或明确标为后续实现 Topic 追踪，禁止填无意义的 `TODO`/`TBD` 占位伪造已测）。
- 保留 `formal-verify` 阶段由真实反例翻译出的所有回归测试。
- 所有测试按 **C5** 在容器内离线执行（Go: `golang:1.27-bookworm` + `go test -race ./...`；Python: 对应 L1/L2 镜像 + `pytest -q`）。
- 若修改了与模型相关的核心状态转移，同步模型（如涉及规约变更须重新走 `formal-model` 审校与 `lock`）并重跑 `formal-verify`。

### Step 3 · 生成验证收据 `receipt.md`
复制并填充 [`../formal-dev/templates/receipt.md`](../formal-dev/templates/receipt.md) 到 `<component>/formal/receipt.md`，必须清晰分列四栏（让 PR 评审者不必逐行盲读大段生成代码）：
1. **Formally Proved / Model-Checked**：列出通过的每条不变式、动作属性、活性与对应模型参数范围；
2. **Empirically Checked**：列出 Mutant 必红结果、反例回归测试、以及所有 TCB 实证测试命令与结果；
3. **Trusted Boundaries (TCB)**：逐条列出 `TCB-xx`、`假设内容`、`破窗后果` 与 `绑定的测试函数/用例名`；
4. **Not Promised / Guarantee Edges**：显式声明本次未覆盖的假设与非承诺边界。

### Step 4 · 运行 Stage 4 机械门禁（提交前必跑）
```bash
python3 .agents/skills/formal-dev/scripts/check_formal_scope.py check \
  --base-dir <component>/formal \
  --lock-file <component>/formal/spec.lock.json \
  --stage deliver \
  --verify-json <component>/formal/verify_out.json \
  --receipt <component>/formal/receipt.md
```
必须同时通过 G1（Statement-Preservation）、G2（Anti-Vibe-Verification）、G3（TCB & Receipt 完备性）并以退出码 `0` 输出 `VERIFY_JSON {"gate": "check_formal_scope", "stage": "deliver", "pass": true, ...}`。

### Step 5 · RECORD + COMMIT（遵循 `project-loop` 顺序）
- 先写 `impl-record/{track}/{n}_{topic}.md`（只记决策、意外、状态空间规模与反例结论，链接 `receipt.md`，末尾声明「本 Topic 完成，待回写甘特图」），**再执行 `git commit`**。
- 不直接修改 `PLAN.md`（由 root 线集成回写）。

## 2. 反模式清单

- 为让验证通过，偷偷删掉或短路业务分支（Reward Hacking）
- 为让测试变绿，在交付阶段改松已锁定的 Spec（Moving Goalposts）
- 收据里漏写 `Not Promised` 或把“跑过几个单测”写成“已数学证明”
- 先 `git commit` 后补 `impl-record/`
