---
name: "formal-verify"
description: "Stage 3 of the formal-dev workflow: runs frozen formal models inside an offline CPU-only container (C5), verifies expected-pass specs succeed AND every registered mutant/bug-toggle fails with a counterexample (anti-vibe-verification), translates unexpected counterexamples into real-code regression tests, and enforces Statement Preservation via check_formal_scope.py. Invoke after formal-model produces spec.lock.json."
---

# Formal Verify — 容器化验证、变异自检与反例闭环（Stage 3）

方法论依据：[`githubnext_pdd_kit.md`](../../../doc/reference/githubnext_pdd_kit.md)（Mutation Check 防 Vibe Verification）、[`waterpine_formal_verification_coding_agents.md`](../../../doc/reference/waterpine_formal_verification_coding_agents.md)（纯 CPU 跑模型先于 GPU + 反例必须转成真实代码回归测试）、[`anthropic_formal_verification.md`](../../../doc/reference/anthropic_formal_verification.md)（独立 Verifier Kernel 裁决）。

## 0. 前置条件

- `<component>/formal/spec.lock.json` 已生成，`review.md` 无未决 `BLOCKER`。
- 遵循 **C5 R1**：所有验证命令必须以 `docker run --rm --network none` 开头，**纯 CPU 运行**（禁止依赖宿主 Java/TLC 或消耗 GPU 时间）。

## 1. 四步执行流程

### Step 1 · 容器内离线执行全量配置（正常 + Mutant）
按所选后端参考文档（如 [`../formal-dev/references/backends/tla.md`](../formal-dev/references/backends/tla.md)）运行验证器，一次性跑完：
- **预期 PASS 配置**（如 `MC_Safety`、`MC_Liveness`）：必须零错误、零死锁、零性质违规；
- **预期 FAIL 配置（Mutant / Bug 开关）**：每个在 `spec.lock.json` 中注册的 `--mutant` 必须**真正触发目标性质的反例**（`caught: true`）。

将汇总结果写入 `<component>/formal/verify_out.json`，并在 stdout 输出单行 `VERIFY_JSON {...}`（满足 **C5 R4**）。

### Step 2 · 处理 Mutant 逃逸（防 Vibe Verification）
- 如果某个注册的 Mutant **竟然通过了**（`caught: false`），或因为语法/类型错误而非目标不变式崩掉 → 说明**规约太弱（vacuous）或 Mutant 写错**。
- **处置**：禁止直接删掉 Mutant 凑绿灯！必须回到 `formal-model`（必要时先回 `formal-intent`）强化规约或修正 Mutant，重新走独立审校并重新 `lock`。

### Step 3 · 处理意外反例：反例转真实代码回归测试（Waterpine 铁律）
当**预期 PASS 配置**报出反例轨迹（counterexample）时，禁止只靠大脑推演“这大概是模型问题”：
1. 将抽象反例翻译为针对**真实实现代码**（Go/Python）的最小复现单元测试；
2. 跑真实测试进行二分类：
   - **真实实现 Bug** → **保留该失败测试作为永久回归测试**，转交 `formal-deliver` 修复业务代码（修完后再重跑验证直至全绿）；
   - **模型-代码漂移（Model–Code Drift）** → 记录证据，回到 `formal-model` 修正模型假设、重审并重新 `lock`；
   - **设计意图本身冲突** → 升级回 `formal-intent` 新增决策卡请人拍板。

### Step 4 · 运行 Stage 3 机械门禁
```bash
python3 .agents/skills/formal-dev/scripts/check_formal_scope.py check \
  --base-dir <component>/formal \
  --lock-file <component>/formal/spec.lock.json \
  --stage verify \
  --verify-json <component>/formal/verify_out.json
```
- 必须退出码 `0` 且输出 `VERIFY_JSON {"gate": "check_formal_scope", "stage": "verify", "pass": true, ...}`。
- 校验通过后进入 [`../formal-deliver/SKILL.md`](../formal-deliver/SKILL.md)。

## 2. 反模式清单

- 在宿主直接装工具绕过 C5 容器化验证
- 验证器跑完但没有 `verify_out.json` / `VERIFY_JSON`，只靠叙述“我看了没问题”
- Mutant 逃逸后把 Mutant 删掉或改成必崩的无关报错
- 发现反例后直接修改被锁的 `.tla` / `.cfg` 让它“变绿”，而不分类是否为真 Bug 或升级决策
