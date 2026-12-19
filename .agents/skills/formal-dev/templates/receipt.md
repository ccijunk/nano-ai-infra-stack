# Verification Receipt · <Topic 名称>

> **阶段**：Stage 4 (`formal-deliver`) — 评审者先看本收据与 `intent.md`，再决定是否抽查代码细节。
> **冻结锁**：`spec.lock.json`（由 `check_formal_scope.py` 验证 Statement-Preservation 未被篡改）

---

## 1. Formally Proved / Model-Checked（已形式化验证）

| 配置 / 规约 | 验证性质 | 状态数 / 耗时 | 模型界限 | 结论 |
|---|---|---|---|---|
| `<MC_Safety>` | `<不变式/动作属性列表>` | `<states / sec>` | `<Pods/Reqs/KVCap>` | `PASS` |

---

## 2. Empirically Checked（实证检验：Mutant 必红 + 回归与 TCB 测试）

### 2.1 Anti-Vibe-Verification（Mutant / Bug 开关）

| Mutant 名称 | 故意注入的缺陷 | 目标捕获性质 | 实际结果 |
|---|---|---|---|
| `<MC_Bug_...>` | `<缺陷描述>` | `<被违反的属性名>` | `CAUGHT (FAIL as expected)` |

### 2.2 真实代码测试与反例回归测试

- 命令：`<docker run --rm --network none ...>`
- 反例回归测试：`<test name 或“无意外反例”>`

---

## 3. Trusted Boundaries (TCB)

> 每条 `TCB-ID` 必须对应明确的非空测试绑定（禁止留空或写 `TODO` / `TBD`）。

| TCB-ID | 假设摘要 | 绑定实证测试 | 状态 |
|---|---|---|---|
| `TCB-01` | <假设内容> | `<package::TestName>` | `verified` / `tracked-in-followup` |

---

## 4. Not Promised / Guarantee Edges（明确不承诺）

- <明确列出模型与测试均不保证的内容：如真实挂钟延迟、定量阈值最优性、无界输出零抢占、外部系统可靠性>

---

## 5. 机器可读证据（C5 R4）

- `verify_out.json`：`<相对路径>`
- `check_formal_scope.py` 输出：
  ```text
  VERIFY_JSON {"gate": "check_formal_scope", "stage": "deliver", "pass": true}
  ```
