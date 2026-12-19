# Topic · Formal-Verification Development Workflow (`formal-*` Multi-Skill Suite)

> **状态**：`DESIGN · 已定稿（2026-12-19）`（worktree `.worktree/pdd-workflow` / 分支 `feat/pdd-formal-workflow`）
> **前置顺序**：本 Topic 排在「弹性网关 TLA+ 形式化模型 + 容器化 TLC 验证」之前；定稿并落盘 `.agents/skills/formal-*` 后，立刻用这套工作流驱动 TLA+ 模型实战演练。
> **知识库全景**：见 [doc/reference/README.md](../reference/README.md)（完整归档 5 篇核心参考：Chopin、PDD Kit、Waterpine/GiantPandaLLM、Anthropic Frontier Red Team、Humanize arXiv:2610.08900）。

---

## 1. 全景综合：为什么需要这套工作流？

综合五篇前沿实践，AI Coding Agent 时代形式化验证落地的关键，不是让模型“一口气写出数学证明”，而是用**结构化流程 + 独立审查 + 确定性机械门禁**堵住五个高频失效模式：

| # | 失效模式 | 来源佐证 | 本工作流的对应护栏 |
|---|---|---|---|
| 1 | **计划不具约束力 / 意图歧义**（如“仅当”漏掉“当且仅当”） | Chopin, PDD Kit | `formal-intent`：不可变 **Decision Cards** + 双向性质排查 + Not Promised 清单 |
| 2 | **Vibe Verification（空洞不变式假绿灯）** | PDD Kit | `formal-verify`：**每条核心性质强制配至少 1 个恶意 Mutant / Bug 开关**，验证器必须报红反例 |
| 3 | **Reward Hacking / 偷偷改松规约（Moving Goalposts）** | Anthropic, Humanize, PDD Kit | **Statement-Preservation Gate**（`check_formal_scope.py`）：冻结 Spec 的 git blob 哈希锁定，实现/修复阶段改动即红 |
| 4 | **模型与真实代码漂移（Model–Code Drift）** | Waterpine, Humanize | ① `formal-model` 引入**独立 Reviewer Agent** 对照真实源码逐条核验假设；② `formal-verify` 强制把**反例翻译成真实代码回归测试** |
| 5 | **信任边界隐蔽（Implicit Trust / 未声明假设）** | PDD Kit, Anthropic | 显式 **TCB Sign-off 表** + **Guarantee Edges（假设与非承诺边界）** + `formal-deliver` 输出结构化 **Verification Receipt** |

---

## 2. 仓库定位与 Skill 全景结构

- **存放位置**：`nano-ai-infra-stack/.agents/skills/`（与现有 [kernel-opt](../../.agents/skills/kernel-opt/SKILL.md) 平级）
- **定位**：**独立可选的高保证工作流**，不拖慢普通 `project-loop` 任务；产出完全兼容本仓库 `doc/topics/`、**C5 容器化离线验证（`docker run --network none` + `VERIFY_JSON`）**、**C7 生产源码映射**与 `impl-record/` 规范。
- **双模式支持**（由总入口 `formal-dev` 分发）：
  - **Mode A（正向 PDD 开发）**：新机制/新协议从意图到代码 → `formal-intent` → `formal-model` → `formal-verify` → `formal-deliver`
  - **Mode B（存量代码找 Bug，Waterpine 模式）**：审计已有代码（如 `nano-aibrix` / `nano-vllm`）→ `formal-model`（读源码提性质+建模+独立审校）→ `formal-verify`（纯 CPU 跑反例 + 反例转真实代码回归测试）→ `formal-deliver`（修 Bug + 同步模型 + 留回归测试 + 收据）

```mermaid
flowchart LR
    Entry["formal-dev<br/>总控导航 (Mode A/B)"]
    S1["1. formal-intent<br/>不可变决策卡 + TCB 边界"]
    S2["2. formal-model<br/>形式化规约 + 独立 Reviewer 审校"]
    S3["3. formal-verify<br/>容器验证 + Mutant 自检 + 反例转回归测试"]
    S4["4. formal-deliver<br/>冻结规约下受控实现 + TCB 实证测试 + 收据"]
    Gate["check_formal_scope.py<br/>Statement-Preservation + Mutant + TCB 门禁"]

    Entry -- "Mode A: 正向 PDD" --> S1 --> S2
    Entry -- "Mode B: 存量找 Bug" --> S2
    S2 --> S3 --> S4
    S3 -. "反例暴露设计缺陷" .-> S1
    Gate -. "机械拦截篡改/假验证" .-> S3
    Gate -. "机械拦截改松规约" .-> S4
```

---

## 3. 五个 Skill 的精确职责与目录布局

全部落盘于 `nano-ai-infra-stack/.agents/skills/`：

| Skill 目录 | 角色 | 输入 → 产出 | 核心硬约束 |
|---|---|---|---|
| `formal-dev/` | **总控入口 & 共享资产** | 判断 Mode A / Mode B、选择后端（首版 `references/backends/tla.md`，预留 `z3.md` / `dafny.md`）、串联 4 个阶段 | 托管共享模板（`templates/`）与共享机械裁判脚本 `scripts/check_formal_scope.py` |
| `formal-intent/` | **意图对齐与决策卡** | 粗需求 + 目标源码 → `intent.md`（Rough Work 流程图、不可变 **Decision Cards**、双向需求排查、**Spec Landscape**、**Not Promised / Guarantee Edges**、理解自测题） | 人工签字前不写 Spec/代码；决策卡追加锁定不静默覆写 |
| `formal-model/` | **规约建模与独立审校** | `intent.md` 或现有源码 → 形式化模型（如 `*.tla` + `.cfg`）+ **TCB Sign-off 表** + **模型-源码映射表** + 独立 Reviewer 审校报告 | **Builder–Reviewer 分离**：写完模型必须派独立只读 subagent 对照真实源码核验遗漏性质与不现实假设；通过后生成 spec 哈希锁（`spec.lock.json`）冻结 |
| `formal-verify/` | **容器验证 + 变异防假绿 + 反例闭环** | 冻结模型 + 验证后端 → ① 正常配置全绿；② **Mutant / Bug 开关配置必红**（反 Vibe Verification）；③ 若发现真实反例，**翻译为真实实现（Go/Python）的最小回归测试** | 遵循 **C5**（纯 CPU 容器 `--network none` 跑验证，先于 GPU 测试）；验证器输出机器可读 `VERIFY_JSON` |
| `formal-deliver/` | **受控实现 + TCB 测试 + 验证收据** | 冻结模型 + TCB 清单 + 回归测试 → 业务代码实现/修复 + 覆盖全部 TCB 假设的 Given/When/Then 实证测试 + **Verification Receipt**（嵌入 `impl-record/` 与 PR） | 提交前必跑 `check_formal_scope.py`（Statement-Preservation 检查：冻结 Spec 零改动，严禁删逻辑换安全）；收据逐条标注 `Formally Proved` / `Empirically Checked` / `Trusted (TCB)` / `Not Promised` |

---

## 4. 机械裁判脚本 `check_formal_scope.py` 设计（对标 `kernel-opt/scripts/check_scope.py` + Humanize Statement Preservation）

纯 Python 标准库（零外部依赖，宿主/容器皆可跑），支持两类检查子命令：

1. `lock`（在 `formal-model` 冻结时执行）：计算冻结 Spec 文件列表的 SHA-256，写入 `<work_dir>/spec.lock.json`（连同注册的核心属性名、对应 Mutant 配置名、TCB 条目 ID）。
2. `check`（在 `formal-verify` 和 `formal-deliver` 结束前执行）：
   - **G1 Statement-Preservation（防改松规约）**：核对冻结 Spec 文件的 SHA-256 与 `spec.lock.json` 完全一致；若有改动直接非零退出（除非重新走 `formal-intent` 人工签字更新锁文件）。
   - **G2 Anti-Vibe-Verification（防空洞不变式）**：解析验证器输出的 `VERIFY_JSON`，校验：
     - 所有预期 PASS 的配置全部通过；
     - 每个注册的 Mutant / Bug 开关配置**确实失败（抓出了反例）**，无逃逸变异。
   - **G3 TCB & Receipt 完备性**：校验 `receipt.md` 中声明的每条 TCB 均绑定了真实测试名且非空，并包含 `Not Promised` 节。
   - **G4 机器可读结论（C5 R4）**：输出一行 `VERIFY_JSON {"gate": "check_formal_scope", "pass": true, ...}`，失败返回退出码 `1`。

---

## 5. 验证标准（本 Topic 自身如何验收）

1. **LV1-a 静态与脚本自测**（容器 `nano-stack/base:py312-slim` `--network none`）：
   - 校验 5 个 `SKILL.md` 的 YAML frontmatter、交叉引用路径、模板完整；
   - 对 `check_formal_scope.py` 跑单元测试：覆盖正常放行（PASS）、篡改冻结 Spec 拦截（FAIL）、Mutant 逃逸拦截（FAIL）、TCB 漏绑拦截（FAIL）。
2. **首场端到端实战验收（下一个 Topic）**：
   - 紧接着用这套 `formal-dev` 工作流（Mode A + TLA+ 后端）实际完成 **「弹性网关四层背压 TLA+ 形式化模型 + 容器化 TLC 验证」**，验证整套 Skills 跑得顺、无多余仪式感、且能真抓出 `SyncMetrics` 竞态与扩缩容盲区反例。
