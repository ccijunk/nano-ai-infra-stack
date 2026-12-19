# Formal Verification & Agentic Development — Reference Index

> 本目录归档了 `nano-ai-infra-stack` 形式化验证开发工作流（`.agents/skills/formal-*`）的全部一手与上游参考资料，供人与 Agent 随时 `grep` 核对方法论依据。

## 全景拼图：五篇核心资料如何互补

| # | 归档文件 | 原始来源 | 聚焦阶段 / 核心解决的问题 | 给本仓库工作流贡献的关键机制 |
|---|---|---|---|---|
| 1 | [githubnext_chopin.md](githubnext_chopin.md) | GitHub Next · Chopin (2026-09) | **规划与决策留痕** | 不可变 **Decision Cards**（先解释代码再提问，签字后锁定防漂移）、Rough Work 顶部摘要图 |
| 2 | [githubnext_pdd_kit.md](githubnext_pdd_kit.md) | GitHub Next & MSR · PDD Kit (2026-11) | **正向新功能开发（PDD）** | Intent Artifact（双向需求排查）、显式 **TCB 签字 + 实证测试**、**Mutation Check 防 Vibe Verification**、**PR Verification Receipt** |
| 3 | [waterpine_formal_verification_coding_agents.md](waterpine_formal_verification_coding_agents.md) | Song Bian & Ligeng Zhu · GiantPandaLLM 译 (2026-12) | **存量代码找 Bug + AI Infra 实战** | 5 步闭环、**纯 CPU 跑模型先于 GPU 测试**、**反例必须翻译成真实代码回归测试**、多工具图谱（Z3 / TLA+ / Dafny / Lean）、TensorRT-LLM/SGLang 实证案例 |
| 4 | [anthropic_formal_verification.md](anthropic_formal_verification.md) | Anthropic Frontier Red Team & Theorem (2026-10) | **大规模自动化证明与防作弊** | Verifier Kernel 驱动的迭代修复循环、**防 Reward Hacking**（禁止删业务逻辑换“安全”）、显式声明 **Guarantee Edges（假设与非承诺边界）** |
| 5 | [humanize_judgement_engineering.md](humanize_judgement_engineering.md) | Liu et al. · arXiv:2610.08900 (2026-10) | **多 Agent 裁决工程** | **Builder–Reviewer 分离**（独立上下文审查模型与假设）、**确定性机械门禁（Deterministic Hooks）**、**Statement-Preservation Check**（审查前先机械验证规约未被篡改） |

## 关键术语快速索引（方便 grep）

- **Vibe Verification**：模型自己写弱不变式然后自己证过，绿灯亮了但什么坏情况都没排除 → 见 `githubnext_pdd_kit.md`（解法：每条子句配 1 个 Mutant）。
- **TCB (Trusted Computing Base)**：形式化证明无法覆盖、必须假设其正确的外部组件/边界 → 见 `githubnext_pdd_kit.md`（解法：逐条人签 + Given/When/Then 实证测试）。
- **Statement-Preservation Check / No Goalpost Moving**：防止 Builder 在修证明/修代码时偷偷改松 Spec 或塞入假设 → 见 `humanize_judgement_engineering.md`、`anthropic_formal_verification.md`。
- **Counterexample-to-Regression-Test**：把模型检查器找出的反例翻译成真实代码（Go/Python/C++）单元测试，既验证是否为真 Bug（而非模型漂移），又永久留作回归护栏 → 见 `waterpine_formal_verification_coding_agents.md`。
- **Guarantee Edges / Not Promised**：明确写出证明依赖的假设（如并发模型、输入上界）以及**不承诺**的性质（如 liveness、延迟、外部时钟）→ 见 `anthropic_formal_verification.md`、`githubnext_pdd_kit.md`。
