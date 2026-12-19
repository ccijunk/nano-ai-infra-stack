# root/030 · Formal-Verification Development Workflow (`formal-*` Multi-Skill Suite)

> **线**：root（工作流与基础设施，`.agents/skills/formal-*` + `doc/reference/`）
> **分支 / worktree**：`feat/pdd-formal-workflow`（`.worktree/pdd-workflow`）
> **设计文档**：[doc/topics/pdd_formal_workflow.md](../../doc/topics/pdd_formal_workflow.md)
> **参考索引**：[doc/reference/README.md](../../doc/reference/README.md)

## 1. 关键决策

1. **五篇一手/上游资料全景整合**（而非只读单篇）：归档 Chopin、PDD Kit、Waterpine/GiantPandaLLM、Anthropic Frontier Red Team（Rocq 大规模验证）及 Humanize（arXiv:2610.08900），补齐了单篇容易遗漏的 **Statement-Preservation 哈希锁**、**独立只读 Reviewer 审校** 与 **Guarantee Edges / 防 Reward Hacking**。
2. **1 总控 + 4 阶段 Skill（与 `kernel-opt` 平级，独立可选）**：
   - `formal-dev` 分发双模式：**Mode A（正向 PDD 开发）** 与 **Mode B（存量代码找 Bug，Waterpine 模式）**，不强制侵入普通 `project-loop` 改动。
   - 阶段拆分为 `formal-intent` → `formal-model` → `formal-verify` → `formal-deliver`，便于局部复用及将 Builder 与 Reviewer 拆入独立上下文。
3. **插件化后端策略**：阶段 SKILL 保持工具无关；首版落地 [`references/backends/tla.md`](../../.agents/skills/formal-dev/references/backends/tla.md)（TLA+/TLC），预留 `z3.md`、`dafny.md` 扩展口。
4. **机械裁判脚本 `check_formal_scope.py`（纯 stdlib）**：
   - `lock` 冻结规约文件 SHA-256 及注册的 Mutant / TCB ID；
   - `check --stage verify|deliver` 强制执行 **G1 Statement-Preservation**（哈希比对防改松规约）、**G2 Anti-Vibe-Verification**（零 Mutant 或 Mutant 逃逸直接红灯）、**G3 TCB & Receipt 完备性**（必含 `Not Promised` 节且每个 TCB 有非空绑定），并以 `VERIFY_JSON`（G4）输出结论。

## 2. 意外与踩坑

- **微信文章访问门禁**：抓取 `mp.weixin.qq.com` 触发环境异常验证页，遵守规则停在验证页由用户手动完成后续读全文归档。
- **`python3 -m unittest` 路径含前导点**：在容器内运行 `python3 -m unittest -v .agents/.../test_formal_scope.py` 报 `ValueError: Empty module name`（Python 模块加载器把 `.agents` 开头的路径误解析为相对导入）。改用 `python3 .agents/skills/formal-dev/scripts/test_formal_scope.py -v` 直接执行通过。
- **沙箱无 Docker Socket**：`docker run` 在标准沙箱内报 `unix:///var/run/docker.sock` 不存在，仅对该容器验证命令提权运行成功。

## 3. 验证结论（C5 LV1 容器离线）

- **命令**：
  ```bash
  docker run --rm --network none \
    -v "$PWD":/w -w /w \
    nano-stack/base:py312-slim \
    python3 .agents/skills/formal-dev/scripts/test_formal_scope.py -v
  ```
- **结果**：`Ran 6 tests in 0.387s — OK`（退出码 `0`）
  - 覆盖 happy path (`lock` + `check verify/deliver`)、G1 篡改拦截、G2 Mutant 逃逸拦截、G2 零 Mutant 拦截、G3 TCB 漏绑/占位与缺失 `Not Promised` 拦截、以及 5 个 `SKILL.md` frontmatter 与全部相对引用链接完整性校验。
- **CLI 冒烟**：容器内实测 `lock` 与 `check --stage verify` 均输出单行 `VERIFY_JSON` 且 `"pass": true`。

本 Topic 完成，待回写甘特图
