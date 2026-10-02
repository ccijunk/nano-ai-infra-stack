# 001 · T0 仓库落地

日期：2026-10-02

## 决策

1. **fork 清单与双 remote**：三个组件 fork 到 ccijunk，submodule 接入 stack，目录名保持上游原名：
   - `nano-vllm` ← GeeeekExplorer/nano-vllm（pin `bb823b3`）
   - `nano-deepspeed` ← zv1131860787/nano-deepspeed（pin `144b6b8`）
   - `mini-sglang` ← sgl-project/mini-sglang（pin `9a91cfa`）
   - 每个 fork：`origin` = ccijunk fork（改动 push 侧），`upstream` = 原仓库（同步上游侧）。
2. **stack 仓库**：https://github.com/ccijunk/nano-ai-infra-stack（public，main 分支）；PLAN.md 从 harness `demolearning/` 迁入，状态行更新；目录骨架 doc/topics、impl-record、nano-model、nano-aibrix、deploy、demos。
3. **T5 形态确认（2026-10-02 搜索裁决）**：无 nano 级 AIBrix 等价教学项目（搜索仅命中 AIBrix 本体 v0.7.0、production-stack、博客）→ nano-aibrix 维持 folder 从零写，fork 清单维持三个不变；概念参照 = harness repos/aibrix + production-stack/llm-d。

## 意外

- `gh` token 曾失效 + SSH key 未注册 GitHub → 用户 `gh auth login` 重认证后走 HTTPS + gh credential helper（与 harness 推送方式一致）。
- 无其他意外；三个 fork 与仓库创建均一次成功。

## 验证

- [x] 三个 fork 可访问，submodule 克隆成功，双 remote 配置正确
- [x] stack push 成功（main → origin/main）
- [x] `git clone --recurse-submodules` 全链路可还原（2026-10-02 实测：三 submodule 均 checkout 到记录的 pin）
- [ ] fork 可推 commit（作品集 commit 链起点验证，随 T2/T3/T4 首次改造提交验证）
