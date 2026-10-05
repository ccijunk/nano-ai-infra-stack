# 020 · 仓库级 AGENTS.md（stack 自包含导航）

日期：2026-10-05｜线：root｜触发：用户「create a agents.md for this repo」

## 决策

1. **自包含**：stack 是公开作品集仓库，AGENTS.md 不引用 harness 内部资产（`.pi/skills/project-loop/SKILL.md`、notes/scratch 等对外不可见）——Topic 主循环、验证纪律、线协议在本文件内联摘要，权威细节指回 PLAN.md（本仓库内）。
2. **定位 = 导航 + 纪律触发，不复制 PLAN**：唯一事实源仍指 PLAN.md；本文件只做会话触发（先读 PLAN 状态行/甘特、Topic 前先读设计文档、minikube 操作读 `minikube/AGENTS.md`）。
3. **写域表**：把「PLAN=root 写域、契约对线只读、docker/=root、impl-record 只增不改」等散落各记录的规则收敛成一张表，方便任何 agent 冷启动。
4. **契约清单 C1–C7 一表**：C3 特殊标注「代码即规范」（registry.py）；C6 标注占位待 T5c DESIGN 冻结；镜像栈摘要含双 L1 基座（torch-cu13-py312 5.89GB / py312-slim 128MB，root/012+018）。
5. **镜像交付与 C5 命令形态纪律入文**：VERIFY 以 `docker run`/`minikube` 开头；大依赖单例共享；`.cache/`、`docker/wheels/` 不入库。

## 意外与观察

- 写作时盘点发现记忆滞后：仓库已有 C6 占位（root/017 T5c 立项）与 C7（root/019 形态保真）、双基座（root/018 slim）、T2/T3/T5 镜像（train:t2 / engine:vllm / gateway:t5）——AGENTS.md 按当前实况写，未沿用旧契约数量表述。

## 状态

AGENTS.md 落盘于 stack 根。本 Topic 完成，待回写甘特图（无新增条目，root 线文档）。
