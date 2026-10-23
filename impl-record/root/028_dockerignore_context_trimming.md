# root/028 · .dockerignore 补齐——L2 上下文 2.059GB → 13.89MB

- 日期：2026-10-24
- 线：root（仓库级配置）
- 触发：issue #5「`.dockerignore` 未排除 `docker/wheels/`，612MB 轮子会进入全部 L2 构建上下文」

## 实测：issue 低估了问题

未改前，以 stack 根为上下文发送量 **2.059GB**——不是 issue 说的 612MB。逐项归因：

| 贡献项 | 体积 | 改前是否已排除 | 说明 |
|---|---|---|---|
| `.cache/`（go-build 1.1G + go-mod 338M + flashinfer 13M）| 1.4GB | ❌ | `AGENTS.md` 已声明「宿主 LV1 挂载点，不入库」 |
| `docker/wheels/`（torch 2.9.1+cu130 轮子）| 585MB | ❌ | issue #5 所指 |
| `nano-*/​.venv/`、`nano-deepspeed/runs/` | 0 | ✅ | `**/.venv`、`nano-deepspeed/runs/` 已生效 |

即：wheels 只占其中 28%，**主犯是 `.cache/`**。只按 issue 修只能降到 1.447GB，C4 R4「避免大件拖慢 L2 构建」的目的仍达不到 66%。

## 决策

两条一并排除，理由同类——二者都是**运行时/构建时挂载点，不是构建输入**：

- `.cache/`：C5 的宿主 LV1 挂载点（`docker run -v .cache:/root/.cache`）；`mini-sglang/Dockerfile:47` 只以 **runtime mount** 形式消费 JIT cache，非 `COPY`。
- `docker/wheels/`：L1 基座构建时才消费，而 L1 上下文是 `docker/`，**不受根 `.dockerignore` 约束**（见下验证）。

不按「只修 issue 所述」的最小改动执行：同一文件、同一缺陷类、同一写域，分两次修属记账冗余。

## 验证（三条，均为实测非推断）

1. **L2 上下文**：`DOCKER_BUILDKIT=0 docker build -t probe -f - . <<< "FROM scratch"` →
   `Sending build context to Docker daemon 13.89MB`（−99.3%）。
2. **L1 上下文未受影响**：同样探针但上下文换成 `docker/` → `612.6MB`（wheels 仍在）。
   机制：`.dockerignore` 只看**上下文根**，L1 上下文为 `docker/`（该目录无自己的 `.dockerignore`），
   故根 `.dockerignore` 的 `docker/wheels/` 不会切断 L1 的 `COPY wheels /wheels`。
3. **无 `COPY` 引用风险**：全仓 `Dockerfile*` 中 `COPY .*(wheels|\.cache)` 只命中
   `docker/Dockerfile.base:41 COPY wheels /wheels`（即第 2 条的 L1，正需保留）。

## 遗留

`.worktree/`（6.5MB，各 issue 的 git worktree）仍在上下文中，约占剩余量的 47%。
未处理：量级小、且属 agent 工作区产物，是否入库/入上下文宜由工作区约定统一裁决，不夹带在本次修复里。

## 关联

- issue #5；C4 §1 R4（构建上下文规则）、C5（`.cache` 宿主单例挂载）、`AGENTS.md`（`.cache/` 与 `docker/wheels/` 不入库）
- `.dockerignore` 头部已就地留下计量注释（改前/中/后三点），供下次回归对照
