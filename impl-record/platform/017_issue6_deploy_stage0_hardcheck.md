# platform/017 · issue-6 部署编排修复：stage-0 硬检查 + train-job 注释对齐 C4

- 日期：2026-10-24
- 来源：[issue #6](https://github.com/ccijunk/nano-ai-infra-stack/issues/6)（2026-10-09 全仓 review 产出）
- 改动面：`deploy/t6/verify_t6.sh`（+16/-9 中 14 行属本修复）、`deploy/cluster/train/train-job.yaml`（注释 2 行）

## 决策

1. **stage-0 硬检查收敛为 `hard()` helper，不引入局部 `set -e`**：E1–E6 的
   fail-continue 是有意设计（保证全量输出 VERIFY_JSON，issue 已认可），`set -e` 区段
   会在段边界处引入行为分叉、易被后续改动破坏；显式 `|| hard "..."` 与脚本既有风格
   （原 L46/49/62 三处 inline `{ fail PRE ...; exit 1; }`）同构。既有三处一并收敛到
   helper（纯去重，行为逐字节不变）。
2. **engine wait（`deploy/nano-vllm-engine` available）硬检查是竞态安全的**：担忧点 =
   E1 语义「全链 apply 后引擎被 autoscaler 拉到 0」，wait 会不会等一个即将消失的
   deployment？否——`kubectl wait --for=condition=available` 在 condition 首次翻真的
   瞬间即 exit 0（scale-down 发生在其后 ~30s 窗口），wait 不可能「先真后假再超时」；
   它唯一失败方式 = 420s 内从未 available = 真 infra 故障，恰是该 fast-fail 的场景。
3. **train-job.yaml:4 注释改法**：base 构建命令改为 C4 v1.1 现行路径
   （`-f docker/Dockerfile.base ... docker/`，L1 上下文 = `docker/` 只吃 `wheels/`，
   `Dockerfile.base` 的 `COPY wheels /wheels` 以上下文为根）；train:t2 行补注
   「L2 上下文 = stack 根」（原本就正确，显式化防再漂）。

## 声明（非完成项）

1. **残留同病**：`nano-deepspeed/Dockerfile` 头注释 L3 仍写 base 上下文 = `.`（C4
   v1.1 前的旧约定）——train 线 fork 写域，不在本 issue 范围，留给 train 线顺手修。
2. **LV2（整链 T6 重跑）未随本修复执行**：改动为纯控制流（失败路径更严、成功路径
   逐字节不变），LV1 语法检查 + 逻辑复核已覆盖；全链 verify_t6.sh（~20 min 集群
   E2E）挂靠下一次 T6 例行执行消费。013「LV2 推迟为增量补验」先例。

## 验证结论

- **LV1（C5 R1 容器形态）**：`docker run --rm -v "$PWD":/w -w /w
  nano-stack/base:torch-cu13-py312 bash -n deploy/t6/verify_t6.sh` → exit 0。
- 逻辑复核：apply/wait 三条 + use-context 均入 `hard()`；E1–E6 分支未触碰
  （diff 范围止于 stage-0）。

## 编号与集成说明

- 本记录原编号 = platform 目录最大编号（014）+ 1 = 015；**重编号为 017**（2026-10-24）：
  `feat/issue-11-t5c-acceptance` 已把 t5c 记录重编号 011→015（90c13a4）并新增 016
  验收记录——两线撞号，按 149da45 先例由后落地方（本记录）让位，取该分支落地后的
  最大编号（016）+ 1。
- commit 直接落 main（issue #3/#5 先例），信息引用 `fixes #6`。
