# root/027 · PLAN 甘特批量回写 + torch 决策表勘误

- **日期**：2026-10-13
- **类型**：PLAN.md 修订（root 线）+ 文档同步；无代码，无 LV 项
- **触发**：root/026 分析文档核对时发现 PLAN 滞后实况；用户双裁决「1 yes（回写）/ 2 keep 2.9.1」

## 决策

1. **甘特批量回写（集成方职责，root/005 协议的合并点动作）**：`t1b/t1c/t1d/t1e/t2/t3/t4/t5/t5c/t6` 十条任务条全部 `:done`；里程碑 `m1/m2` `:done`——依据 = 各线 impl-record 的 VERIFY 结论（variants/001–004、train/001–002、engine/001–003、platform/001–012），逐条对应，无跳验。
2. **状态行追加 2026-10-13 段**：六线主线全交付 + M1/M2 达成 + 剩余 = stretch 清单（T2c/T3b/T5b/Triton grouped GEMM/DRA）；T3d（SWA 多池 block manager，engine/002）为甘特外增补交付，在状态行点名。
3. **torch 决策表勘误（用户裁决 2）**：「关键决策」表硬件行 `torch 2.13.0+cu130` → `2.9.1+cu130`——C4 契约冻结值为准（root/012 版本裁决：flash-attn 预编译轮子交集约束）；PLAN 其余处不再出现 2.13.0。
4. **分析文档同步**：`doc/requirements_features_analysis.md` §2/§4 中「PLAN 滞后待回写」表述改为「已回写（root/027）」——避免回写后文档立即自相矛盾。

## 意外与坑

- 滞后规模超预期：十条任务条 + 两个里程碑同时回写，单次合并点完成（线 agent 均已在自家记录声明，本记录为唯一回写点）。
- PLAN 内尚有零星陈旧表述（如 T1 交付段的 `uv path dependency` 措辞，C5 已作废 uv）——**不在本 Topic 范围**，留待 PLAN 下次整体修订；避免一次 Topic 摊大饼。

## 验证

- 文档级：回写后甘特 `:done` 标记与 impl-record 逐条对表（10 条 + 2 里程碑）；`grep 2.13.0 PLAN.md` 归零；分析文档无「待回写」残留。

## 收尾

- 本 Topic 完成，待回写甘特图（无新增条目——本 Topic 即回写本身）。
