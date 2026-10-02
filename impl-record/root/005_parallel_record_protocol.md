# 005 · impl-record 按线分目录——多 agent 并行协议

日期：2026-10-02

## 决策

1. **用户指令（原话）**："update the skill, separate the record, make the whole task can be done by agent parallelly"——原全局编号 `n = impl-record 最大 + 1` 在多 agent 并行时是抢号竞争点。
2. **记录按甘特图五线分目录**，线内编号递增（n = 该线目录最大编号 + 1），跨线永不冲突：
   - `root/`（串行根）：环境与契约——T0b、T1a、C1/C2/C3 冻结、PLAN 修订（原 001–004 迁入）
   - `train/`：T2
   - `variants/`：T1b–T1e
   - `engine/`：T3、T4
   - `platform/`：T5、T6
3. **写域划分（防共享文件竞争）**：
   - `PLAN.md` = root 线独占写域；线 agent 完成 Topic 时在自家记录里声明「待回写甘特图」，由集成方（用户或 root agent）在合并点批量回写
   - 契约 C1/C2/C3 对线 agent 只读；改契约 = root 线的 Topic（走完整四步，产出新版本并通知全部线）
   - 线 agent 只 commit 本线记录目录 + 本线组件代码
4. **project-loop SKILL.md 同步改**（harness 侧，记录 harness impl-record/042）：主循环 RECORD 路径、新增「线与并行协议」节；「一次一个 Topic」收窄为「线内一次一个 Topic，线间并行」。

## 意外

- 旧 `.gitkeep` 已被 001–004 取代，迁移时删除（`git rm --cached` + 删文件），根目录不再需要占位。

## 验证

- [x] `git mv` 保留 001–004 历史；五目录就位（root 4 个记录，其余空目录 .gitkeep 占位）
- [x] PLAN.md 中 impl-record/001、002 的引用路径更新为 root/ 前缀
- [x] 新记录编号 005 = root/ 目录最大编号 004 + 1（线内规则自举生效）
