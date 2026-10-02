# 003 · PLAN 增加进度甘特图

日期：2026-10-02

## 决策

1. 甘特图内嵌 PLAN.md（单一事实源，GitHub 渲染 mermaid），位置在「目标」之后——打开即见进度。
2. **天数 = 计划节奏跨度，非承诺**（依赖关系是硬约束，跨度随实际推进修正）——区别于时间估算承诺。
3. 结构：顺序链 T0a（done）→ T0b → T1a–e → T2 → T3 → T4 → T5 → T6，符合「一次一个 Topic」纪律；两个里程碑：M1 端到端 train→serve 首通（after T2）、M2 全栈闭环（after T6）。
4. T0b（minikube）排在 T1 前：跟随 PLAN 的 Topic 顺序；若实际先做 T1a，仅调日期不改依赖。

## 意外

无。

## 验证

- [x] mermaid 语法自查：任务名无 ASCII 逗号（中文括号/加号安全）、id 唯一、`after` 依赖闭合、milestone 0d
- [x] t0a 标记 done 与 impl-record/001 事实一致
