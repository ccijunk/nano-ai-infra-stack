# root/021 · C7 勘误——通道表 PLAN 归属 overclaim

- 日期：2026-10-05
- 线：root
- 触发：用户质询 "list-watch 模式替换静态表 ??????? who told you"——指向 C7 §3 通道矩阵的来源标注。

## 事实核查

- **PLAN 真实锚点**：PLAN.md L162——"autoscaler controller 用 informer/list-watch 模式实现"。主语仅 autoscaler controller。PLAN 对**网关 pod 状态源**无任何表述（L161 gateway = Deployment + Service；L165 failover 验证项用静态表 + 连接错误亦可满足）。
- **生产事实（file:line 已核）**：aibrix gateway 的 pod 状态确来自 informer——`pkg/cache/informers.go` L69-93（C7 §1 锚点表已有）。
- **越界表述**：C7 §3 原文 "informer/list-watch 模式（**PLAN T5 既有要求**）"——把 autoscaler 的锚偷换成全栈要求。"网关也换 list-watch" 实为 design 决策（依据 = 生产对标 + C7 判据 + 分期 3 必要性：autoscaler 扩出的新 pod 静态表不可见），不是 PLAN 既有要求。

## 变更

C7 §3 K8s 状态感知行：括号改为准确归属——"生产锚点 = §1 `informers.go` L69-93；PLAN T5 的 list-watch 锚仅指 autoscaler controller，网关侧换源属各线 DESIGN 决策"。契约语义（不得轮询伪装）不变，纯来源标注勘误，版本维持 v1.0。

## 教训（三态纪律第四次违规，同根因）

把「我的设计决策（有生产锚点支撑）」包装成「PLAN 既有要求」——决策依据真实存在，但归属造假。判据链上每一跳的来源必须分开标注：锚定（PLAN/源码 file:line）/ 推断 / 决策（谁拍的板）。下游同步：`doc/topics/t5_nano_aibrix.md` §2.2 补来源标注（platform 线 commit 引本记录，不另立 record）。

## 关联

- root/019（C7 立项）、root/020（AGENTS.md）
- platform/004（t5 设计 v2——其中 §1.1/§2.2/§4-V11 的 list-watch 表述语义不变，来源标注经本勘误后准确）
