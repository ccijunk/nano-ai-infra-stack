# platform/004 · T5 设计 v2——按 C7 重构（mapping 为纲）

- 日期：2026-10-05
- 线：platform（T5）
- 触发：用户指令 "design again"——语境 = C7 落地后 platform/003 只做了**事后补节**（mapping 挂在文档末尾 §5），设计本体仍是 v1 的 algorithm-first 组织；用户裁决 "not only the algorithm, not the demo; mock the production" 要求判据塑造设计本身，不是打补丁。

## 变更

`doc/topics/t5_nano_aibrix.md` 重写为 DESIGN v2，无代码变更：

1. **组织反转**：production mapping 从尾节（platform/003 §5）提为 **§1 设计之纲**，每行新增「设计后果」列——宿主/语言/降级直接推出 nano 实现的硬约束；§0 声明 v1→v2 方法变更。
2. **分期 3 从一行表格变成真设计**（v2 新增设计量所在）：
   - autoscaler daemon = **独立进程 + 独立镜像** `nano-stack/autoscaler:t5`（C7 §4/§5 硬约束：禁止塞 gateway:t5 换 command；C4 表格行由分期 3 Topic 落地时增写）
   - EnginePool 状态源 static→watch 演进 + **两个未决项**（三态纪律，不预支）：① K8s 客户端形态（python client vs 裸 watch，判据候选已列）；② scale-from-zero 触发源（0 pod → 无 scrape 序列，v1 公式的 current=0→1 只解决算术不解决触发；候选三策已列）
   - 写回边界对齐 workload_scale.go L212（K8s Scale subresource）
3. **KV 事件推送通道的范围修正**：从「分期 3+」改为「T5b（消费者 = 影子索引就绪时）」——mock engine 无 KV 内容，分期 3 造通道是无消费者的 dead wire（有消费者原则）；传输选型归 T5b DESIGN。
4. **验收升级**：V10–V13 新增——拓扑断言（独立 Pod/镜像）、通道断言（杀 pod → watch 收敛，不得轮询伪装）、scale 断言（上压/归零/from-zero）、镜像断言（C4 行 + R6 自检）。
5. v1 已交付内容（接口签名、三策略、公式、V1–V6、LV1-b 34 passed）原样保留不重议。

## 决策

| # | 决策 | 依据 |
|---|---|---|
| ① | mapping 表做设计之纲而非附录——「设计后果」列把 C7 判据变成约束推导的起点 | 用户裁决 "design again" 的直接对象；C7 §2 |
| ② | autoscaler 独立镜像（新 Dockerfile，C4 增行推迟到分期 3 Topic 落地时写）——设计只声明占位，不越线改 C4 | C7 §5；C4 是 root 线写域，platform 只在自家 Topic 内消费 |
| ③ | KV 推送通道移出分期 3、挂到 T5b——消费者不存在就不造通道 | 有消费者原则（PLAN 原则 7）；修正 v1「分期 3+」的含糊措辞 |
| ④ | scale-from-zero 触发源标**未决**并列候选，不即兴指定方案 | 三态纪律（锚定/推断/未决）；"python client 的 list-watch" 即兴教训 |
| ⑤ | kvcache-watcher 对标物不建于 T5，随 T5b 设计或声明缺省 | C7 §4 允许声明式缺省；无消费者的 daemon 不建 |

## 验证

纯设计文档重写，无代码/镜像影响；LV1-a（V1–V6）与 LV1-b（34 passed，platform/002）结论不受影响。

## 关联

- root/019（C7 立项）、platform/003（首次回溯补节——其 §5 位置被本版 §1 取代，记录保留作历史）
- 下一 Topic：T5 分期 3——DESIGN 时先裁 §2.2 两个未决项（客户端形态、from-zero 触发源），IMPLEMENT 按 V10–V13 验收
- 本 Topic（T5 设计 v2）完成；T5 主线待分期 3 交付后整体完成，待回写甘特图
