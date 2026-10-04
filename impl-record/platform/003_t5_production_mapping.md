# platform/003 · T5 设计文档回溯补 production mapping 节（C7 首次应用）

- 日期：2026-10-05
- 线：platform（T5）
- 触发：C7 形态保真契约 §6 回溯应用清单（root/019，同日冻结）——用户裁决 "mock the production and learn the production"，判据必须进栈内 DESIGN 文档而非留在对话里。

## 变更

`doc/topics/t5_nano_aibrix.md` 新增 §5「production mapping（C7）」，无代码变更：

1. **mapping 表（C7 §2 模板，六行）**：gateway HTTP 编排 / 路由策略 / pod 状态源 / autoscaler 决策核 / mock engine / 网关 metrics——每行生产对标 file:line 锚定 + 宿主进程 + 生产语言 + nano 语言 + 降级声明（三问：砍了什么 / 为什么 nano 可砍 / 何时失效）。
2. **通道矩阵（C7 §3）**：五通道现状 vs 分期 3 目标——HTTP ✅、metrics scrape ✅、KV 事件推送（ZMQ）❌→分期 3+、informer list-watch ❌→分期 3、P↔D 共享 L2 ❌→T5b/T5c。

## 决策

| # | 决策 | 依据 |
|---|---|---|
| ① | mapping 节放文档末尾（§5）不插 §0 前——回溯补节保持原文档编号稳定，diff 最小 | 最小改动 |
| ② | 分期 3 的 K8s 客户端库**标注未决**（"客户端库未决，DESIGN 定"）——不在 mapping 表里即兴指定 python client | 三态纪律（锚定/推断/未决）；此前 "python client 的 list-watch" 即兴表述已被用户质询纠正 |
| ③ | 降级声明如实写失效边界（如 sync httpx 尾延迟、reactive 公式追不上突发流量），不粉饰 | C7 §2 降级三问的必答要求 |
| ④ | mock engine 行如实标"测试替身，无直接生产对标"，schema 锚 vllm protocol.py——不硬凑对标 | 锚定纪律 |
| ⑤ | EnginePool 行把分期 2 静态表明确标为降级形态，失效边界 = pod 动态伸缩时路由浪费一跳 | C7 §3：不得定时全量拉取伪装，分期 3 必须 list-watch |

## 验证

纯文档变更，无代码/镜像影响；LV1-b（34 passed，platform/002）结论不受影响。

## 关联

- root/019（C7 立项）、root/017（T5c 立项——T5c DESIGN 将从第一版带 mapping 节）
- platform/001（分期 1 决策核）、platform/002（分期 2 gateway HTTP）
- 下一 Topic：T5 分期 3（minikube + autoscaler daemon 化 + KV 事件推送通道 + scale-to-zero）——通道矩阵的 ❌ 项即其验收范围
