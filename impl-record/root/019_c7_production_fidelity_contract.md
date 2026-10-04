# root/019 · C7 形态保真契约立项（production-fidelity contract）

- 日期：2026-10-05
- 线：root
- 触发：用户裁决（原话）——"your nano-stack should include this judgement / not only the fucking algorithm, not the demo, i want to mock the production and learn the production, mock the production"。裁决对象 = 本轮对话沉淀的**语言/宿主判据**：不能只留在我嘴里当解释，必须固化为栈内契约，约束后续每个 DESIGN。

## 背景：判据是怎么来的（本轮调查链）

用户连续四轮追问 aibrix / production-stack 的语言分布，逐层核到源码：

1. 初答"aibrix 用 Go 因为 Envoy"被质疑过度推广 → 收窄为：**进程边界 = 语言边界**。
2. "路由数学语言无关"被暴怒质疑（"can you dont bull shit??? then why did the vllm production stack use the go to implement the router"）→ 修正：纯函数核确实语言无关，但**路由器组件**（热共享状态 + 长连接扇入 + K8s 集成）是全栈语言选择最敏感的组件；Envoy 锁定只解释 aibrix/llm-d，解释不了 production-stack。
3. "production-stack router 是 Rust"（网文背书）被用户本地打开源码证伪 → **本地源码 > 文章**：`vllm_router` = Python（初代 FastAPI）、`gateway_inference_extension` = Go（K8s Gateway API EPP 路线）、`operator` = Go、全仓库无 Cargo.toml。
4. 七行源码锚点表逐格 file:line 核验（aibrix gateway / controllers / ZMQ / aibrix_kvcache / downloader、production-stack 双 router），见契约 §1 表。

同步纠偏（同轮）：我曾主张"Go 的 goroutine/中间件样板不在学习范围"——用户质问 "who told you? if i dont ask you you skip this?"，无人授权，撤回；学习范围由用户定，我不裁剪。

## 交付物

`doc/contracts/production_fidelity.md`（C7 v1.0，冻结），六节：

1. **§1 语言/宿主判据**（canonical rule）：组件语言 = f(宿主进程, 嵌入接口, 生态母语)；进程边界 = 语言边界 = 契约边界 = 镜像边界。附七行源码锚点表。
2. **§2 DESIGN 必附 production mapping 节**：`| nano 组件 | 生产对标（file:line）| 宿主进程 | 生产语言 | nano 语言 | 降级声明 |`；缺节 = DESIGN 不合格（VERIFY 前置检查项）。降级声明必答三问：砍了什么 / 为什么 nano 尺度可砍 / 什么负载特征下失效（scale boundary）。
3. **§3 通道保真**：通道**类型**对应生产（HTTP / metrics scrape / KV 事件推送 / informer list-watch / P↔D 共享 L2）；KV 推送不许轮询伪装、状态感知不许定时全量拉取伪装；降级必须写进 mapping 表。
4. **§4 进程拓扑保真**：nano-aibrix 拓扑对齐 aibrix `cmd/` 四入口（plugins→gateway、controllers→autoscaler daemon（分期 3）、kvcache-watcher→KV 事件订阅者、console 不建）。
5. **§5 镜像边界**：每进程一镜像，新增进程必须新增 C4 表格条目；mock engine 复用 gateway 镜像是 C4 既批例外，不再扩大。
6. **§6 回溯应用**：t5 设计文档（platform/003）本次补节；T5c DESIGN 从第一版带 mapping；其余线下次修订补，不强制回溯。

## 决策

| # | 决策 | 依据 |
|---|---|---|
| ① | 判据固化为契约而非笔记——用户原话 "your nano-stack should include this judgement"；笔记会被忘，契约进 VERIFY 前置检查不会 | 用户裁决 |
| ② | C7 对全部线只读，修订走 root 线 Topic（与 C4/C5 同款流程） | 契约归属纪律（root/005 记录分线协议的延伸） |
| ③ | C7 与 C4/C5 的分工：**C7 管设计判据**（写 DESIGN 时怎么对齐生产形态），C4 管**构建交付**，C5 管**验证流程**；三者互不构成串行边（流程对齐，非代码依赖） | 文件头注记 |
| ④ | production mapping 的"生产对标"必须 file:line 锚定——不允许"对标 aibrix 网关"这种无锚说法 | 本轮 "who told you" 系列教训：锚定/推断/未决三态纪律 |
| ⑤ | 降级不是罪，隐瞒降级才是：mapping 表的降级声明列必填 + scale boundary 必写 | 设计原则 6（形态保真）的 operationalization |

## 关联

- 上一记录：root/018（slim base 落盘，C4 §3 排程兑现）
- 回溯应用：platform/003（t5 设计文档补 mapping 节，同日）
- PLAN.md：状态行 + 设计原则 6 追加 C7 指针
