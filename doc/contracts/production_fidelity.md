# C7 · 形态保真契约（production-fidelity contract）

> 状态：**冻结 v1.0（2026-10-05，root/019）**
> 缘起：用户裁决——"not only the algorithm, not the demo; mock the production and learn the production"。
> nano-stack 的交付物不是算法移植，不是演示，是**生产形态的可学习缩小模型**：边界判据本身是学习对象。
> 本契约对全部线只读；修订 = root 线 Topic（与 C4/C5 同款流程）。

## 1. 语言/宿主判据（canonical rule）

**组件语言 = f(宿主进程, 嵌入接口, 生态母语)；进程边界 = 语言边界 = 契约边界 = 镜像边界。**

源码锚点表（生产参照，已逐行核verified 2026-10-05）：

| 生产组件 | 语言 | 宿主判据 | 锚点 |
|---|---|---|---|
| aibrix gateway（plugins） | Go | Envoy ext_proc 扩展（扩展通道仅 Go）；client-go informer 喂路由状态 | `gateway_rsp_headers.go` L23-25（ext_proc imports）；`pkg/cache/informers.go` L69-93（Pods().Informer() + WaitForCacheSync） |
| aibrix controllers | Go，静态二进制 | K8s controller 模式；`CGO_ENABLED=0` + distroless/static | `build/container/Dockerfile` L24、L28 |
| aibrix gateway 的 ZMQ | Go + cgo | 引擎 KV 事件订阅通道（非静态：`CGO_ENABLED=1 -tags=zmq`） | `build/container/Dockerfile.gateway` L41、L47 |
| aibrix_kvcache | Python | 引擎进程内：引擎 Python + 接口 Python ABC（`KVConnectorBase_V1`）+ importlib 按名加载 | `factory.py` L67-74、L105-114；connector L38-42、L1016；`cache_manager.py` 等 `import torch` |
| aibrix downloader/runtime（python/aibrix） | Python | 同 pod 独立进程（init/sidecar），工件生态（HF 模型/vllm API）决定 Python | `python/aibrix/aibrix/` 目录结构 |
| production-stack 旧 router（vllm_router） | Python | 无宿主绑定，FastAPI 自立 | `src/vllm_router/routers/files_router.py` |
| production-stack 新 router（gateway_inference_extension） | Go | 汇入 K8s Gateway API Inference Extension（EPP）生态（Envoy AI Gateway scheduler） | `src/gateway_inference_extension/*_picker.go`、`scheduler.patch` |

反例教训（语言选择的失效模式）："路由数学语言无关"只对纯函数核心成立；**路由器组件**（热共享状态 + 长连接扇入 + K8s 集成）是全栈语言选择最敏感的组件——Python 只在自带并发底座处出现（Ray actor）。

## 2. 每个 DESIGN 文档必附「production mapping」节

模板（缺节 = DESIGN 不合格，VERIFY 前置检查项）：

| nano 组件 | 生产对标（file:line） | 宿主进程 | 生产语言 | nano 语言 | 降级声明 |
|---|---|---|---|---|---|

**降级声明必答三问**：砍了什么？为什么 nano 尺度可砍？什么负载特征下失效（scale boundary）？

## 3. 通道保真（channel fidelity）

通信通道**类型**必须对应生产通道类型，不允许全走 HTTP 图省事：

| 生产通道 | nano 对应形态 |
|---|---|
| HTTP API 调用（含网关主动 prefill 调用） | HTTP（已有，C2） |
| Prometheus 指标抓取 | scrape + 文本解析（已有，分期 2） |
| 引擎 KV 事件推送（ZMQ） | 分期 3+：推送通道（ZMQ 或显式声明的等价物），不得轮询伪装 |
| K8s 状态感知 | informer/list-watch 模式（生产锚点 = §1 `informers.go` L69-93；PLAN T5 的 list-watch 锚仅指 autoscaler controller，网关侧换源属各线 DESIGN 决策），不得定时全量拉取伪装 |
| P↔D KV 共享 | 共享 L2 存储（PVC，C6 格式契约）；P/D 无直连 |

降级允许，但必须：写在 DESIGN 的 mapping 表里 + 注明 scale boundary。

## 4. 进程拓扑保真

nano-aibrix 进程拓扑对齐 aibrix `cmd/` 四入口：

| aibrix daemon | nano 对应 |
|---|---|
| `plugins`（Envoy ext_proc gateway） | gateway 进程（已有，分期 2） |
| `controllers`（含 podautoscaler） | autoscaler daemon（分期 3：从模块变进程，接 K8s API） |
| `kvcache-watcher` | KV 事件订阅者（分期 3+ 或 T5c 联动；不建则 DESIGN 声明缺省） |
| `console` | 无对标，**不建**（声明即可） |

## 5. 镜像边界

每进程一镜像（C4 既有规则）；新增进程必须新增 C4 表格条目——禁止把新 daemon 塞进现有镜像用 command 区分（mock engine 复用 gateway 镜像是 C4 既批例外，不再扩大）。

## 6. 回溯应用

- `doc/topics/t5_nano_aibrix.md`：platform/003 补 production mapping 节（2026-10-05）
- T5c DESIGN（未写）：按 §2 模板从第一版起带 mapping
- 其余线 Topic DESIGN 在各自下次修订时补节，不强制回溯
