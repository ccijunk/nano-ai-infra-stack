# T5 · nano-aibrix 平台层（gateway / routing / autoscaler / mock engine）设计

状态：**DESIGN v3（2026-10-05，平台线转 Go——用户裁决 + C7 §1 判据落地，root/022）**｜v1（2026-10-04，algorithm-first）与 v2（C7 mapping 为纲）中分期 1/2 以 Python 交付（platform/001、002，LV1-b 34 passed）——**分期 3 以 Go 重写替代，Python 交付物由 git 历史保留**（语言决策演化 = 作品集证据）｜实现：`nano-aibrix/`（Go module + Python mock-engine 双载体）
契约输入：**C2 v1.2**（H1/H2/H4）、C4 v1.5（gateway/autoscaler 静态多阶段 + distroless；mock-engine 独立行；不提交 vendor；构建层序降噪）、C5 v2.3（Go LV1：golang 容器 + 模块缓存单例挂载）、**C7 v1.0（root/019）**、root/022（语言裁决）/ root/023（vendor 勘误）/ root/024（构建降噪）
上游消费：T6（deploy/ 编排 + loadgen 压测打本网关）；demos/ 压测
上游基座：无 nano 上游（PLAN 决策 8）→ folder 从零写；harness `repos/aibrix` 作只读源码映射

## 0. 设计方法与分期

v2 按 C7 把 production mapping 立为设计之纲；v3 的增量 = **语言格不再免检**：用户质询 "can you use go? / if you want to downgrade, you should tell the reason you have to downgrade" 揭穿 gateway 行的 Python 是未论证惯性——C7 §1 判据诚实应用（宿主✗ / 嵌入接口✗ / 生态母语→Go）后**无任何约束强制 Python**，故平台侧 daemon 转 Go（root/022）。降级声明从此必须回答语言格，且区分「have-to（宿主锁定）」与「declared（声明性取舍）」。

| 分期 | 内容 | 语言 | 状态 |
|---|---|---|---|
| 1 | 决策核（路由/autoscaler 公式/指标解析）+ mock engine | Python（先于 C7；分期 3 起 Go 重写、mock 留守） | ✅ platform/001 |
| 2 | HTTP 编排（转发/failover/自导 metrics）+ L2 镜像 | Python（FastAPI） | ✅ platform/002（34 passed）——**Go 重写后由分期 3 判绿替代** |
| 3 | **Go 重写 gateway + autoscaler daemon（client-go）+ mock-engine 独立镜像 + minikube LV2 + scale-to-zero** | **Go**（daemon）/ Python（mock） | 本设计主体（§2.2/§2.3/§4-V10–V13） |

## 1. production mapping（C7 §2 模板，设计之纲）

锚点均 file:line（2026-10-05 逐行核验）；降级声明 = C7 三问 + **语言格论证**（root/022 起：have-to / declared 必须标明）；**设计后果**列 = 该行对 nano 实现的硬约束。

| nano 组件 | 生产对标（file:line） | 宿主进程 | 生产语言 | nano 语言 | 降级声明 | 设计后果 |
|---|---|---|---|---|---|---|
| gateway HTTP 编排（`cmd/gateway`） | aibrix `pkg/plugins/gateway/`（Envoy ext_proc 扩展：[gateway_rsp_headers.go:23-25](file:///home/laeq/code/harness/training-ai-infra/repos/aibrix/pkg/plugins/gateway/gateway_rsp_headers.go#L23-L25)） | 独立 ext_proc gRPC 服务进程，挂在 Envoy 数据面之后 | Go | **Go**（静态二进制 + distroless，root/022） | **砍**：Envoy 数据面、ext_proc 流式协议。**可砍**：nano 流量个位数并发，`httputil.ReverseProxy` 直连足够。**失效**：高并发长连接扇入（千级并发下单进程同步转发放大尾延迟）。**语言 have-to？无**——宿主/嵌入接口均不锁，判据指向 Go；v1/v2 的 Python 是未论证惯性，已纠 | gateway = **Go 静态二进制**（`CGO_ENABLED=0`，对齐 aibrix `Dockerfile` L24/28）；C2 全透传、failover 逐 pod 至多一次 |
| 路由策略（`internal/strategy`） | [simple_session_affinity.go:106-144](file:///home/laeq/code/harness/training-ai-infra/repos/aibrix/pkg/plugins/gateway/algorithms/simple_session_affinity.go#L106-L144)（fnv1a + HRW）、`algorithms/pd/token_load_tracker.go` | 同 gateway 进程（`algorithms/*.go` 纯函数） | Go | **Go**（同语言对标——零降级） | 纯函数核；砍策略热更新/配置面。**失效**：策略规模大增时 registry 无灰度切换 | fnv1a 用 Go 原生 uint64 溢出语义 = aibrix 同款常数直接对齐（v1 的 Python 掩码是语言税，Go 下消失） |
| pod 状态源（`internal/pool`） | [pkg/cache/informers.go:69-93](file:///home/laeq/code/harness/training-ai-infra/repos/aibrix/pkg/cache/informers.go#L69-L93)（SharedInformerFactory → Pods().Informer() + WaitForCacheSync） | gateway 进程内 client-go informer 缓存 | Go | **Go + client-go**（生产同款库——零降级） | 分期 2 = static provider（启动参数）；分期 3 = informer provider。**失效**（static）：pod 动态伸缩时表指向死 pod/新 pod 不可见 | Provider 接口可替换（§2.2）；**C7 §3 红线：不得定时全量拉取伪装 informer**；PLAN L162 的 list-watch 锚在 Go 里原味落地 |
| autoscaler 决策核（`internal/autoscaler` + `cmd/autoscaler`） | [workload_scale.go:212](file:///home/laeq/code/harness/training-ai-infra/repos/aibrix/pkg/controller/podautoscaler/workload_scale.go#L212) `SetDesiredReplicas`；进程 = `cmd/controllers/main.go`（[Dockerfile:24,28](file:///home/laeq/code/harness/training-ai-infra/repos/aibrix/build/container/Dockerfile#L24-L28)） | **独立 controller daemon** | Go | **Go + client-go**（同语言对标——零降级） | **砍**：KPA stable/panic 双轨 → HPA reactive 公式。**可砍**：nano 负载无突发模式。**失效**：突发流量 panic window 追不上 | 独立进程 + 独立镜像 `autoscaler:t5`（C7 §4/§5）；Scale 写回经 client-go scale client，对齐 workload_scale.go 决策→写回边界 |
| mock engine（`src/nano_aibrix/mock_engine.py`） | 无直接对标（测试替身）；C2 schema 锚 vllm `entrypoints/openai/completion/protocol.py:61,64,281-282` | 生产对应物 = vllm 引擎进程（Python） | Python | **Python（declared，非 have-to）** | 替身无生产语言可镜像；被模拟对象是 Python 进程，同语言行为模拟最直接；LV1 pytest 面零改动；抛弃型组件，语言不是学习对象 | 独立镜像 `mock-engine:t5`（C4 v1.3 起；原「复用 gateway 镜像」例外随 gateway 转 Go 废止） |
| 网关自身 metrics（`/metrics`） | aibrix gateway 指标经 Envoy/Prometheus 体系暴露 | 同 gateway 进程 | Go | **Go**（prometheus client_golang） | scrape 通道类型与生产一致；砍 Grafana 面板与告警规则面 | `nano_gateway_routed_total{strategy,pod}`（计数 = 转发尝试含失败）；分期 2 的「每 app 独立 CollectorRegistry」在 Go 默认全局 registry 下自然成立（单二进制单 registry） |

### 1.1 通道矩阵（C7 §3：现状 vs 目标）

| 生产通道 | 现状 | 目标 |
|---|---|---|
| HTTP API 调用 | ✅ 分期 2（Python）；分期 3 Go 重写 | 保持（C2 全透传） |
| Prometheus 指标抓取 | ✅ 分期 2；Go 重写用 expfmt 解析 + promhttp 导出 | 分期 3：autoscaler 经 kube-prometheus-stack 查询 |
| 引擎 KV 事件推送（ZMQ，`Dockerfile.gateway` L41/47 CGO_ENABLED=1 -tags=zmq） | ❌ 未建 | **不在分期 3**：消费者 = T5b 前缀影子索引，事件源 = 真引擎 KV 语义（T3/T4）或 T5c offload 事件；传输选型（Go ZMQ + cgo 对齐 aibrix `-tags=zmq` vs 显式声明的等价物）= **T5b DESIGN 决策** |
| K8s 状态感知（informer list-watch） | ❌ static provider | **分期 3 核心：client-go informer**（v2 未决项①就此收敛——root/022 裁决②）；验收含「杀 pod → 状态收敛」断言 |
| P↔D KV 共享（C6 存储） | ❌ | T5b（介质 = T5c L2，P/D 无直连） |

## 2. 组件设计（从 §1 mapping 反推；Go module 布局对齐 aibrix `cmd/` 形态）

```
nano-aibrix/
├── go.mod                    # go 1.22（锚 aibrix go.mod 1.22.5）；pin = go.sum，不提交 vendor（C5 v2.3 / root/023）
├── cmd/
│   ├── gateway/main.go       # 对齐 aibrix cmd/plugins 形态
│   └── autoscaler/main.go    # 对齐 aibrix cmd/controllers 形态（分期 3）
├── internal/
│   ├── strategy/             # round_robin / least_queue / session_affinity
│   ├── pool/                 # EnginePool：static provider → informer provider
│   ├── metrics/              # expfmt 解析 + client_golang 自导出
│   └── autoscaler/           # HPA 公式 + Scale 写回（分期 3）
├── src/nano_aibrix/          # Python 留守：mock_engine.py（宿主锁定/declared）
├── tests/                    # pytest（mock engine）
├── Dockerfile                # gateway:t5（多阶段静态）
├── Dockerfile.autoscaler     # autoscaler:t5（分期 3）
└── Dockerfile.mock-engine    # mock-engine:t5（py312-slim）
```

### 2.1 路由（`internal/strategy`，Go 重写）

```go
type PodView struct {
    Name    string             // pod 名（日志/指标标签）
    Addr    string             // "host:port"，转发目标
    Metrics map[string]float64 // 该 pod 最新 /metrics 快照（如 nano_queue_depth）
}

type RouteRequest struct {
    RequestID string
    Model     string
    Header    http.Header       // 原样携带（session 头从这里取）
}

type Strategy interface {
    Name() string
    Route(req RouteRequest, pods []PodView) (PodView, error)
}

func RegisterStrategy(name string, f Factory) error // 重名 error（对齐 C3 registry 纪律）
func BuildStrategy(name string) (Strategy, error)   // 未知名 error
```

| 策略 | 语义 | 源码映射 |
|---|---|---|
| `round_robin` | 轮询基线（atomic counter） | aibrix 网关默认行为；对照 k8s Service iptables 轮询语义 |
| `least_queue` | 取 `Metrics["nano_queue_depth"]` 最小者；并列取 Addr 字典序（确定性） | `algorithms/pd/token_load_tracker.go`（load-aware 思想 nano 化） |
| `session_affinity` | Rendezvous hashing（HRW）：`score = fnv1a(sessionKey ‖ addr)`，取最高者；**网关零状态** | [simple_session_affinity.go:106-144](file:///home/laeq/code/harness/training-ai-infra/repos/aibrix/pkg/plugins/gateway/algorithms/simple_session_affinity.go#L106-L144)；session 头名对齐 [constants/gateway.go:21,25](file:///home/laeq/code/harness/training-ai-infra/repos/aibrix/pkg/constants/gateway.go#L21-L25)（`x-session-id` / `x-aibrix-session-key`） |

fnv1a 常数与 aibrix 同款（offset 14695981039346656037 / prime 1099511628211）；Go 原生 uint64 溢出 = Go 语义，无需掩码（v1 Python 掩码消失）。

### 2.2 pod 状态源（`internal/pool`）

```go
type Provider interface {
    Pods() []PodView     // 当前 pod 视图（快照语义）
    Ready() bool         // informer provider：WaitForCacheSync 结果；static 恒 true
}
```

- **static provider（分期 2 形态的 Go 重写）**：`--engines` 逗号分隔 + 按需 `/metrics` scrape；不可达 pod 保留空 Metrics。
- **informer provider（分期 3）**：client-go `SharedInformerFactory` → `Pods().Informer()` + `WaitForCacheSync`——生产同款库同款模式（informers.go L69-93）。**C7 §3 红线：不得定时全量拉取伪装**。
- **LV2 拓扑裁决（2026-10-05，用户「I want the aibrix mechanism」→ B 案）**：分期 3 gateway = **informer provider 主形态 + 直拨 pod IP:port**——对齐 aibrix 真机制：路由结果 = pod 地址（[router.go:354-358](file:///home/laeq/code/harness/training-ai-infra/repos/aibrix/pkg/plugins/gateway/algorithms/router.go#L354-L358) `SetTargetPod` → `TargetAddress()`），ext_proc 写 target-pod header 由 Envoy 定向（[gateway_rsp_headers.go:46](file:///home/laeq/code/harness/training-ai-infra/repos/aibrix/pkg/plugins/gateway/gateway_rsp_headers.go#L46)）——**kube-proxy / Service ClusterIP 不在转发路径**。推论：① `least_queue`/`session_affinity` LV2 全真（per-pod 决策可行，「LV2 仅连通性」旧限制作废）；② 每 pod /metrics 刷新归 provider 所有（对齐 aibrix Store 的 per-pod 指标 + backoff 所有权，[cache_metrics_test.go:780-792](file:///home/laeq/code/harness/training-ai-infra/repos/aibrix/pkg/cache/cache_metrics_test.go#L780-L792)），填充 `PodView.Metrics`；③ Service 降为可选 headless 稳定名（对标 [resources.go:64-101](file:///home/laeq/code/harness/training-ai-infra/repos/aibrix/pkg/controller/modeladapter/resources.go#L64-L101) `ClusterIP: None`），T6 manifest 定去留；④ autoscaler 侧不变（独立 informer + Scale 写回）；⑤ autoscaler 多 pod 信号聚合 = **max**（per-pod target 语义自洽，avg 掩盖不均衡）——declared。曾讨论的 Service ClusterIP 方案 A（gateway 拨稳定名 / 零 K8s 依赖 / k8spool 隔离包）就此废弃——未入过档，本条即唯一记录。（platform/009 声明）
- **scale-from-zero 触发源（已裁决，platform/008；原未决项②收敛）**：信号由**非零组件（gateway）**产生，autoscaler 经 Prometheus 消费——gateway 新增 `nano_gateway_no_upstream_total` counter（`ErrNoReadyPod` → 502 时递增；现有 routed/failover 计数均不发（无转发尝试），复用它们会污染语义）→ autoscaler 侧 `rate(...)>0`（短窗）→ 无论引擎指标有无，desired ≥ 1；首个 pod 就绪后正常双信号接管。gateway 不承担写路径（Scale/RBAC 仍不入 gateway；读路径 informer 化见上条 B 案裁决）；请求排队/activator 形态声明不做（C2 网关只转发，502 即拒绝）。被否候选：`absent()` 告警做控制面（延迟不可控）、预留 1 pod 底线（与 V12 to-zero 冲突）、gateway 直调 Scale API（拖 client-go/RBAC 进 gateway）。aibrix KPA 同题解法 = queue-proxy activator（nano 无此组件，gateway 即 activator 信号源）。
- （v2 未决项①已收敛：client-go，root/022 裁决②。）

### 2.3 autoscaler（`internal/autoscaler` + `cmd/autoscaler`，分期 3）

```go
type ScalingPolicy struct {
    MinReplicas        int32
    MaxReplicas        int32
    TargetQueueDepth   float64 // 每 pod 目标排队数（HPA 式 target value）
    TargetKVUtilization float64 // 0..1
}

funcHPAReplicas(current int32, metric, target float64) int32
// ceil(current * metric / target)；current=0 视为 1（避免 0×任意=0 死锁）

func DesiredReplicas(current int32, m MetricsSnapshot, p ScalingPolicy) int32
// 两信号各算一遍取 max（扩容优先），clamp [Min, Max]
```

- **daemon 形态**：独立进程 + 独立镜像（C4 v1.3）；client-go informer 模式 + workqueue/reconcile 循环——PLAN L162「kube controller 的 list-watch client 模式第一次落地」在 Go 里原味实现。
- **指标源**：kube-prometheus-stack 查询（client_golang/api）。
- **写回边界**：对齐 [workload_scale.go:212](file:///home/laeq/code/harness/training-ai-infra/repos/aibrix/pkg/controller/podautoscaler/workload_scale.go#L212) `SetDesiredReplicas`（决策→写回分界）——client-go scale client 写 engine Deployment 的 Scale subresource。
- KPA 双轨：stretch → chunk 3 实现（§2.4）。
- **分期 3 三项裁决（platform/008，用户批 "according to your recommendation"）**：
  - **① stabilization window**：autoscaler flag `--stabilization-window`；机制 = K8s HPA 下行取窗口内推荐值最大、上行即时（锚 K8s HPA 行为，通用知识）；生产默认 **300s**（K8s 默认值）；V12 测试 override 30s（declared 测试加速，K8s e2e 同款）。
  - **② scale-from-zero**：见 §2.2——gateway `nano_gateway_no_upstream_total` 信号源。
  - **③ hit ratio 缩容门：接口预留 + 降级运行**——chunk 2 缩容 = queue-only + 窗口（结构盲，declared）；`DesiredReplicas` 缩容路径预留 hit-ratio 输入挂点，T3 真 engine 暴露 `PrefixCacheStats` 兼容指标后启用；不阻塞于 T3（平台线不被引擎线卡死）。

**§2.4 KPA 双轨（chunk 3，stretch 兑现；三态标注）**

what/why：reactive trunk（hpa.go 单公式）对突发只有一条反应速度；KPA 双轨 = 长窗（稳定轨）+ 短窗（panic 轨）两条平行「信号→推荐」通路 + 模式开关——平时稳定轨平滑决策，突发时短轨接管、只扩不缩（突发期间不回头）。锚点：[kpa.go:30](file:///home/laeq/code/harness/training-ai-infra/repos/aibrix/pkg/controller/podautoscaler/algorithm/kpa.go#L30)、模式判据 kpa.go:91-96、双推荐 kpa.go:125-142、panic 高水位 kpa.go:168-185、速率护栏 kpa.go:117-118。

默认参数（aibrix 锚定）：`MaxScaleUpRate=2 / MaxScaleDownRate=2`（[context.go:108-109](file:///home/laeq/code/harness/training-ai-infra/repos/aibrix/pkg/controller/podautoscaler/context/context.go#L108-L109)）、`tolerance=0.1`（context.go:110-111）、`PanicThreshold=2.0`（context.go:115）、`StableWindow=180s / PanicWindow=60s`（[client.go:28-29](file:///home/laeq/code/harness/training-ai-infra/repos/aibrix/pkg/controller/podautoscaler/metrics/client.go#L28-L29)）。

接口签名：

```
type KPAConfig struct {  // 零值 = 关闭（legacy 单轨），显式构造才启用
    PanicThreshold     float64         // 2.0
    MaxScaleUpRate     float64         // 2.0：单 tick 上行 ≤ max(1, ceil(rate×cur))
    MaxScaleDownRate   float64         // 2.0：单 tick 下行 ≤ floor(cur/rate)
    UpTolerance        float64         // 0.1：目标 ±10% 带内不动作（kpa.go:121-138）
    DownTolerance      float64         // 0.1
}
// MetricsSnapshot 增稳定轨字段：QueueDepthStable / KVUtilizationStable
// （panic 轨 = 现有 instant max 查询；稳定轨 = avg_over_time((max(...))[w:])）
// Reconciler 增：KPA *KPAConfig + panicMode/maxPanicPods 状态（跨 tick 持有）
// Outcome 增 Mode string（"stable"/"panic"）
```

决策规则（Reconciler 内，kpa.go:168-185 的 nano 形态）：

1. panic 进入：`stable > 0 && panicTrack/stableTrack > PanicThreshold`（对任一信号取 max 比值）。**declared deviation**：aibrix 的 `stable<=0 → panic`（kpa.go:92-94）不采纳——panic 期禁缩容会把副本钉死在 high-water mark（kpa.go:177-185），与 platform/008 ① 及 V12 to-zero 冲突；冷启动场景由 ② demand floor + HPAReplicas(0→1) 覆盖（V12c 实证）。
2. panic 期：desired = max(dspc, dppc)（kpa.go:170-175 边角：稳定推荐更大按大者），且 `desired ≥ maxPanicPods`（高水位，只扩不缩）；**高水位按 panic episode 生命周期**——进入（rising edge）与退出（falling edge）都复位为当前副本（declared deviation：aibrix 的 maxPanicPods 单调不复位，kpa.go:178-185，跨 episode 携带会让下一 episode 的入口 tick 绕过规则 3 的速率护栏——LV2 实证第二次突发 1→10 单跳；nano 以规则 3 不变量优先）。
3. 速率护栏两向 clamp（kpa.go:117-118）：上行 `max(1, ceil(rate×cur))`，下行 `floor(cur/rate)`——chunk 2 的 1→10 一步登顶被 2 倍率逐 tick 化。
4. 与 platform/008 ①③ 组合：panic 高水位先行否决下行；非 panic 期下行仍走 Stabilizer 窗口 + Guard（chunk 2 语义原样保留）；上行写前喂窗口（K8s HPA feed 语义不变）。
5. 算法选择：`--algorithm hpa|kpa`（默认 hpa = chunk 2 验收面不动；kpa 显式启用——对齐 aibrix ScalingStrategy 选择形态）。

验证标准：LV1 容器内 Go 测试——panic 进入/退出、高水位禁缩、双轨取 max 边角、速率 clamp、tolerance 带内 hold、**真空闲（双零）不进 panic**（deviation 回归）；chunk 2 全部既有测试不回归。LV2：manifest 切 `--algorithm kpa` 重跑 V10–V13 全绿（V12b to-zero 与 V12c from-zero 在 KPA 下复验）。

**指标选型（分期 3 DESIGN 输入；2026-10-05 裁决，platform/007；三态标注）**

| 指标 | 生产锚点 | 反馈的物理量 | 缩放角色 |
|---|---|---|---|
| `nano_queue_depth` | vLLM waiting 计数（[scheduler.py:2805](file:///home/laeq/code/harness/training-ai-infra/repos/vllm/vllm/v1/core/sched/scheduler.py#L2805)）；gauge 家族 [loggers.py:498-503](file:///home/laeq/code/harness/training-ai-infra/repos/vllm/vllm/v1/metrics/loggers.py#L498-L503) | **负载**——请求数守恒量（L=λW），不受共享结构混淆（锚定） | 扩容 + **缩容的唯一负载触发**（决策） |
| `nano_kv_cache_utilization` | `1 − free/total` 块级反推：[block_pool.py:869-880](file:///home/laeq/code/harness/training-ai-infra/repos/vllm/vllm/v1/core/block_pool.py#L869-L880) → [loggers.py:566-573](file:///home/laeq/code/harness/training-ai-infra/repos/vllm/vllm/v1/metrics/loggers.py#L566-L573) | **显存容量天花板**——共享块计一次；对共享结构敏感（锚定；歧义=f(负载,共享) 复合量，推断） | 扩容触发之一（max 合流）；**缩容仅作护栏**（池不满不缩），不作负载信号（决策） |
| `nano_gateway_routed_total`/`nano_gateway_failover_total` | aibrix CounterVec 形态：[prefix_cache.go:79-119](file:///home/laeq/code/harness/training-ai-infra/repos/aibrix/pkg/plugins/gateway/algorithms/prefix_cache.go#L79-L119)、`/metrics` 挂载 [gateway.go:779](file:///home/laeq/code/harness/training-ai-infra/repos/aibrix/pkg/plugins/gateway/gateway.go#L779) | 路由分布 + 上游健康（锚定） | 网关自观测，不参与扩缩（决策） |
| 观测组：`nano_ttft_seconds`/`nano_tpot_seconds`/token 计数/`nano_running_batch` | vLLM metrics logger 同名家族 | SLO 后视镜（滞后指标） | **不驱动扩缩**，只作效果验收读数（决策） |
| prefix hit ratio（`PrefixCacheStats.queries/hits`，token 粒度） | [stats.py:115-129](file:///home/laeq/code/harness/training-ai-infra/repos/vllm/vllm/v1/metrics/stats.py#L115-L129)；get-and-reset [kv_cache_manager.py:238-248](file:///home/laeq/code/harness/training-ai-infra/repos/vllm/vllm/v1/core/kv_cache_manager.py#L238-L248) | 共享结构（锚定） | **未决（chunk 2 DESIGN）**：mock 无共享模型不造数；T3 真 engine 到位后可作缩容共谋证据（推断） |
| CPU/GPU utilization | ——（无 vllm/aibrix 主信号地位） | 通用资源水位 | 不实现（推断：compute-bound 下满载 ≠ 过载，与 LLM 积压不相关） |

裁决依据（推断层）：KV utilization 单独不可逆推请求数——scale-up 由 `DesiredReplicas` 双信号 max 兜底（queue 补"多而瘦"盲区），scale-down 无兜底，故缩容触发只用 queue_depth。KV 低 ≠ 真闲（共享率升高同样拉低读数），且摘 pod 销毁 prefix cache → 剩余 pod 全量重算 → 两信号反弹（flapping）；时机不对称：上行即时、下行需 stabilization window（K8s HPA 默认 300s，通用知识）——**窗口取值 chunk 2 DESIGN 裁决**；摘除协议参照 aibrix drain（[podset_controller.go:45](file:///home/laeq/code/harness/training-ai-infra/repos/aibrix/pkg/controller/podset/podset_controller.go#L45)）。

### 2.4 指标（`internal/metrics`，Go 重写）

- 引擎 `/metrics` 解析：**直接移植 Python 解析器**（malformed 行跳过不 crash + 扁平 `name→samples` 视图；platform/006 偏差①——设计原定 `expfmt.TextParser`，因其 typed families 报错语义与 C2 契约不符而弃）→ Prometheus text format 0.0.4，C2 §metrics 8 项 `nano_*`。
- 网关自导出：`client_golang` + `promhttp`——`nano_gateway_routed_total{strategy,pod}` counter（计数 = 转发尝试含失败，platform/002 语义保持）。

### 2.5 mock engine（`src/nano_aibrix/mock_engine.py`，Python 留守，已交付）

C2 v1.2 全兼容 stub（platform/001 交付，不变）：`ThreadingHTTPServer`、请求校验/默认值/`cmpl-` 包络/usage、7 项 `nano_*` 真实计数、404/422/503 三路径（`--fail-rate`/`--overload`）。语言 = Python（declared，§1 mapping 行）。分期 3 获独立镜像 `mock-engine:t5`（C4 v1.3）。

### 2.6 HTTP 编排层（`cmd/gateway` + `internal/`，Go 重写）

`net/http` + `httputil.ReverseProxy`：`/v1/completions` 收请求 → `BuildStrategy(cfg).Route()` 选 pod → ReverseProxy 转发 → C2 H2 透传（不重写错误体）→ **failover**：连接错误或 503 `engine_overloaded` 换下一 pod（策略首选排头、逐 pod 至多一次；经自定义 Transport/ErrorHandler 实现）→ 全 503 透传最后引擎错误、全不可达 502 `gateway_unreachable` → `/metrics`（promhttp）、`/health`、`/v1/models`（透传）。CLI：`--engines/--strategy/--host/--port` + env `NANO_ENGINES/NANO_STRATEGY` + `-version`（C4 §6 自检）。分期 2 的 Python 语义逐条保持（platform/002 决策表为重写的验收对照）。

## 3. 契约落点（逐条）

| 契约 | 条款 | 本设计落点 |
|---|---|---|
| C2 v1.2 | 端点/字段/错误/指标 schema | mock engine 全量实现；网关透传不改造 |
| C2 H1 | 路由策略可插拔 | §2.1 `Strategy` 接口 + registry |
| C2 H2 | error code 开放命名空间 | 网关透传；mock engine 的 code 集合即 C2 表 |
| C2 H4 | 引擎请求作用域 | mock engine 无任何跨请求状态 |
| C4 v1.5 | `gateway:t5`/`autoscaler:t5` 静态多阶段 + distroless；`mock-engine:t5` 独立行；R4 上下文 = stack 根；不提交 vendor；构建层序 = manifests 先拷 + `go mod download` 单独成层（root/024） | §2 布局三个 Dockerfile；R6 自检 = `-version` / import 冒烟 |
| C5 v2.3 | Go LV1-a（golang 容器 + `.cache/go-mod` 模块缓存单例挂载，root/023 勘误）；Python 替身 pytest；LV2 minikube | §4 验证标准 |
| **C7 v1.0** | §1 mapping（含语言格论证）/ §1.1 通道矩阵 / §2.2 状态源红线 / §2.3 进程+镜像拓扑 / §4 通道与拓扑验收 | 全文——v3 = C7 + root/022 的首个全量应用 |

## 4. 验证标准

**V1–V6（分期 1 语义，Go 重写复验，LV1-a = golang 容器 + 模块缓存单例挂载）**：断言语义与 platform/001 完全同源，载体换 Go——

| # | 断言（Go 形态） |
|---|---|
| V1 | registry 纪律：未知名 `BuildStrategy` → error；重名注册 → error |
| V2 | `round_robin` 对 3 pod 均匀覆盖（12 请求各 4 次）；`least_queue` 永选最小队列、并列取 addr 字典序 |
| V3 | `session_affinity`：同 key 在 pod 子集变化下命中同一 pod；pod 消失时落到其余 pod 且对同 key 确定 |
| V4 | `HPAReplicas` 公式（含 current=0→1）；多信号取 max；clamp；单调性 |
| V5 | mock engine C2 一致性（pytest 留守，不变） |
| V6 | expfmt 解析：带标签 sample → 嵌套 map；忽略 HELP/TYPE |

**V7–V9（分期 2 语义，Go 重写复验，LV1-b 或 go test + httptest）**：转发 + round_robin spread（`nano_gateway_routed_total` 尝试计数语义）、failover（503 换 pod / 全 503 透传 / 全不可达 502）、health/models 透传、least_queue、session affinity e2e。platform/002 的 34 passed 是 Python 对照基线，Go 复验同断言集。

**V10–V13（分期 3，LV2 minikube）**：

| # | 断言 |
|---|---|
| V10 | **拓扑**：autoscaler = 独立 Pod（`autoscaler:t5` 静态镜像），gateway = 独立 Pod（`gateway:t5` 静态镜像），mock engine = 独立 Pod（`mock-engine:t5`）——三镜像三进程（C4 v1.3 §3） |
| V11 | **通道**：pod 状态经 client-go informer 收敛——`kubectl delete pod` 后网关表在 watch 延迟内剔除；autoscaler 扩容出的新 pod 对网关可见（static provider 不可通过此项） |
| V12 | **scale**：压流量 → engine Deployment replicas 上升至 clamp 上界；静默 → scale-to-zero；scale-from-zero 按 §2.2 未决项② 的分期 3 裁决验收 |
| V13 | **镜像**：三镜像各有 C4 行 + R6 自检通过（Go `--version` / mock import 冒烟）；`minikube image load` 后 Pod 正常拉起 |

## 5. 明确不做

- **prefix-aware 路由**：需真引擎 prefix/radix cache 内省——T3/T4 就绪后加（`PodView.Metrics` 新键已预留）；完整形态（影子索引 + KV 事件推送）归 **T5b**（其 daemon 语言随本裁决 = Go），传输选型 T5b DESIGN 定（§1.1 第三行）
- **PD 分离路由**：T5b stretch
- **KPA 双轨**：stretch（§2.3）
- **Grafana 面板/告警规则**：kube-prometheus-stack 只取 autoscaler 需要的 Prometheus server；可视化面归 T6
- **kvcache-watcher 对标物**：不建于 T5——消费者（KV 事件订阅 → 影子索引）与 T5b 绑定，届时随 T5b 一并设计或显式声明缺省（C7 §4 允许声明式缺省）
- **多模型路由（aibrix ModelAdapter 机制）**：aibrix 的请求级 model→pod 分流 = `ModelAdapter` CRD（[api/model/v1alpha1/modeladapter_types.go:144](file:///home/laeq/code/harness/training-ai-infra/repos/aibrix/api/model/v1alpha1/modeladapter_types.go#L144)）声明 model→workload 映射 + controller reconcile（含 LoRA 装载，[pkg/controller/modeladapter/](file:///home/laeq/code/harness/training-ai-infra/repos/aibrix/pkg/controller/modeladapter/modeladapter_controller.go)）+ gateway 侧 informer 喂养的按模型 pod 索引（`ListPodsByModel`，C7 §1 锚 informers.go L69-93）+ 请求体 `model` 提取（[util_test.go:88-176](file:///home/laeq/code/harness/training-ai-infra/repos/aibrix/pkg/plugins/gateway/util_test.go#L88-L176)）。nano C2 v1.2 冻结单池形态。降级三问：①砍 model→pool 请求级维度；②nano 消费方为单一引擎族（单 Deployment），T5 学习目标 = 伸缩形态（informer/HPA/write-back），产品化路由与学习目标正交；③失效边界 = 同时服务多模型（各自 Deployment/独立 HPA）——需扩 C2 增 model→池映射层（gateway 结构变更）。（platform/009 声明）
- **LoRA 适配器机制（aibrix ModelAdapter 的装载面，与上条多模型正交的另一刀）**：aibrix 的 adapter 生命周期 = ModelAdapter CR → controller reconcile 下载 artifact（huggingface:// / s3://，[samples/adapter/adapter.yaml](file:///home/laeq/code/harness/training-ai-infra/repos/aibrix/samples/adapter/adapter.yaml)）→ 装载到 podSelector 命中 pods（[modeladapter_controller.go](file:///home/laeq/code/harness/training-ai-infra/repos/aibrix/pkg/controller/modeladapter/modeladapter_controller.go)）→ headless Service + EndpointSlice 维护（[resources.go:64-101](file:///home/laeq/code/harness/training-ai-infra/repos/aibrix/pkg/controller/modeladapter/resources.go#L64-L101)）。nano 声明**推迟（so far）**：①砍 adapter CRD/controller/装载全链；②nano 权重 = C1 单一 safetensors（char-level 微模型），无基座+adapter 组合需求；模型注册面已由 B 案 label 机制覆盖（pod 标签即注册），T5 学习目标（informer/HPA/write-back）与 adapter 生命周期正交；③失效边界 = 基座模型 + 热插拔多 adapter 场景（多任务/多租户微调服务）——届时按 aibrix 五层链（CRD→controller reconcile→informer→按模型索引→请求体 model 提取）补齐。（platform/009 声明）
- **真引擎接入 = T6（T5 验收面保持 mock）**：nano-vllm（T3，engine/001）已按 C2 交付 /metrics、T5 是声明消费者（[PLAN.md:145](file:///home/laeq/code/harness/training-ai-infra/nano-ai-infra-stack/PLAN.md#L145)）；mini-sglang fork 已挂但 DESIGN 未写。即便如此，V10–V13 验收仍打 mock，真引擎接线发生在 T6 deploy/（[PLAN.md:171](file:///home/laeq/code/harness/training-ai-infra/nano-ai-infra-stack/PLAN.md#L171)：双引擎 Deployment+Service）。降级三问：①砍什么 = T5 验收面不接真引擎（PLAN.md:161「引擎未就绪时先对 mock 开发联调」的切换时刻在此显式化为 T6）；②为何 nano 可砍 = C2 双端冻结 + label 抽象（§2.2 补遗 B 案）使替换为 manifest 级（真引擎 pod 带 model 标签即被 gateway informer 收编，gateway/autoscaler 零代码改动）；且控制回路验收（kill pod→收敛、scale-to-zero）需确定性被控对象——mock 的 queue/kv 指标是可精确驱动的旋钮（mock_engine.py「Deterministic by design」），真引擎负载时序不可复现，minikube（4GB VRAM）反复拉杀 torch 引擎镜像代价过高；③失效边界 = C2 冻结面之外的引擎行为差异（/metrics exposition 细节、流式语义、模型加载时延）推迟到 T6 VERIFY 才暴露——T6 压测 Job 即该风险的验收面。（platform/009 声明）
