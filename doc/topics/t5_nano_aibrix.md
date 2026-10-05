# T5 · nano-aibrix 平台层（gateway / routing / autoscaler / mock engine）设计

状态：**DESIGN v2（2026-10-05，按 C7 重构——组件从生产形态反推，mapping 为纲）**｜v1（2026-10-04，algorithm-first）：分期 1/2 已交付并 LV1-b 判绿（platform/001、002），技术内容原样并入本版 §2 不重议｜实现：`nano-aibrix/`（folder 自写，src layout：`src/nano_aibrix/`）
契约输入：**C2 v1.2**（server 契约 = 唯一代码间依赖；演进预留 H1 路由可插拔 / H2 error code 开放 / H4 引擎请求作用域）、C4 v1.2（L2 镜像 `gateway:t5`；分期 3 新增 autoscaler 行）、C5 v2.1（LV1-a/LV1-b/LV2 两级验证）、**C7 v1.0 形态保真（root/019——本版重构依据）**
上游消费：T6（deploy/ 编排 + loadgen 压测打本网关）；demos/ 压测（C2 声明其唯一消费者）
上游基座：无 nano 上游（PLAN 决策 8：aibrix 生产级无 nano 化）→ folder 从零写；harness `repos/aibrix` 作只读源码映射

## 0. 设计方法（v2 相对 v1 的变更）

v1 按「算法 → 编排 → 验证」组织，生产映射是事后补节（platform/003 的 §5）——这正是用户裁决否定的形态："not only the algorithm, not the demo; mock the production and learn the production"。v2 按 C7 重排：

- **§1 production mapping 是设计之纲**：每个组件先钉死生产对标（file:line / 宿主进程 / 语言 / 通道），**设计后果**从对标行直接推出，再进 §2 组件设计。
- 分期 1/2 已交付内容（接口签名、策略、公式、V1–V6）不重议，原样并入 §2；v2 的**新增设计量集中在分期 3**（autoscaler daemon 化、状态源演进、通道验收）。
- 通道类型保真（C7 §3）与进程拓扑保真（C7 §4）从"约束说明"升级为**验收断言**（§4）。

## 1. production mapping（C7 §2 模板，设计之纲）

锚点均 file:line（2026-10-05 逐行核验）；降级声明 = C7 三问（砍了什么 / 为什么 nano 可砍 / 何时失效）；**设计后果**列 = 该行对 nano 实现的硬约束。

| nano 组件 | 生产对标（file:line） | 宿主进程 | 生产语言 | nano 语言 | 降级声明 | 设计后果 |
|---|---|---|---|---|---|---|
| gateway HTTP 编排（`gateway.py`） | aibrix `pkg/plugins/gateway/`（Envoy ext_proc 扩展：[gateway_rsp_headers.go:23-25](file:///home/laeq/code/harness/training-ai-infra/repos/aibrix/pkg/plugins/gateway/gateway_rsp_headers.go#L23-L25) ext_proc imports） | 独立 ext_proc gRPC 服务进程，挂在 Envoy 数据面之后 | Go | Python（FastAPI） | **砍**：Envoy 数据面、ext_proc 流式协议、goroutine-per-request。**可砍**：nano 流量个位数并发，同步单循环足够。**失效**：高并发长连接扇入（千级并发下 sync httpx 放大尾延迟） | gateway 是**独立 HTTP 进程**（镜像 `gateway:t5`，已交付）；C2 全透传、failover 逐 pod 至多一次（platform/002 已实现） |
| 路由策略（`router.py`） | [simple_session_affinity.go:106-144](file:///home/laeq/code/harness/training-ai-infra/repos/aibrix/pkg/plugins/gateway/algorithms/simple_session_affinity.go#L106-L144)（fnv1a + HRW）、`algorithms/pd/token_load_tracker.go`（load-aware 思想） | 同 gateway 进程（aibrix 算法是 `algorithms/*.go` 纯函数，无独立进程） | Go | Python | 纯函数核语言无关；砍策略热更新/配置面。**失效**：策略规模大增时 registry 无灰度切换 | 策略 = 纯函数模块 + registry（C2 H1 首次兑现，platform/001 已交付）；宿主与 HTTP 编排同进程 |
| pod 状态源（`gateway.py` EnginePool） | [pkg/cache/informers.go:69-93](file:///home/laeq/code/harness/training-ai-infra/repos/aibrix/pkg/cache/informers.go#L69-L93)（SharedInformerFactory → Pods().Informer() + WaitForCacheSync） | gateway 进程内 client-go informer 缓存 | Go | Python：分期 2 = 静态表 + 按需 scrape（已交付）；分期 3 = list-watch 模式 | **砍**：无 K8s——pod 表是启动参数不是 watch 出来的。**可砍**：分期 2 只验路由/failover 语义。**失效**：pod 动态伸缩时静态表指向死 pod（failover 兜住但路由浪费一跳） | EnginePool 的**状态源必须可替换**（static → watch）；分期 3 换源时**不得定时全量拉取伪装 informer**（C7 §3）；两个未决项见 §2.2 |
| autoscaler 决策核（`autoscaler.py`） | [workload_scale.go:212](file:///home/laeq/code/harness/training-ai-infra/repos/aibrix/pkg/controller/podautoscaler/workload_scale.go#L212) `SetDesiredReplicas`（决策→写回边界）；进程形态 = `cmd/controllers/main.go` 单二进制（[Dockerfile:24,28](file:///home/laeq/code/harness/training-ai-infra/repos/aibrix/build/container/Dockerfile#L24-L28) CGO_ENABLED=0 + distroless） | **独立 controller daemon**（非 gateway 进程内） | Go | Python：分期 1-2 = 进程内模块（已交付）；分期 3 = 独立 daemon | **砍**：KPA panic/stable 双轨 → HPA reactive 公式（§2.3，KPA 列 stretch）。**可砍**：nano 负载无突发模式。**失效**：突发流量 panic window 追不上 | C7 §4/§5 硬约束：分期 3 autoscaler 必须**独立进程 + 独立镜像**（新 Dockerfile → C4 表格增行）——禁止塞进 `gateway:t5` 换 command（mock engine 是既批例外，不扩大）；scale 写回对接 K8s Scale subresource，对齐 workload_scale.go 的决策→写回边界 |
| mock engine（`mock_engine.py`） | 无直接对标（测试替身）；C2 schema 锚 vllm `entrypoints/openai/completion/protocol.py:61,64,281-282` | 生产对应物 = vllm 引擎进程（Python） | Python | Python 纯 stdlib | 测试替身非生产组件；确定性伪文本替代模型前向 | C4 既批例外：复用 `gateway:t5` 镜像换 command，不再扩大 |
| 网关自身 metrics（`/metrics`） | aibrix gateway 指标经 Envoy/Prometheus 体系暴露 | 同 gateway 进程 | Go | Python（prometheus_client） | scrape 通道类型与生产一致；砍 Grafana 面板与告警规则面 | `nano_gateway_routed_total{strategy,pod}` 自导出（platform/002 已交付）；每 app 独立 CollectorRegistry |

### 1.1 通道矩阵（C7 §3：现状 vs 目标）

| 生产通道 | 现状 | 目标 |
|---|---|---|
| HTTP API 调用 | ✅ 分期 2（C2 全透传） | 保持 |
| Prometheus 指标抓取 | ✅ 分期 2（引擎 scrape + 网关自导出） | 分期 3：autoscaler 经 kube-prometheus-stack 查询 |
| 引擎 KV 事件推送（ZMQ，`Dockerfile.gateway` L41/47 CGO_ENABLED=1 -tags=zmq） | ❌ 未建 | **不在分期 3**：消费者 = T5b 前缀影子索引（有消费者原则），事件源 = 真引擎 KV 语义（T3/T4）或 T5c offload 事件——mock engine 无 KV 内容，通道无从谈起；传输选型（pyzmq PUB/SUB vs 显式声明的等价物）= **T5b DESIGN 决策**，本版不预支 |
| K8s 状态感知（informer list-watch） | ❌ 静态表 | **分期 3 核心**：list-watch 模式替换静态表；验收含「杀 pod → 状态收敛」断言 |
| P↔D KV 共享（C6 存储） | ❌ | T5b（介质 = T5c L2，P/D 无直连） |

## 2. 组件设计（从 §1 mapping 反推）

### 2.1 路由（`src/nano_aibrix/router.py`，分期 1 已交付）

```python
@dataclass(frozen=True)
class PodView:
    name: str                      # pod 名（日志/指标标签）
    addr: str                      # "host:port"，转发目标
    metrics: Mapping[str, float]   # 该 pod 最新 /metrics 快照（如 nano_queue_depth）

@dataclass(frozen=True)
class RouteRequest:
    request_id: str
    model: str
    headers: Mapping[str, str]     # 原样携带（session 头从这里取）

class Router(Protocol):
    name: str
    def route(self, request: RouteRequest, pods: list[PodView]) -> PodView: ...

_STRATEGIES: dict[str, type[Router]] = {}
def register_strategy(name: str) -> Callable   # 重名 ValueError（对齐 C3 registry 纪律）
def build_strategy(name: str) -> Router        # 未知名 KeyError
```

| 策略 | 语义 | 源码映射 |
|---|---|---|
| `round_robin` | 轮询基线（shared-prefix 稳定路由验证项的反例对照组） | aibrix `algorithms/` 无独立文件——网关默认行为；对照 k8s Service iptables 轮询语义 |
| `least_queue` | 取 `metrics["nano_queue_depth"]` 最小者；并列取 addr 字典序（确定性） | aibrix `algorithms/pd/token_load_tracker.go`（load-aware 思想 nano 化） |
| `session_affinity` | Rendezvous hashing（HRW）：`score = fnv1a(session_key ‖ addr)`，取最高者；**网关零状态** | [simple_session_affinity.go:106-144](file:///home/laeq/code/harness/training-ai-infra/repos/aibrix/pkg/plugins/gateway/algorithms/simple_session_affinity.go#L106-L144)；session 头名对齐 [constants/gateway.go:21,25](file:///home/laeq/code/harness/training-ai-infra/repos/aibrix/pkg/constants/gateway.go#L21-L25)（`x-session-id` / `x-aibrix-session-key`） |

fnv1a 用 aibrix 同款常数（offset 14695981039346656037 / prime 1099511628211，Go uint64 溢出语义 → Python 掩码 `& 0xFFFFFFFFFFFFFFFF`）。

### 2.2 pod 状态源（`gateway.py` EnginePool）

**已交付（分期 2）**：静态 addr 表（`--engines` 逗号分隔）+ 按需 `/metrics` scrape → `PodView`（不可达 pod 保留空 metrics）。

**分期 3 演进（本版新增设计，形态细节归分期 3 DESIGN）**：

- 状态源从「启动参数」换为「list-watch 模式」——对齐 §1 第三行生产对标；**C7 §3 红线：不得定时全量拉取伪装 informer**。来源标注（root/021 勘误后）：PLAN L162 的 list-watch 锚仅指 autoscaler controller；**网关换源是本设计的决策**（依据 = 生产对标 `informers.go` L69-93 + 分期 3 必要性：autoscaler 扩出的新 pod 静态表不可见），分期 3 DESIGN 连同未决项①②一并正式裁决。
- **未决项 ①（三态纪律，不预支）**：K8s 客户端形态——python client 库 vs 裸 watch HTTP API，分期 3 DESIGN 定；判据候选：依赖重量（python client 拖入 pydantic/urllib3 全家桶）vs 裸 watch 的 list-watch 协议实现成本（resourceVersion 续播、410 Gone 重连）。
- **未决项 ②**：scale-from-zero 触发源——0 pod → 无 scrape 序列 → autoscaler 无信号可算（v1 公式 current=0→1 只解决算术，不解决触发）；aibrix KPA 靠自家 metrics pipeline（queue-proxy 形态），nano 无此组件，分期 3 DESIGN 定（候选：网关 502/503 计数反推、Prometheus `absent()` 告警、预留 1 pod 底线放弃真 zero）。

### 2.3 autoscaler 决策核（`src/nano_aibrix/autoscaler.py`）

```python
@dataclass(frozen=True)
class ScalingPolicy:
    min_replicas: int
    max_replicas: int
    target_queue_depth: float      # 每 pod 目标排队数（HPA 式 target value）
    target_kv_utilization: float   # 0..1

def hpa_replicas(current: int, metric: float, target: float) -> int:
    """ceil(current * metric / target)；current=0 视为 1（避免 0×任意=0 死锁）。"""

def desired_replicas(current: int, metrics: MetricsSnapshot, policy: ScalingPolicy) -> int:
    """两信号各算一遍取 max（扩容优先），clamp [min, max]。"""
```

取舍（v1 已声明，维持）：KPA（`pkg/controller/podautoscaler/`）的 Knative 风格 stable/panic 双轨砍成 HPA reactive 主干，KPA 列 stretch。

**分期 3 daemon 形态（本版新增，C7 §4/§5 硬约束）**：

- **独立进程**：对齐 aibrix `cmd/controllers/main.go` 单二进制形态——不是 gateway 进程内的线程/协程。
- **独立镜像**：`nano-stack/autoscaler:t5`（新 Dockerfile，置于 `nano-aibrix/`，构建上下文 = stack 根）→ **C4 表格分期 3 增行**（该行归分期 3 Topic 落地时写入，本设计只声明占位）。
- **写回边界**：对齐 [workload_scale.go:212](file:///home/laeq/code/harness/training-ai-infra/repos/aibrix/pkg/controller/podautoscaler/workload_scale.go#L212) `SetDesiredReplicas`（决策→写回分界）——nano 侧写 K8s Scale subresource（`deploy/` 中 engine Deployment 的 `spec.replicas`）；分期 1-2 的「只算不写」边界随之消除。
- **指标源**：分期 3 起 autoscaler 经 Prometheus 查询（不再测试注入快照）——kube-prometheus-stack 进分期 3 范围（§1.1 矩阵第二行）。

### 2.4 指标解析（`src/nano_aibrix/metrics.py`，分期 1 已交付）

```python
def parse_prometheus_text(text: str) -> dict[str, dict[str, float]]:
    """{metric_name: {label_key=val,...: value}}；只取无 HELP/TYPE 的 sample 行。"""
def queue_depth_of(snapshot, engine_label: str) -> float   # 便捷取值
```

解析对象 = 引擎 `/metrics` 的 Prometheus text format 0.0.4（C2 §metrics 表 7 项 `nano_*`）。

### 2.5 mock engine（`src/nano_aibrix/mock_engine.py`，纯 stdlib，已交付）

C2 v1.2 全兼容 stub：`ThreadingHTTPServer` 实现 `POST /v1/completions`（校验/默认值/`cmpl-` 包络/usage）、`GET /v1/models`、`GET /health`、`GET /metrics`（7 项 `nano_*` 真实计数）+ C2 错误表三路径（404/422/503，503 由 `--fail-rate`/`--overload` 驱动）。纯 stdlib 动机：LV1-a 可测（无需 fastapi）+ 复用 `gateway:t5` 镜像换 command（C4 既批例外）。

### 2.6 HTTP 编排层（`src/nano_aibrix/gateway.py`，分期 2 已交付）

FastAPI app：`/v1/completions` 收请求 → `build_strategy(cfg).route()` 选 pod → `httpx` 转发 → 透传响应与错误（C2 H2）→ 连接错误或 503 换下一 pod（failover，策略首选排头、逐 pod 至多一次）→ 全 503 透传最后引擎错误、全不可达 502 → 网关自身 `/metrics`（`nano_gateway_routed_total{strategy,pod}`，计数 = 转发尝试含失败）。LV1-b 34 passed（platform/002）。

## 3. 契约落点（逐条）

| 契约 | 条款 | 本设计落点 |
|---|---|---|
| C2 v1.2 | 端点/字段/错误/指标 schema | mock engine 全量实现；网关透传不改造 |
| C2 H1 | 路由策略可插拔 `route(request, pods) → pod` | §2.1 `Router` Protocol + registry |
| C2 H2 | error code 开放命名空间 | 网关透传；mock engine 的 code 集合即 C2 表 |
| C2 H4 | 引擎请求作用域 | mock engine 无任何跨请求状态（计数器是运维指标，非会话状态） |
| C4 v1.2 | L2 `gateway:t5`（已交付）+ 分期 3 新增 autoscaler 行（占位声明见 §2.3） | `nano-aibrix/Dockerfile` / 分期 3 新 Dockerfile |
| C5 v2.1 | LV1-a 命令形态（R3）/ 机器可读结论（R4）/ 禁止跳级 | §4 验证标准 |
| **C7 v1.0** | §1 mapping 表（设计之纲）/ §1.1 通道矩阵 / §2.2 状态源红线 / §2.3 进程+镜像拓扑 / §4 通道与拓扑验收 | 全文——本版即 C7 首次全量应用的设计文档 |

## 4. 验证标准

**V1–V6（分期 1，LV1-a，已判绿）**——保留 v1 断言不变：

| # | 断言 |
|---|---|
| V1 | registry 纪律：未知名 `build_strategy` → KeyError；重名注册 → ValueError |
| V2 | `round_robin` 对 3 pod 均匀覆盖（12 请求各 4 次）；`least_queue` 永选 `nano_queue_depth` 最小者，并列时取 addr 字典序 |
| V3 | `session_affinity`（rendezvous）：同一 session key 在 pod 子集变化下命中同一 pod；pod 消失时落到其余 pod 且对同 key 仍确定 |
| V4 | autoscaler：`hpa_replicas` 公式（含 current=0→1）；多信号取 max；clamp；单调性 |
| V5 | mock engine C2 一致性：默认值、`cmpl-` 包络、404/422/503 与 C2 错误表一致、usage 三计数自洽 |
| V6 | metrics 解析：带标签 sample 行解析；`queue_depth_of`；忽略 HELP/TYPE |

**V7–V9（分期 2，LV1-b，已判绿 34 passed，platform/002）**：转发+round_robin spread、failover（503 换 pod/全 503 透传）、网关 metrics 可解析、least_queue 按队列深度、session affinity e2e。

**V10–V13（分期 3，LV2 minikube，本版新增——通道与拓扑保真成为验收项，C7 §3/§4）**：

| # | 断言 |
|---|---|
| V10 | **拓扑**：autoscaler 是独立 Pod（独立镜像 `autoscaler:t5`），非 gateway 侧车、非 gateway 镜像换 command |
| V11 | **通道**：pod 状态经 list-watch 收敛——`kubectl delete pod` 后网关表在 watch 延迟内剔除该 pod（不得以定时全量拉取实现；实现方式过 C7 §3 审查） |
| V12 | **scale**：压流量 → engine Deployment replicas 上升至 clamp 上界；静默 → scale-to-zero；scale-from-zero 路径按 §2.2 未决项② 的分期 3 裁决验收 |
| V13 | **镜像**：`autoscaler:t5` 有 C4 表格行 + R6 自检；`minikube image load` 后 Pod 正常拉起 |

## 5. 明确不做

- **prefix-aware 路由**：需真引擎 prefix/radix cache 内省——T3/T4 就绪后加（接口已预留：策略读 `PodView.metrics` 新键）；其完整形态（网关侧影子索引 + KV 事件推送通道）归 **T5b**，传输选型 T5b DESIGN 定（§1.1 第三行）
- **PD 分离路由**：T5b stretch
- **KPA 双轨**：stretch（§2.3）
- **Grafana 面板/告警规则**：kube-prometheus-stack 只取 autoscaler 需要的 Prometheus server；可视化面不做（observe 闭环归 T6）
- **kvcache-watcher 对标物**：aibrix `cmd/kvcache-watcher` 的 nano 对应不建于 T5——其消费者（KV 事件订阅 → 影子索引）与 T5b 绑定，届时随 T5b 一并设计或显式声明缺省（C7 §4 允许声明式缺省）
