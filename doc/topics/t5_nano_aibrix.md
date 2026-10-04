# T5 · nano-aibrix 平台层（gateway / routing / autoscaler / mock engine）设计

状态：DESIGN v1（2026-10-04，platform 线）｜实现：`nano-aibrix/`（folder 自写，src layout：`src/nano_aibrix/`）
契约输入：**C2 v1.2**（server 契约 = 唯一代码间依赖；演进预留 H1 路由可插拔 / H2 error code 开放 / H4 引擎请求作用域）、C4 v1.1（L2 镜像 `gateway:t5` FROM `base:py312-slim`，上下文 = stack 根）、C5 v2.1（LV1-a/LV1-b/LV2 两级验证）
上游消费：T6（deploy/ 编排 + loadgen 压测打本网关）；demos/ 压测（C2 声明其唯一消费者）
上游基座：无 nano 上游（PLAN 决策 8：aibrix 生产级无 nano 化）→ folder 从零写；harness `repos/aibrix` 作只读源码映射

## 0. 本 Topic 范围与分期（mock engine 起步）

PLAN T5 全量 = gateway + engine registry + routing + autoscaler + /metrics + 监控栈。**本 Topic（platform/001）交付分期 1**：

| 分期 | 内容 | 验证级 |
|---|---|---|
| **1（本次）** | 路由决策核 + autoscaler 决策核 + Prometheus 文本解析 + **mock engine（C2 stub，纯 stdlib）**；全部纯 Python 无第三方依赖 | **LV1-a**（`base:torch-cu13-py312`，已存在） |
| 2 | HTTP 编排层（FastAPI 转发 + 重试/failover + 网关自身 /metrics 导出）+ L2 镜像构建 | LV1-b（`gateway:t5`）——**已完成（2026-10-04，platform/002）**：34 passed，容器内 LV1-b 判绿 |
| 3 | minikube 部署（gateway Deployment + mock engine×2 + autoscaler 接 K8s API）+ scale-to-zero 演示 | LV2（`deploy/cluster/gateway/`，platform 线写域） |

**分期 1 的关键设计约束：决策逻辑零依赖**。路由策略、autoscaler 公式、指标解析全部用纯标准库写成独立模块——这正是 C5 LV1-a 的资格条件，同时镜像 aibrix 本身的分层（算法在 `algorithms/*.go` 是纯函数，HTTP/K8s 编排在外层）。fastapi/httpx/prometheus_client 只出现在分期 2 的薄适配层。

## 1. 组件与接口签名

### 1.1 路由（`src/nano_aibrix/router.py`）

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

策略（分期 1 三个，全部实现同一接口 = C2 H1「算法不内联」的落地）：

| 策略 | 语义 | 源码映射 |
|---|---|---|
| `round_robin` | 轮询基线（PLAN T5 验证项「shared-prefix 稳定路由」的反例对照组） | aibrix `algorithms/` 无独立文件——网关默认行为；对照 k8s Service iptables 轮询语义 |
| `least_queue` | 取 `metrics["nano_queue_depth"]` 最小者；并列取 addr 字典序（确定性） | aibrix `algorithms/pd/token_load_tracker.go`（load-aware 思想 nano 化） |
| `session_affinity` | Rendezvous hashing（HRW）：`score = fnv1a(session_key ‖ addr)`，取最高者；**网关零状态**，pod 子集变化时同一 key 仍以压倒概率命中同一存活 pod | [simple_session_affinity.go:106-144](file:///home/laeq/code/harness/training-ai-infra/repos/aibrix/pkg/plugins/gateway/algorithms/simple_session_affinity.go#L106-L144)（fnv1a 双段混淆 + tie-break by addr）；session 头名对齐 [constants/gateway.go:21,25](file:///home/laeq/code/harness/training-ai-infra/repos/aibrix/pkg/constants/gateway.go#L21-L25)（`x-session-id` / `x-aibrix-session-key`） |

fnv1a 用 aibrix 同款常数（offset 14695981039346656037 / prime 1099511628211，Go uint64 溢出语义 → Python 掩码 `& 0xFFFFFFFFFFFFFFFF`）。

### 1.2 autoscaler 决策核（`src/nano_aibrix/autoscaler.py`）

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

设计取舍：**HPA 式反应式公式**（`desired = ceil(current × metric/target)`，多信号取 max），不做 aibrix KPA 的 proactively-predictive 分量——KPA（`pkg/controller/podautoscaler/`）依赖 Knative 风格的窗口 panic/stable 双轨，nano 级先落 reactive 主干，KPA 双轨列为 stretch。指标源分期 1 = 测试注入快照；分期 3 = Prometheus 查询。

源码映射：[workload_scale.go:212](file:///home/laeq/code/harness/training-ai-infra/repos/aibrix/pkg/controller/podautoscaler/workload_scale.go#L212) `SetDesiredReplicas`（决策→写回的边界；nano 分期 3 用 K8s API 对接同一边界）、[target_value.go](file:///home/laeq/code/harness/training-ai-infra/repos/aibrix/pkg/utils/pametrics/target_value.go)（target 语义）。

### 1.3 指标解析（`src/nano_aibrix/metrics.py`）

```python
def parse_prometheus_text(text: str) -> dict[str, dict[str, float]]:
    """{metric_name: {label_key=val,...: value}}；只取无 HELP/TYPE 的 sample 行。"""
def queue_depth_of(snapshot, engine_label: str) -> float   # 便捷取值
```

解析对象 = 引擎 `/metrics` 的 Prometheus text format 0.0.4（C2 §metrics 表 7 项 `nano_*`）。分期 2 网关自身导出用 prometheus_client（薄层）。

### 1.4 mock engine（`src/nano_aibrix/mock_engine.py`，纯 stdlib）

C2 v1.2 全兼容 stub：`http.server.ThreadingHTTPServer` 实现 `POST /v1/completions`（字段校验/默认值/`cmpl-` 包络/usage）、`GET /v1/models`、`GET /health`、`GET /metrics`（7 项 `nano_*` 真实计数：请求计数、token 计数随请求累加；`nano_queue_depth` = 在飞请求数；`nano_kv_cache_utilization` 按 `len(prompt)/(ctx×并发槽)` 合成）+ C2 错误表三条路径（404 `model_not_found` / 422 `context_length_exceeded` / 503 `engine_overloaded`，503 由 `--fail-rate`/`--overload` 开关驱动，供网关 failover 测试）。

```python
class MockEngine:            # 可编程核心（测试直接实例化，不起端口）
    def handle_completions(self, req: dict) -> tuple[int, dict]
def serve(port: int, *, model: str = "nano-model", ...) -> None   # CLI 入口 -m nano_aibrix.mock_engine
```

纯 stdlib 动机：mock engine 是 T5 全程的测试替身——LV1-a 可测（无需 fastapi）、LV2 免建独立镜像（复用 `gateway:t5` 镜像换 command 跑 `python3 -m nano_aibrix.mock_engine`，C4 镜像清单不增行）。

### 1.5 HTTP 编排层（分期 2，本设计只定签名占位）

`src/nano_aibrix/gateway.py`：FastAPI app——`/v1/completions` 收请求 → `build_strategy(cfg).route()` 选 pod → `httpx` 转发 → 透传响应与错误（C2 H2：error code 开放命名空间，网关不重写错误体）→ 连接失败换下一 pod 重试一次（failover）→ 网关自身 `/metrics`（`nano_gateway_routed_total{strategy,pod}` counter）。

## 2. 契约落点（逐条）

| 契约 | 条款 | 本设计落点 |
|---|---|---|
| C2 v1.2 | 端点/字段/错误/指标 schema | mock engine 全量实现；网关透传不改造 |
| C2 H1 | 路由策略可插拔 `route(request, pods) → pod` | §1.1 `Router` Protocol + registry——契约钩子的首次兑现 |
| C2 H2 | error code 开放命名空间 | 网关透传；mock engine 的 code 集合即 C2 表 |
| C2 H4 | 引擎请求作用域 | mock engine 无任何跨请求状态（计数器是运维指标，非会话状态） |
| C4 | L2 `gateway:t5`：`base:py312-slim` + fastapi/uvicorn/httpx/prometheus_client，上下文 = stack 根 | `nano-aibrix/Dockerfile`（分期 2 构建；阻塞依赖 root 落盘 slim base） |
| C5 | LV1-a 命令形态（R3）/ 机器可读结论（R4）/ 禁止跳级 | §3 验证标准；pytest `-q` 一行判绿 |

## 3. 验证标准（V1–V6，全部 LV1-a 机器可断言）

镜像：`nano-stack/base:torch-cu13-py312`（已存在；pytest 内置，C5 裁决③）。命令（C5 R3 形态，挂载树压过一切）：

```bash
docker run --rm --network none \
  -v "$PWD":/w -w /w -e PYTHONPATH=/w/nano-aibrix/src \
  nano-stack/base:torch-cu13-py312 \
  python3 -m pytest nano-aibrix/tests -q
```

| # | 断言 |
|---|---|
| V1 | registry 纪律：未知名 `build_strategy` → KeyError；重名注册 → ValueError |
| V2 | `round_robin` 对 3 pod 均匀覆盖（12 请求各 4 次）；`least_queue` 永选 `nano_queue_depth` 最小者，并列时取 addr 字典序 |
| V3 | `session_affinity`（rendezvous）：同一 session key 在「pod 列表含该 pod 的任意子集变化」下命中同一 pod（含 5 pod → 3 pod 抽查）；pod 消失时落到其余 pod 且结果对同 key 仍确定 |
| V4 | autoscaler：`hpa_replicas` 公式（含 current=0→1 特例）；多信号取 max；clamp min/max；单调性（metric↑ → desired 不减） |
| V5 | mock engine C2 一致性（进程内 `MockEngine.handle_completions`）：默认值（max_tokens=16、temperature=1.0）、`cmpl-` 包络字段齐、404/422/503 三错误码与 C2 错误表一致、usage 三计数自洽（total=prompt+completion） |
| V6 | metrics 解析：带标签 sample 行 → `{name: {labels: value}}`；`queue_depth_of` 按 engine 标签取值；忽略 HELP/TYPE 行 |

LV1-b（分期 2，`gateway:t5`）：端到端——起两个 mock engine 线程 + gateway test client，断言转发成功、503 触发 failover、`nano_gateway_routed_total` 计数。
LV2（分期 3，minikube）：gateway Deployment + mock engine×2；判据 = 路由命中覆盖两 pod + 网关指标上报 + 压流量驱动 autoscaler 调 desired replicas（先 dry-run 打印，真 scale 接 K8s API）。

## 4. 明确不做（本 Topic）

- 真 K8s informer/list-watch autoscaler controller（分期 3；PLAN T5 既有要求）
- prefix-aware 路由（需真引擎 prefix/radix cache 内省——T3/T4 就绪后加，接口已预留：策略只需读 `PodView.metrics` 约定新键）
- Prometheus server / Grafana（分期 3，kube-prometheus-stack）
- PD 分离路由（T5b stretch，不在 T5 主线）

## 5. production mapping（C7，platform/003 回溯补节）

按 C7 §2 模板对齐生产形态（锚点均 file:line，2026-10-05 逐行核验）；降级声明 = C7 三问（砍了什么 / 为什么 nano 可砍 / 何时失效）。

| nano 组件 | 生产对标（file:line） | 宿主进程 | 生产语言 | nano 语言 | 降级声明 |
|---|---|---|---|---|---|
| gateway HTTP 编排（`gateway.py`） | aibrix `pkg/plugins/gateway/`（Envoy ext_proc 扩展：[gateway_rsp_headers.go:23-25](file:///home/laeq/code/harness/training-ai-infra/repos/aibrix/pkg/plugins/gateway/gateway_rsp_headers.go#L23-L25) ext_proc imports） | 独立 ext_proc gRPC 服务进程，挂在 Envoy 数据面之后 | Go | Python（FastAPI） | **砍**：Envoy 数据面、ext_proc 流式协议、goroutine-per-request。**可砍**：nano 流量个位数并发，同步单循环转发足够。**失效边界**：高并发长连接扇入——ext_proc 双向流 + 轻量协程模型在千级并发下才显出必要性；sync httpx 单循环会放大尾延迟 |
| 路由策略（`router.py` 三策略） | [simple_session_affinity.go:106-144](file:///home/laeq/code/harness/training-ai-infra/repos/aibrix/pkg/plugins/gateway/algorithms/simple_session_affinity.go#L106-L144)（fnv1a + HRW）、`algorithms/pd/token_load_tracker.go`（load-aware 思想） | 同 gateway 进程（aibrix 算法是 `algorithms/*.go` 纯函数，无独立进程） | Go | Python | 纯函数核语言无关（fnv1a 常数对齐 Go uint64 溢出语义 → Python 掩码）；砍的是 aibrix 的策略热更新/配置面。失效边界：策略数量大增时 registry 无灰度切换能力 |
| pod 状态源（`gateway.py` EnginePool，分期 2） | [pkg/cache/informers.go:69-93](file:///home/laeq/code/harness/training-ai-infra/repos/aibrix/pkg/cache/informers.go#L69-L93)（SharedInformerFactory → Pods().Informer() + WaitForCacheSync） | gateway 进程内 client-go informer 缓存 | Go | Python：分期 2 = 静态 addr 表 + 按需 `/metrics` scrape；分期 3 = informer/list-watch 模式接 K8s API（客户端库未决，DESIGN 定） | **砍**：无 K8s——pod 表是启动参数不是 watch 出来的。**可砍**：分期 2 目标是路由/failover 语义，pod 集静态即可。**失效边界**：pod 动态伸缩——autoscaler 缩容后静态表指向死 pod（failover 会兜住但路由浪费一跳）；分期 3 必须换 list-watch（C7 §3：不得定时全量拉取伪装） |
| autoscaler 决策核（`autoscaler.py`） | [workload_scale.go:212](file:///home/laeq/code/harness/training-ai-infra/repos/aibrix/pkg/controller/podautoscaler/workload_scale.go#L212) `SetDesiredReplicas`（决策→写回边界）；进程形态 = `cmd/controllers/main.go` 单二进制（[Dockerfile:24,28](file:///home/laeq/code/harness/training-ai-infra/repos/aibrix/build/container/Dockerfile#L24-L28) CGO_ENABLED=0 + distroless） | 独立 controller daemon（非 gateway 进程内） | Go | Python：分期 1-2 = 进程内模块；分期 3 = 独立 daemon 进程接 K8s API（C7 §4 拓扑对齐 `controllers`） | **砍**：KPA panic/stable 双轨 → HPA reactive 公式（§1.2 已声明，KPA 列 stretch）。**可砍**：nano 负载无突发模式可预测。**失效边界**：突发流量（panic window 短时多倍扩容）——reactive 公式追不上；scale 写回（改 replica）分期 3 才落地，分期 1-2 只算不写 |
| mock engine（`mock_engine.py`） | 无直接对标（测试替身）；C2 schema 锚 vllm `entrypoints/openai/completion/protocol.py:61,64,281-282` | 生产对应物 = vllm 引擎进程（Python） | Python | Python 纯 stdlib | 测试替身非生产组件；确定性伪文本替代模型前向（无采样）。C4 既批例外：复用 `gateway:t5` 镜像换 command，不再扩大 |
| 网关自身 metrics（`/metrics`） | aibrix gateway 指标经 Envoy/Prometheus 体系暴露 | 同 gateway 进程 | Go | Python（prometheus_client） | scrape 通道类型与生产一致（C7 §3 已达标）；砍的是 Grafana 面板与告警规则（分期 3 kube-prometheus-stack 再补） |

**通道矩阵（C7 §3 现状 vs 分期 3 目标）**：

| 生产通道 | 现状 | 目标 |
|---|---|---|
| HTTP API 调用 | ✅ 分期 2（C2 全透传） | 保持 |
| Prometheus 指标抓取 | ✅ 分期 2（引擎 scrape + 网关自导出） | 分期 3 挂 kube-prometheus-stack |
| 引擎 KV 事件推送（ZMQ，`Dockerfile.gateway` L41/47 CGO_ENABLED=1 -tags=zmq） | ❌ 未建 | 分期 3+ 推送通道（ZMQ 或显式声明的等价物），禁止轮询伪装 |
| K8s 状态感知（informer list-watch） | ❌ 静态表 | 分期 3 informer/list-watch 模式 |
| P↔D KV 共享（C6 存储） | ❌ | T5b（介质 = T5c L2，P/D 无直连） |
