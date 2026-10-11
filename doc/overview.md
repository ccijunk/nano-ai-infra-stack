# nano-ai-infra-stack · 端到端总览（T6 as-built）

> PLAN T6 交付物：完整数据流图 + 每层边界说明 + 可复现声明式部署。
> 状态基线：T6（platform/013）；范围声明见 [doc/topics/t6_e2e_demo.md](topics/t6_e2e_demo.md) §2。

## 1. 数据流图

```mermaid
flowchart LR
    TRAIN["nano-deepspeed 训练 Job (T2)<br/>ZeRO 双 pod, GPU"] -->|"C1 导出 safetensors<br/>+ vocab.json + config.json"| PV[("minikube 节点 hostPath<br/>/mnt/nano-stack/train/v9/ckpt")]

    subgraph NS["namespace nano-demo"]
        LG["loadgen Job (demos/)<br/>shared-prefix 压测"] -->|"/v1/completions"| GW
        USER["curl / 用户"] -->|"NodePort 30080<br/>(观测入口,不在转发路径)"| GW

        subgraph GWS["nano-gateway :8000 (nano-aibrix, T5)"]
            INF["client-go informer<br/>list-watch label<br/>model.aibrix.ai/name"] --> R["路由策略<br/>least_queue / session_affinity"]
        end

        subgraph ENGS["nano-vllm-engine (T3, GPU time-slicing)"]
            API["FastAPI /v1/completions<br/>/health /models /metrics<br/>(C2 server)"] --> Q["scheduler<br/>continuous batching"]
            Q --> BM["block manager<br/>prefix cache / 双池"]
            BM --> RUN["model runner<br/>naive attention"]
        end

        PROM["nano-prometheus<br/>注解 SD, scrape 5s"]

        ASC["nano-autoscaler (T5)<br/>KPA reactive trunk"]

        DEP["Deployment<br/>nano-vllm-engine"]
        DEP -->|创建/删除 pod| ENGS
    end

    PV -->|"readOnly hostPath 挂载"| ENGS
    GW -->|"informer 收编后<br/>直拨 podIP:8000<br/>(不经 Service/ClusterIP)"| API
    PROM -->|"scrape engine /metrics"| API
    PROM -->|"scrape gateway /metrics"| GWS
    ASC -->|"query: nano_queue_depth<br/>nano_kv_cache_utilization"| PROM
    ASC -->|"query: rate(nano_gateway_no_upstream_total)<br/>502 = demand witness (008②)"| PROM
    ASC -->|"Scale subresource 写回<br/>(min=0, max=切片数)"| DEP
```

两条闭环：

- **请求面**：loadgen/用户 → gateway →（informer 发现的）engine pod → C2 API → 引擎执行链。
- **控制面**：engine 的 /metrics（queue/kv）+ gateway 的 502 计数（零副本期的唯一需求证人）→ Prometheus → autoscaler 决策 → Scale 写回 → pod 增删 → informer 事件反向刷新 gateway 路由表。

## 2. 每层边界

| 层 | 组件（Topic） | 拥有 | 边界——交出什么 / 不碰什么 |
|---|---|---|---|
| 训练 | nano-deepspeed（T2） | ZeRO 分片训练、resume、TP | 产出 C1 契约工件后**不关心**消费方设备与形态 |
| 权重 | PV / hostPath | `step000020/model/`（C1 safetensors + 侧车） | 只读挂载；不做任何格式转换 |
| 引擎 | nano-vllm（T3） | tokenizer / scheduler / KV 池 / runner | 不感知网络拓扑与平台层；对外仅 C2 端点面 |
| 接入 | nano-aibrix gateway（T5） | pod 发现（informer）、路由、502 需求计数 | **不碰 KV 字节**（影子索引/标记留给 T5b）、不管 pod 生命周期 |
| 伸缩 | nano-aibrix autoscaler（T5） | 指标查询、KPA 公式（稳定窗+速率护栏）、Scale 写回 | 不在请求面上 |
| 观测 | nano-prometheus | 抓取/存储/查询 | 注解 SD 固定 ns，plain server（§3 降级声明） |
| KV 共享 | nano-kvcache（T5c） | C6 磁盘格式的两层缓存（L1 LRU + L2 FS） | 独立库；serving 热路径接线 = T5b（PD sidecar 消费） |
| 编排 | deploy/（T6） | 声明式 manifest 拓扑 | **无 python 胶水**；压测镜像来自 demos/ |

**契约冻住的边**：C1（训练→服务权重格式）、C2（引擎→gateway HTTP/metrics 面）、C3（引擎 KV 组织声明）、C4（各层→镜像）、C5（验证流程）、C6（KV 落盘格式，T5b 消费）。

## 3. 与 PLAN 的 as-built 偏差（均已在 DESIGN 声明）

| PLAN 原文 | as-built | 原因 |
|---|---|---|
| 双引擎（nano-vllm + mini-sglang） | 单引擎；双引擎 = 给 mini-sglang pod 打同一注册标签，gateway/autoscaler **零代码改动** | T4 改造进行中（engine/003 待 RECORD） |
| ServiceMonitor + Grafana | plain Prometheus + 注解 SD | 集群网络限制 + 教学降噪（t6 §2） |
| `kubectl apply -f deploy/`（kustomize 备选） | `deploy/t6/verify_t6.sh` 一键全链 + E1–E6 机器判定 | 可复现 = 脚本化验证，非纯 apply |

## 4. 复现

```bash
# 0) 前置：minikube（profile nano-stack, GPU）+ T2 产物在 hostPath
docker build -f docker/Dockerfile.base -t nano-stack/base:torch-cu13-py312 docker/
# 1) 各组件镜像（C4：每个组件目录自带 Dockerfile）
docker build -t nano-stack/engine:vllm nano-vllm/
docker build -t nano-stack/gateway:t5   nano-aibrix/
docker build -t nano-stack/autoscaler:t5 nano-aibrix/
docker build -f demos/Dockerfile -t nano-stack/loadgen:t6 .
# 2) 载入 + 全链验证（镜像 rm→load→sha 比对、E1–E6 全自动）
minikube -p nano-stack image load <每个镜像>
bash deploy/t6/verify_t6.sh   # VERIFY_JSON 全 pass + exit 0
```

环境注意（platform/013 实证）：宿主代理 TUN 的 fake-IP DNS 会污染 `*.svc.cluster.local` 的
search-path 解析——平台 pod 用 `dnsConfig ndots:1`（autoscaler）或短名（loadgen）规避；
GPU time-slicing 4 切片 = autoscaler `--max=4` 的物理来源。
