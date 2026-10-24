# t6_e2e_demo — 声明式编排全链路（DESIGN v1.1）

> v1.1（2026-10-07）：E1 改 demand-wake 形态、E5 预算 420s——autoscaler 修复 DNS 后 min=0 终态语义暴露（见 §4 与 platform/012）。

线：platform ｜ 上游：PLAN §T6、B 案裁决（platform/009）、§5 T6 切换声明、T5c（platform/015）

## 1. What / Why

**What**：`deploy/t6/` 全套 K8s manifests（一键 apply）+ `demos/` 压测镜像 + `doc/overview.md`（数据流图与层边界）。真引擎（nano-vllm GPU pod）替换 mock，完整演示：

```text
loadgen Job → gateway Service(:8000) → informer 选 pod → 直拨 enginePodIP:8000
                     ▲                                              │
                     │ label 收编                     /metrics ← Prometheus SD（注解）
                     │                                              │
              autoscaler ──PromQL max 聚合──决策（window/floor/guard）──Scale 写回
```

**Why**：PLAN 终点交付——train → export → serve → route → observe 全链在 K8s 上声明式复现；B 案机制（label 注册、informer 发现、直拨、Scale 闭环）在真引擎上验收。

## 2. 范围与声明

- **单引擎**（用户裁决：skip T4）：nano-vllm 上场，mini-sglang 后补为增量；多模型路由仍为 §5 stretch
- **KV offload 不入链**：T5c 是库且引擎侧集成属 T3 stretch（未做）——T5c 的 LV2 已单独证明 PVC 机制；T6 不消费 nano-kvcache（无 dead code，root/017 分工）
- **监控降级维持 §5**：plain Prometheus + 注解 SD，无 operator/ServiceMonitor/Grafana
- **命名空间** `nano-demo`（PLAN deploy/ 要求含 namespace）：RBAC Role 全部随 ns 走，与 T5 组件验证的 default ns 隔离
- **加速参数沿用**（declared，platform/008①+010）：stabilization-window 30s、interval 5s、scrape 5s

## 3. 组件接线（关键参数）

| 组件 | 形态 | 关键点 |
|---|---|---|
| engine | `nano-stack/engine:vllm`，`python3 -m nanovllm.server /data/nano-model --port 8000 --enforce-eager` | model 名 = 挂载点 basename（server.py:76）→ 挂在 `/data/nano-model` 得 `nano-model`；`nvidia.com/gpu: 1`（time-slicing）；权重 = hostPath `…/step000020/model`（T2b V9 产物，C1 导出）；label `model.aibrix.ai/name=nano-model`（注册）+ prometheus 注解（抓取）；`--enforce-eager` 避 CUDA graph 冷启动（declared） |
| gateway | `--model nano-model --namespace nano-demo --engine-port 8000 --strategy least_queue` | engine-port 缝已在（cmd/gateway/main.go:34，c2-3 预留）；least_queue 证明 per-pod 指标真流动 |
| autoscaler | `--target=nano-vllm-engine --namespace=nano-demo --min=0 --max=4` | **max=4 = GPU time-slicing 切片数**（minikube/AGENTS 事实）；PromQL 源指向 ns 内 Prometheus |
| prometheus | 同 t5 plain server | SD 固定 ns nano-demo |
| loadgen | `nano-stack/loadgen:t6`，stdlib-only（urllib+threading，零三方依赖） | Job 形态打 `http://nano-gateway:8000`；**shared-prefix workload**（PLAN：前缀缓存语义的前置燃料）：`--prefix-ratio` 比例请求共享长前缀 |
| mock | 不部署 | mock 留在 nano-aibrix/manifests（组件级 LV2 用）；真引擎上场即 §5 切换声明兑现 |

## 4. 验证标准（C5 LV2，全机器可判定）

- **E1 引擎就绪**（v1.1 修订：autoscaler min=0 是终态语义，全链 apply 后引擎即归零，改为需求先行）：wake 循环 POST completions → 502 期计入 `nano_gateway_no_upstream_total` → demand floor（platform/008②）抬 1 → GPU 冷启动 → informer 收编 → 200；断言 = 200 + `object=text_completion` + deployment `nvidia.com/gpu` 请求为 1（completions 200 强于 /health 探测，exec 检查省略）
- **E2 路由打通**：经 gateway NodePort POST completions → 200 + `object=text_completion`（informer 收编真 GPU pod 的直接证据）
- **E3 压测达标**：loadgen Job Completed；ok 率 = 100%；输出 JSON（throughput/p50/p95）落日志
- **E4 弹性上行**：压测期间 replicas > 1（autoscaler 写回，日志含 scale_up）
- **E5 弹性归零**：静默 → replicas=0；零副本请求 → 502 gateway_unreachable → demand floor → pod Ready 并服务（GPU 冷启动计入超时预算；as-built 420s——demand 窗口 2m 内 floor 会压住归零，预算需覆盖它 + 30s 稳定窗 + 多副本速率递减 + 冷启动）
- **E6 观测闭环**：Prometheus 内存在 `nano_queue_depth`（engine pod 序列）+ autoscaler 日志有决策行

完成判据：E1–E6 全过 + overview.md 落盘。**LV1 无独立段**（gateway/autoscaler 单测已在 T5 全绿，engine 单测在 T3；本 Topic 全部验证语义是"集成"，LV2 即主战场）。

## 5. Production mapping（C7 §2）

| nano 机制 | 生产对标 | 降级声明 |
|---|---|---|
| 声明式 manifests 全链 | aibrix `config/` + helm chart（deploy YAML 无 python 胶水） | 零降级（同形态） |
| loadgen Job | aibrix `benchmarks/`（locust 容器化压测） | stdlib vs locust 框架（单文件 vs 框架，declared） |
| GPU time-slicing | 生产 MIG/vGPU 或独占 | minikube 教学形态（T0b 既有裁决） |
| hostPath 权重 | 生产 PVC/对象存储 | T0b/hostPath 既有裁决（与 train-job 同源，非新增降级） |
