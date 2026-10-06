# platform/009 · LV2 拓扑 B 案裁决 + chunk 2 实现（informer provider / 决策核 / client-go / 双镜像）

- 日期：2026-10-06
- 线：platform（nano-aibrix）
- 触发：用户 "i want the aibrix mechanism → analyse it"（发现 chunk-2 原方案 A 与 aibrix 真机制矛盾，AskUserQuestion 裁决 B）→ "skip the lora adapter so far" → "go ahead"（c2-1..c2-4 实现）。
- 归属：t5_nano_aibrix.md §2.2 L103（B 案裁决块）+ L105（写路径更正）+ §5 L203-205（真引擎/多模型/LoRA 三声明）；src/nano_aibrix/mock_engine.py docstring。

## 裁决（B 案，用户批准）

1. **gateway = informer provider 主形态 + 直拨 pod IP:port**——aibrix 真机制全链锚定：路由结果 = pod 地址（[router.go:354-358](/home/laeq/code/harness/training-ai-infra/repos/aibrix/pkg/plugins/gateway/algorithms/router.go) `SetTargetPod` → `TargetAddress()`），ext_proc 写 target-pod header（[gateway_rsp_headers.go:46](/home/laeq/code/harness/training-ai-infra/repos/aibrix/pkg/plugins/gateway/gateway_rsp_headers.go)）——**kube-proxy / Service ClusterIP 不在转发路径**。
2. **per-pod 策略 LV2 全真**：least_queue / session_affinity 从"LV1-only"升级为 LV2 完整实现（旧限制作废）。
3. **per-pod /metrics 刷新归 provider 所有**（对齐 aibrix Store 的 per-pod 指标 + backoff 所有权，cache_metrics_test.go:780-792），填充 `PodView.Metrics`。
4. **Service 降为可选 headless 稳定名**（resources.go:64-101 `ClusterIP: None` 对标），T6 manifest 定去留。
5. **autoscaler 侧不变**：独立 informer + Scale 写回；多 pod 信号聚合 = **max**（per-pod target 语义自洽，avg 掩盖不均衡——declared）。
6. **方案 A 正式废弃**（gateway 拨 Service ClusterIP / 零 K8s 依赖 / k8spool 隔离包）——从未入档，本条即唯一记录。
7. **真引擎接入 = T6**：T5 验收面保持 mock（C2 契约替身）；T6 以 label 抽象接入——带 `model.aibrix.ai/name` 的 pod 进 informer，**零 gateway/autoscaler 代码改动**。
8. **LoRA adapter 推迟**（"skip the lora adapter so far"）：aibrix ModelAdapter CR → reconcile → artifact 装载 → 标签/Service 的整链不在 T5；与多模型声明是正交的两刀。

## 实现（chunk 2：c2-1..c2-4，测试 11+2+9+7 只全绿）

- **c2-1 gateway 需求信号**：`nano_gateway_no_upstream_total` counter（ErrNoReadyPod → 502 路径）+ `NewWithPool` Provider 注入缝（fake 测试态与 informer provider 同缝）。
- **c2-2 决策核**（`internal/autoscaler/reconcile.go`）：`Stabilizer`（下行取窗口内推荐最大、上行即时——platform/008 ①）+ demand floor（②，rec<1→1）+ `DownscaleGuard` 否决槽位（③，queue-only 传 nil）+ `Run` ticker 循环。**实现发现**：scale_up 分支也必须 feed 稳定窗口（K8s HPA 每 tick feed 语义）——否则 t0 的峰值 9 不在窗口，t+10s 直接写穿到 0；窗口测试（hold → 窗口排水后落 max）即为此而设。
- **c2-3 client-go 集成**：
  - gateway：`internal/pool/informer.go`——informer 构造模式锚 [pkg/cache/informers.go:69-95](/home/laeq/code/harness/training-ai-infra/repos/aibrix/pkg/cache/informers.go)（factory → Pods().Informer() → handlers → Start → WaitForCacheSync）；label = `model.aibrix.ai/name`（锚 pkg/constants/model.go:25）；per-pod scrape 带 backoff（failure 翻倍封顶 30s，last good values 保留）；无 IP/非 Running pod 不可拨。C7 §3 红线遵守：pod 状态只来自 watch cache，循环只刷新 metrics。
  - autoscaler：`k8s.go`——`ScaleClient`（Scale 子资源读-改-写，workload_scale.go:212 决策→写回边界）+ `PodWake`（pod informer 事件 → wake 通道；**PLAN L162 list-watch 首次落地**；declared workqueue-lite：单 target 无 dedup 需求，ticker 兜底）；`prometheus.go`——`PromSource` 双向量查询（PromQL `max(...{model="..."})` 聚合，空向量=0 即 to-zero 域）+ `PromDemand`（`sum(increase(nano_gateway_no_upstream_total[2m]))>0`）；`Reconciler.Wake` 字段并入 Run select。
  - cmd：gateway 双模式（`--engines` XOR `--model`，informer 模式拨 podIP:port）；`cmd/autoscaler` daemon（`--target/--model/--prometheus-url/--stabilization-window(默认300s)/--interval(15s)/--min/--max/--target-*` 全套 flags + SIGTERM）。
- **c2-4 镜像**：`Dockerfile.autoscaler` 新建（C4 §3 多阶段 distroless，分层锚 root/024）+ 两个 Go Dockerfile 烘入 `ENV GOPROXY=https://goproxy.cn,direct`（proxy.golang.org 构建网络不可达，C4 v1.5 从"运行时备选"升级为镜像内声明）；`nano-stack/autoscaler:t5` + `nano-stack/gateway:t5`（重建）双镜像 `-version` 自检通过；**govulncheck 全层级零漏洞**（C4 v1.6，client-go 依赖树纳入后复验）。

## 实证发现（新）

1. client_golang v1.24 **plain Counter 注册即在 exposition 恒存**（值 0），CounterVec 子序列才惰性物化——对 demand probe 恰是正确形态：安静 gateway 给出恒零序列而非缺序列，`>0` 查询免 `absent()` 兜底。
2. client_golang v1.24 `api.Query` 走 **POST form**（`query=...&time=...`），非 GET query param——stub 测试须 `r.FormValue` 解析。
3. client-go v0.34 **fake clientset 无 scale 子资源转换**——需 reactor 模拟 deployments/scale 边界（PrependReactor on "get"/"update" + subresource=="scale"）。
4. `DesiredReplicas` 返回 `int`（hpa.go）与接口 `int32` 的边界——reconcile 侧一次 `int32(rec)` 转换收口。

## 边界与不做

- workqueue / KPA 双轨 / activator 排队：不引入或 stretch（均 declared）。
- Guard 槽位 chunk 2 传 nil（queue-only，hit-ratio 门 = T3 后启用，platform/008 ③）。
- LV2 minikube manifests + V10–V13：下一轮（c2-6）。
