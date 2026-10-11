# issue-1 · 路由健康语义修复（死 pod 不再是最优目标）

> 来源：[issue #1](https://github.com/ccijunk/nano-ai-infra-stack/issues/1)（2026-10-09 全仓 review）。
> 归属 platform 线，修复对象 = `nano-aibrix/internal/{strategy,gateway,pool}`。

## what / why

三个各自成立的实现决定叠加后，死 pod 成为 least_queue 的全池最优目标：

1. **缺指标读 0**（strategy）：`queueDepth` 对缺 key 静默返回 0（Go map 零值）。
   `nano_queue_depth` 是 gauge——空闲引擎也会导出 0，缺 key 只能意味着抓取失败/未首抓。
   "状态未知" 被下游误译为 "全场最健康"。
2. **转发无阶段化预算**（gateway）：只有 30s 整段 `Client.Timeout`。黑洞 IP（SYN 无回音）
   在拨号阶段烧光全部预算才 failover；默认 `ResponseHeaderTimeout=0` 对 "接受连接但永不应答"
   同样无界。
3. **不查 readiness/terminating**（pool informer）：`podAddr` 只判 `Running && IP != ""`。
   B 案直拨 podIP 绕过了 Service endpoints 的 Ready 过滤，必须自建同语义闸门。

叠加效应：缺陷 3 放死 pod 入池 → 缺陷 1 让它恒排第一 → 缺陷 2 决定每次撞它的代价
（RST 型 ~1ms 自愈掩盖 bug；黑洞型每请求 30s，p99 爆炸）。

## 接口签名变化

| 位置 | 变化 |
|---|---|
| `strategy/least_queue.go` `queueDepth` | 缺 key → `math.Inf(1)`（惩罚值，永不最优）；两个被惩罚 pod 并列时仍按 Addr tie-break（确定性保持） |
| `gateway/gateway.go` | 新增 `forwardTransport()`：`Dialer{Timeout: 2s}` + `ResponseHeaderTimeout: 25s`，接入 `http.Client.Transport`；总预算 30s 不变 |
| `pool/informer.go` `podAddr` | 增加 `isPodReady(pod) && pod.DeletionTimestamp == nil` 两道闸；`isPodReady` 本地复刻 k8s podutil（避免依赖 k8s.io/kubernetes internals） |
| Python-parity 契约 | 原注释 "missing metric counts as 0" 被裁决为**契约即 bug**（issue #1），重写为 "missing = unknown → 惩罚"；Static provider 保留可见性行为不变（仍不剔除 pod） |

## 源码映射（upstream aibrix 锚点）

| 本仓 | 上游对标 | 语义 |
|---|---|---|
| `least_queue.go` 缺失惩罚 | `pkg/plugins/gateway/algorithms/router.go:392,573,622` `scored []bool` / `isFiniteScore` | "未评分" 与 "低分" 是两个维度 |
| `podAddr` Ready 闸 | `pkg/utils/pod.go:201-203` `FilterReadyPod`（IP + !Terminating + !Draining + IsPodReady）+ `:89` `IsPodReady`（PodReady condition） | 路由边界统一过滤，策略层只见 readyPodList |
| `DeletionTimestamp` 闸 | `pkg/utils/pod.go:76-79` `IsPodTerminating` | 优雅下缩：SIGTERM → probe 翻转/删除标记 → 出路由表，不等进程退出 |
| `forwardTransport` 拨号预算 | `config/gateway/gateway.yaml:144` `connect_timeout: 6s`（Envoy 默认 5s） | 数据面阶段化超时；nano 手写代理自背 Envoy 行李 |
| （未实现，见偏差） | Envoy outlier detection | 连续失败逐出（"记仇"），nano failover 为 "健忘" 型 |

## 验证标准（C5）

- **LV1-a**（本 topic 交付）：`golang:1.27-bookworm` 容器 + `.cache/go-mod` 单例挂载，
  `--network none`（离线）`go vet ./... && go test ./...` 全绿。
  覆盖：
  - strategy：缺指标 pod 输给已知负载 pod（原测试断言反转）；全缺指标 → Addr 确定性兜底；
  - pool：Running+IP 但无 Ready condition → 排除；Terminating（DeletionTimestamp）→ 排除；
    原有 Running+Ready pod 收编/删除收敛测试回归；
  - gateway/pool/strategy/metrics/autoscaler 全量回归。
- **LV2（声明推迟）**：缺陷为路由决策逻辑，LV1 单测已覆盖三处语义；LV2 复验
  （杀引擎 pod → 观察 least_queue 避开 + failover 计数不增长）依赖集群与 T6 拓扑，
  作为增量 topic 在集群恢复后补（同 T4 推迟先例）。
- 数值锚点（拨号预算 2s 的依据，非本 topic 机器验证项）：Linux 初始 RTO 1s +
  `tcp_syn_retries=6`（`include/net/tcp.h`，RFC 1122 注释 "至少 180s"）；
  Envoy 默认 5s / aibrix 6s；gRPC `MIN_CONNECT_TIMEOUT=20s`。

## as-built 偏差

1. **issue 建议方向 4（static provider 请求路径串行抓取 → 后台刷新）未实现**：
   缺陷 1/2/3 修复后毒性链已断（缺指标不再最优、黑洞不再烧满预算），串行抓取仅是
   时延优化而非正确性问题，且 Static provider 是 LV1/测试接缝。声明为后续增量。
2. **LV2 推迟**：见验证标准。
3. **20 终端 / 沙箱环境限制**：黑洞拨号（SYN drop）无法在单测内可靠伪造
   （httptest 只能造 RST），2s 拨号超时以容器内 vet/test + 上游锚点背书。
