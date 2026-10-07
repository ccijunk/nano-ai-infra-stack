# platform/011 — KPA 双轨（chunk 3，stretch 兑现）

日期：2026-10-07 ｜ 状态：chunk 3 完成 ｜ 前序：010（V10–V13 全绿 + manifests 落位）

## 1. 交付面

- `internal/autoscaler/kpa.go`（新建）：`KPAConfig`（校验 + aibrix 默认值）+ `trackRec`（tolerance 带内 hold / 带外 HPA 比式）+ `clampRates`（双向速率护栏）+ `enterPanic`（主导信号比值）
- `internal/autoscaler/reconcile.go`：Reconciler 增 `KPA *KPAConfig` + `panicMode/maxPanicPds` 跨 tick 状态 + `kpaDesired/trackMax/clampPolicy`；`Outcome` 增 `Mode`（"stable"/"panic"，hpa 模式为空）
- `internal/autoscaler/hpa.go`：`MetricsSnapshot` 增稳定轨字段 `QueueDepthStable/KVUtilizationStable`
- `internal/autoscaler/prometheus.go`：`Snapshot` 四查询——instant max ×2（panic 轨）+ `avg_over_time((max(...))[w:])` ×2（稳定轨）；`DefaultStableWindow=180s`（锚 client.go:28）
- `cmd/autoscaler/main.go`：`--algorithm hpa|kpa`（默认 hpa，chunk 2 验收面不动）+ 8 个 KPA flags（threshold/rates/tolerances/stable-window）
- `manifests/05-autoscaler.yml`：args 首位 `--algorithm=kpa`；`manifests/verify_lv2.sh` V12b 预算 300s→420s（§3）
- `prometheus_test.go`：四查询契约更新（chunk 2 双查询断言过时）

## 2. 裁决（三态标注）

1. **declared deviation ①：panic 进入要求 stable>0**。aibrix `stable<=0 → panic`（kpa.go:92）与 panic 禁缩容（kpa.go:177）组合 = 持续零指标下副本钉死在 high-water mark——与 platform/008 ①（V12 to-zero）直接冲突。nano：stable≤0 → 比值 0 → 不进 panic；冷启动由 demand floor（②）+ HPAReplicas(0→1) 覆盖（V12c 实证）。
2. **declared deviation ②：panic 高水位按 episode 生命周期，进出双向复位为当前副本**。aibrix 的 `maxPanicPods` 单调不复位（kpa.go:178-185 全文 + grep `SetMaxPanicPods` 仅 ：181 一处——PA 对象生命周期内只涨不落），跨 episode 携带会让下一 episode 的入口 tick 绕过速率护栏直接写历史峰值——**LV2 实证：第二次突发 1→10 单跳**（上轮 mark=10 存活）。原设计的「退出时复位」不治愈：退出时 cur=10，mark 仍=10。修正为进出双向复位，理由：§2.4 规则 3 的不变量（任意写回 ≤ `max(1, ceil(rate×cur))`）优先于 aibrix 形态保真。回归测试 `TestKPAPanicMarkIsPerEpisode`（episode 2 入口写 2 而非陈旧 mark 4）。
3. **declared deviation ③：panic 轨 = instant 查询（5s scrape 最短可观测窗）**，非 aibrix 的 60s 平均（client.go:29）。形态保真度换灵敏度。§2.4 设计时已声明。
4. **per-pod 指标形态保留**（platform/007 裁决不重开）：trackRec 用 HPA ratio 形 `ceil(cur×value/target)`，不采纳 aibrix 聚合总量一次除法（kpa.go:127）。
5. **panic 高水位 vs demand floor 次序**：floor 在 kpaDesired 之后统一应用——panic mark 可能把 recommend 顶到 ≥1，floor 自然不再触发；floor 只对零指标冷启动负责，语义正交。
6. **无 dspc>dppc 专项测试（结构性被支配，非遗漏）**：panic 期 q>2×qs 才成立，而 trackRec/clampRates 对 value 单调 → dppc = f(q) > f(qs) = dspc 恒成立（qs 带内时 stable=cur，q≥2.2×target 时 panic rec ≥ 2.2×cur 仍支配）。max() 的实测行为由 HighWater（相等分支）+ Entry（panic 更大）覆盖。
7. **V12b 预算 300s→420s（测试预算修订，非语义放宽）**：KPA 的 to-zero 真实路径 = 稳定轨 180s avg 排空 + demand 窗 2m + 30s 稳定窗 + 速率 clamp 逐级——第 B 轮实测 1→0 落在轮询超时同一秒。300s 是给 hpa 单轨定的；断言（replicas 到 0）不变，manifest 生产默认参数（stable-window 180s）不改。

## 3. 验证（四轮 LV2 排障记录）

**LV1（golang:1.27-bookworm 容器 + 模块缓存单例挂载，`go test ./...` 全绿）**：

- kpa_test.go 10 只：IdleNeverPanics（deviation ① 回归 + 下行 clamp 4→2）/ PanicEntryScalesUp / PanicViaKVSignal（主导信号 2.25>2.0）/ PanicHighWaterNoDownscale / PanicExitResetsMarkAndScalesDown / **PanicMarkIsPerEpisode**（deviation ② 回归）/ MaxScaleUpRateClamp（100→2）/ ToleranceBandHold / FromZeroStaysStable / ConfigValidation
- chunk 2 既有全量回归：reconcile 9 只 + prometheus 4 只 + gateway/pool/strategy/metrics 全绿

**LV2 四轮**：

- **A 轮（结果无效，作废）**：「全绿」是假象——新 autoscaler pod CrashLoopBackOff，滚动更新期旧 RS pod（hpa 二进制）持续服务，V10–V13 全被旧算法跑过。崩溃根因 = C 轮同款 image 传播缺陷。
- **教训（K8s/minikube 传播链，两条）**：
  1. **`minikube image load` 同 tag 静默跳过**：节点已有同名 tag 时 load 不替换（exit 0），`imagePullPolicy: IfNotPresent` 再把它盖住。修复流程 = 节点 `docker rmi -f` → load → **核对节点镜像 ID 与本地一致**（本轮 262ef89d8ea4 旧 → 28785be68e91 新）→ `rollout restart`。
  2. **Deployment 可用 ≠ 新版本在服务**：滚动更新期旧 RS pod 满足 readiness，`kubectl wait --for=condition=available` 照样过——与 platform/010 发现 3（Terminating pod 仍服务）同族：**副本级「在服务」判定必须看 pod 代际，不能只看 Deployment/Service 视角**。
- **B 轮**：V12b TIMEOUT by seconds（§2 裁决 7）→ 预算 420s。
- **C 轮**：全绿，但日志暴露 1→10 陈旧 mark 单跳 → deviation ② 修正 + 回归测试（§2 裁决 2）。
- **D 轮（定稿）**：

```
VERIFY_JSON={"V10":"pass","V12":"pass","V11":"pass","V12":"pass","V12":"pass","V13":"pass"}
```

节点镜像 ID 核对（28785be68e91）+ rollout restart 后跑，autoscaler 日志全链路 KPA 语义：

```
scaled 1 -> 2 -> 4 -> 8 -> 10   (scale_up, MaxScaleUpRate=2 逐 tick)
scaled 10 -> 9 -> 8 -> 6 -> 5 -> 4 -> 3 -> 2 -> 1 -> 0   (scale_down_window, 30s 窗逐级)
scaled 0 -> 1                    (demand floor, V12c)
```

上行逐 tick 与下行窗口逐级是 chunk-2 hpa 单轨（0→10 单跳）不可产出的形态——KPA 双轨在 LV2 的行为学证据。

## 4. 变更面

见 §1；无 gateway 改动（informer provider 与路由面 untouched）。LV1 期测试修复：kpa.go `HPAReplicas` 返回值 int→int32；kpa_test.go `**KPAConfig` 双指针笔误 + IdleNeverPanics 断言方向反了（首 tick 窗口 max 即 2，写入是预期行为）。

## 5. 遗留

- T6 真引擎接线后，KPA 阈值（PanicThreshold/tolerance）在真实 queue_depth 分布下调优——mock 引擎信号平滑，真引擎突发更陡
- 多信号比值一高一低（q 与 kv 一进 panic 一不进）时主导信号规则的边界未专项验收——KV 单独触发已覆盖（PanicViaKVSignal）
- deviation ② 与 aibrix 上游的差异值得回报上游（maxPanicPods 单调携带疑似 oversight）
