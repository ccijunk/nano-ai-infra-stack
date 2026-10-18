# platform/014 · issue-2 网关优雅退出 + per-pod 指标基数上界 + flag 校验顺序

- 日期：2026-10-18
- Topic：[doc/topics/issue2_gateway_shutdown_metrics.md](../../doc/topics/issue2_gateway_shutdown_metrics.md)
- 来源：[issue #2](https://github.com/ccijunk/nano-ai-infra-stack/issues/2)（分支 `fix/issue-2-gateway-shutdown-metrics`，worktree `.worktree/issue-2/`）
- 方案裁决：用户裁决 **B 案——保留 per-pod 维度 + 删除事件驱逐（序列上界）**；拒绝 A 案
  （放弃 per-pod label）与 issue 原建议（改用 pod name——RS 重建照样换名，非稳定标识，
  declared 不可行）。

## 决策

1. **指标基数（issue 发现 ②）：驱逐而非放弃维度**。
   - 根因：routed/failover 以 pod IP 为 label，client_golang CounterVec 序列在进程
     生命周期内只增不减（gateway 无"重置 registry"语义 → 无界增长）。
   - B 案：`pool.PodDeleteSource` 可选接口（informer `DeleteFunc` 回调）+ gateway 注册
     `OnPodDelete` → `DeleteLabelValues(strategy, addr)`。序列集合 ≈ 存活 pod 数
     （有机制声明的上界，非常数上界）。
   - 保留 per-pod 的理由（用户连环追问后的澄清）：消费者 = 人（failover 归因、分配均匀性
     观察）+ V11/V15 验收证据（`pod="IP:8001"` 序列出现即 informer 收编的证明）；
     control-plane 自动化只消费 `no_upstream_total` 与引擎侧 gauge，但 debug-plane 维度
     是排障刚需——两难通过"驱逐"同时满足。
   - IP 复用正确性：删除事件驱逐旧 IP 序列；若 IP 被 RS 新 pod 复用，计数器从 0 重新
     累积（归属正确）。
2. **deletedPod 用 IP 快照，不走 `podAddr` 的 readiness 门**（pool/informer.go）：先
   服务、后 unready、再删除的 pod 仍有已建立的序列要驱逐；`DeletedFinalStateUnknown`
   解包兜底（informer 重连后的 tombstone）。就绪门本身是 issue-1 的路由正确性闸门，
   与删除路径的记账职责正交。
3. **优雅退出（issue 发现 ①）**：`signal.NotifyContext(SIGINT, SIGTERM)` → 同一 ctx
   贯穿 informer（watch/refreshLoop 随 cancel 干净退出）与 `serveUntil`
   （`Shutdown` 预算 25s < K8s grace 30s）。`net.Listen` 前置于 main——bind 错误在
   任何 goroutine 启动前暴露；`ReadHeaderTimeout=10s`（slowloris 守卫，值 declared：
   对引擎 RTT 宽裕、对连接耗尽收紧）。干净退出唯一判据 = "graceful shutdown complete"
   日志（V14 断言点）。
4. **flag 校验顺序（issue 发现 ③）**：`validateScalingFlags` 纯函数 + KPA 构造整体
   前移到 `NewPodWake`（阻塞的 cache-sync）之前——坏 flag 必须立刻 fatal，而非阻塞
   卡死后再报。V16 用"无 kube 凭据环境 + 日志内容"证明顺序：旧顺序死于 kubeConfig
   错误，新顺序输出 `--algorithm must be hpa|kpa`——日志内容本身即顺序证明。
5. **测试接缝（issue 发现 ④，cmd/ 零测试）**：新增 3 个测试文件——cmd/gateway
   （serveUntil 三态：in-flight drain / serve-error / clean-exit + validateSourceFlags
   互斥矩阵）、cmd/autoscaler（validateScalingFlags 10 case）、internal/gateway
   （hookProvider 双实现驱逐断言）、internal/pool（IP 快照 / DeletedFinalStateUnknown
   / 无 IP pod edge case）。

## 声明（非完成项）

1. **cache-sync ↔ hook 注册窗口**：informer cache-sync 完成与 `OnPodDelete` 注册之间
   发生的删除，最多留一条 stale 序列（自愈于 IP 复用或进程重启）；窗口是 informer
   启动顺序固有的，修复成本不成比例，declared 接受。
2. **上界是机制上界非常数上界**：序列数 ≤ 存活 pod 数 + 瞬态窗口残留；IP 空间无界时
   历史总量仍无界——本裁决接受（LV2 单集群规模内成立）。
3. mock engine（Python）侧不涉及；本记录改动面 = nano-aibrix Go 侧 5 文件 + 4 测试
   + verify_lv2.sh 三阶段增补（V14/V15/V16）。

## 意外与排障

1. **serveUntil 测试死锁（10 分钟 panic）**：首版测试自建 listener 却让 serveUntil 走
   `ListenAndServe`（空 Addr 绑 :80 且成功——容器内 root），客户端打在无人 accept 的
   `ln` 上 → `<-started` 永不触发。修复 = `serveUntil(ctx, srv, ln)` 改收 listener，
   bind 前移到 main 的 `net.Listen`；测试直接喂 `127.0.0.1:0` socket。ListenerError
   用例语义相应改为"listener 死亡立即暴露"。
2. **V15 首跑 FAIL（OLD_IP 为空）**：`poll_replicas` 读的是 `spec.replicas`
   （autoscaler 写入的期望值）而非 ready 数——`.items[0]`（名字序）取到刚扩容创建、
   PodIP 未分配的 pod。修复 = V12 后补 `kubectl wait --for=condition=ready`。教训：
   **spec 字段是意图，status 字段才是事实**。
3. **V16 两连 FAIL（均为验证脚本自身 bug，二进制自始正确——本地直跑两次证实输出）**：
   ① `grep '\-\-algorithm'` 单引号内 `\` 是字面量（stray `\` 警告）→ 改
   `grep -- "-..."`；② 修复 ① 后二进制拒绝退出码 1 + grep 匹配退出 0，
   `set -o pipefail` 下管道取最后非零 = 1 → `if` 判假 → 改为 `|| true` 捕获输出后再
   grep。
4. **minikube Stopped + 旧容器占用旧镜像**：`image rm` conflict（deployment 容器仍引用）
   → 先删工作负载，再 rmi→load→核对节点侧镜像 ID（platform/011 同 tag 静默跳过纪律）。

## 验证结论

- **LV1 容器内全绿**：`golang:1.27-bookworm`，`go test ./...` 7 包 ok
  （cmd/gateway、cmd/autoscaler、internal/{autoscaler,gateway,metrics,pool,strategy}）
  + `go vet ./...` 0 错。
- **镜像重建**：gateway `d422c4ac63b2` / autoscaler `5c5b1eb91612`，minikube rmi→load
  后节点侧 ID 与本地完全一致（IMAGE-ID MATCH）。
- **LV2 全套 V10–V16**（三轮收敛；前两轮 FAIL 均为验证脚本自身 bug，见排障 ②③）：
  全部 pass + VERIFY_JSON + exit 0（第三轮）。V14 = distroless 内 SIGTERM → drain →
  "graceful shutdown complete" 日志断言；V15 = 单 pod 删除（9 存活，区分于 mass
  teardown）后旧 IP 序列从 /metrics 消失；V16 = 无凭据 docker run 的日志内容顺序证明。

## 编号与集成说明

- 本记录编号 = main 上 platform 目录最大编号（013）+ 1 = **014**。
- 冲突声明：OPEN 的 PR #14（`feat/issue-11-t5c-acceptance`）携带
  `014_t5c_acceptance_*`——其 rebase 时需重编号（149da45 先例）。
- PR：`fix/issue-2-gateway-shutdown-metrics` → main，**只挂 Fixes #2**
  （one issue one pr 纪律）。
