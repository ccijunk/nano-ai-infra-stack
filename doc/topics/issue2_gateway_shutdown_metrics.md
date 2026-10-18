# issue-2 · 网关优雅退出 / per-pod 指标基数上界 / flag 校验时机

> 来源：[issue #2](https://github.com/ccijunk/nano-ai-infra-stack/issues/2)（2026-10-09 全仓 review）。
> 归属 platform 线，修复对象 = `nano-aibrix/cmd/{gateway,autoscaler}`、
> `nano-aibrix/internal/{pool,gateway}`。
> 方案裁决：用户裁决 **B 案（保留 per-pod 维度 + 删除事件驱逐）**；A 案（放弃 `pod`
> label）与 issue 原建议（改用 pod name——RS 重建照样换名，非稳定标识）declared 不采纳。

## what / why

四个各自成立的缺口叠加（issue 四条发现）：

1. **gateway 无优雅退出**：无信号处理、informer context 永不取消、`ReadHeaderTimeout`
   缺省（Go `http.Server` 默认 0 = 无界，slowloris 可无限占连接）。SIGTERM 即刻硬杀
   → in-flight 请求被重置、informer watch 泄漏到进程死亡为止。
2. **per-pod 序列无界**：routed/failover 以 pod IP 为 label，client_golang CounterVec
   序列在进程生命周期内只增不减——gateway 是长驻进程（T5 目标形态），IP 空间滚动
   即基数泄漏。
3. **flag 校验晚于阻塞调用**：`--algorithm`/KPA 参数校验在 `NewPodWake`（阻塞于
   informer cache-sync）之后；坏 flag 的进程卡死在 sync 而非立刻 fatal；target 值
   无校验 → 每 tick 报错永不退出。
4. **cmd/ 零测试**：二进制层的可测行为（信号语义、flag 矩阵）全部没有断言。

## 接口签名变化

| 位置 | 变化 |
|---|---|
| `pool/informer.go` | 新增可选接口 `PodDeleteSource { OnPodDelete(fn func(name, addr string)) }`；`Informer` 实现之（mu 保护回调）；static provider 不实现（固定地址集天然有界） |
| `pool/informer.go` `DeleteFunc` | 清 scrape state 外调用回调，携带 pod name + **IP 快照**（`Status.PodIP` + port，绕过 readiness 门——先服务后 unready 再删除的 pod 仍有已建立序列要驱逐）；`DeletedFinalStateUnknown` 解包兜底（沿 `podName()` tombstone 先例） |
| `gateway/gateway.go` `NewWithPool` | type-assert `PodDeleteSource`，命中则注册 `routed/failover.DeleteLabelValues(strategy, addr)`（client_golang 原生 API，Delete 与并发 Inc 文档保证安全）；docstring 补基数声明 |
| `cmd/gateway/main.go` | `signal.NotifyContext(SIGINT, SIGTERM)` → 同一 ctx 贯穿 `pool.NewInformer` 与 `serveUntil`；`net.Listen` 前置 main；`http.Server{ReadHeaderTimeout: 10s}`（值 declared：对引擎 RTT 宽裕、对连接耗尽收紧）；`serveUntil(ctx, srv, ln)`：`srv.Serve(ln)` + ctx.Done → `Shutdown(25s < K8s grace 30s)` → in-flight 排干；干净退出唯一判据 = "graceful shutdown complete" 日志 |
| `cmd/autoscaler/main.go` | `validateScalingFlags` 纯函数（algorithm∈{hpa,kpa}、min≤max、targetQueue>0、targetKV∈(0,1]、stabilization>0、interval>0）+ `NewKPAConfig`（构造即校验）整体前移到 `NewPodWake` 之前 |
| 测试 | cmd/ 首次携带单测：serveUntil 三态（drain / serve-error / clean-exit）、validateSourceFlags 互斥矩阵、validateScalingFlags 10 case、驱逐断言（hookProvider 双实现 + `Gather()` 查 exposition）、IP 快照 / tombstone edge case |

## 源码映射（upstream / 平台锚点）

| 本仓 | 上游对标 | 语义 |
|---|---|---|
| `serveUntil` Shutdown 25s | K8s `terminationGracePeriodSeconds` 默认 30s；aibrix gateway（Envoy）drain 由 mesh 代管 | drain 预算必须 < grace，进程才轮得到干净退出 |
| `signal.NotifyContext` | 本仓 `cmd/autoscaler/main.go` 先例（SIGTERM 已有处理） | 同一 ctx 贯穿 watch 与 HTTP 层，取消语义单源 |
| `DeleteLabelValues` 驱逐 | client_golang `CounterVec.DeleteLabelValues`（并发安全文档保证）；aibrix metrics 无 per-pod 长驻序列先例 | debug-plane 维度保留 + control-plane 上界由删除事件闭合 |
| IP 快照（不走 readiness 门） | client-go `DeletedFinalStateUnknown` tombstone 约定 | 删除路径的记账职责与 issue-1 路由闸门正交 |
| V16 顺序证明法 | —（本仓方法） | 无 kube 凭据环境下，"日志内容 = `--algorithm must be hpa|kpa` 而非 kube config 错误" 本身即校验先于阻塞调用的证明 |

## 验证标准（C5）

- **LV1**：`golang:1.27-bookworm` 容器 + `.cache/` 单例挂载，`go vet ./...` +
  `go test ./...` 7 包全绿（含新增 cmd/ 两包）。
- **镜像**：gateway + autoscaler 重建，rmi→load 后 minikube 节点侧镜像 ID 与本地
  一致（platform/011 同 tag 静默跳过纪律）。
- **LV2**（verify_lv2.sh 增补三阶段，V10–V13 原样）：
  - **V14 优雅退出**：distroless 无 shell/kill，SIGTERM 只能来自 pod 删除——后台
    `kubectl delete --wait=false` + 1s 轮询旧 pod 日志断言 "graceful shutdown
    complete"（对象 Terminating 期间可读）+ deployment 恢复 available。
  - **V15 基数有界**：复用 V11 的单 pod 删除（9 存活，区分于 V12b/c mass
    teardown）→ 轮询断言旧 IP 的 `pod="IP:8001"` 序列从 gateway /metrics 消失。
  - **V16 flag 顺序**：`docker run` autoscaler 镜像 `--algorithm=foo`（无 kube 凭据）
    → 立即退出且日志为 `--algorithm must be hpa|kpa`。
- 实测：LV1 全绿；镜像 ID MATCH（gateway `d422c4ac63b2` / autoscaler
  `5c5b1eb91612`）；LV2 V10–V16 全 pass、`VERIFY_JSON` 干净、exit 0。

## as-built 偏差

1. **`serveUntil` 改收 listener**（计划为 `serveUntil(ctx, srv)` 内部
   `ListenAndServe`）：首版测试自建 listener 却打在无人 accept 的 socket 上死锁
   （10 分钟 panic）——bind 前移到 main 的 `net.Listen`，测试直接喂
   `127.0.0.1:0`；接缝更干净，ListenerError 语义改为 "listener 死亡立即暴露"。
2. **V15 首跑 FAIL**：`poll_replicas` 读 `spec.replicas`（期望值非 ready 数），
   `.items[0]`（名字序）取到刚扩容、PodIP 未分配的 pod → V12 后补
   `kubectl wait --for=condition=ready`。教训：**spec 字段是意图，status 字段才是
   事实**。
3. **V16 两连 FAIL（脚本自身 bug，二进制自始正确）**：`grep '\-\-'` 单引号反斜杠
   字面量 → `grep --`；二进制拒绝退出码 1 + grep 匹配退出 0，`set -o pipefail`
   下管道判假 → `|| true` 捕获输出后再 grep。
4. **机制上界声明**：序列数 ≤ 存活 pod 数 + 瞬态残留——cache-sync 完成与 hook
   注册之间的窗口最多留一条 stale 序列（自愈于 IP 复用或重启），declared 接受；
   IP 空间无界时历史总量仍无界，单集群规模内成立。
