# platform/010 — chunk 2 收官：LV2 minikube 验收 V10–V13 全绿

日期：2026-10-07 ｜ 状态：c2-6 完成 ｜ 前序：009（B 案裁决 + chunk 2 实现）

## 1. 验收结论

`nano-aibrix/manifests/verify_lv2.sh` 第三轮全绿（前两轮为基建/脚本缺陷，见 §3）：

```
VERIFY_JSON={"V10":"pass","V12":"pass","V11":"pass","V12":"pass","V12":"pass","V13":"pass"}
```

- **V10 拓扑**：mock-engine / gateway / autoscaler 三独立 Deployment、三镜像（`nano-stack/{mock-engine,gateway,autoscaler}:t5`）、三进程——C7 §4 无命令行换皮
- **V12 压载上行**：40 并发 curl → Prometheus 抓 queue_depth → autoscaler 逐级写回 → `spec.replicas=10`（clamp 上界），autoscaler 日志含 `scale_up`
- **V11 informer 收敛（B 案核心证据）**：删除一个 engine pod → ReplicaSet 自愈新 pod → gateway informer 自动收编，`nano_gateway_routed_total{pod="10.244.0.67:8001"}` 出现新地址——零重配、无 Service 参与
- **V12 to-zero**：静默后 30s 稳定窗口（platform/008 ①）内 hold，随后写 0
- **V12 from-zero**：零副本请求 → `502 gateway_unreachable`（c2-1 的 no_upstream counter 即 demand 证据）→ demand floor（platform/008 ②）写 1 → pod 起来并服务
- **V13 镜像边界**：R6 双镜像 `-version` 自检 + minikube 内三镜像在位

测试加速（declared，C7 §2 三问过）：`--stabilization-window 30s`（生产 300s=HPA 默认）、`--interval 5s`（生产 15s）、Prometheus `scrape_interval 5s`——语义不变，仅时序缩放。

## 2. 结构裁决

**manifests 归属组件**（用户裁决："the yaml belongs to nano aibrix" + "the naming of t5 folder is funny"）：
`deploy/cluster/t5/` → `nano-aibrix/manifests/`。理由：t5 是 harness 侧训练 topic 编号，组件目录不背课程章节号；aibrix 真身自带部署资产，组件自持 deploy 与 build（Dockerfiles 已在组件内）一致。topic 语境只留 harness 层（doc/topics/、impl-record track）。

**Prometheus plain server 复用集群镜像**：docker.io 从集群网络不可达（与 proxy.golang.org 同族问题），改用集群内已有的 `quay.io/prometheus/prometheus:v3.10.0`（kube-prometheus-stack 预装拉取）。集群确有 kube-prometheus-stack（release 前缀 vllm-），但其抓取编排绑定 ServiceMonitor/release 标签语义；nano 保持自建 plain server + annotation SD（§5 declared 降级不变）。

## 3. 实证发现（三轮排障记录）

1. **K8s `args` 替换无 ENTRYPOINT 镜像的 CMD**：mock-engine 镜像只有 `CMD` → manifest 的 `args` 把整条命令替换成 `--port 8001 ...` → 秒崩 CrashLoopBackOff。修复：manifest 显式 `command: [python3, -m, nano_aibrix.mock_engine]`。gateway/autoscaler 用 `ENTRYPOINT` 不受影响（Running 即证）。
2. **bash 调用时求值冻结**：`poll ... test "$(replicas)" = "10"` 的命令替换在传参时求值一次即冻结，循环内永比旧值 → 假超时（FAIL 括号里 replicas=10 的自相矛盾暴露了它）。修复：`poll_replicas` 每 tick 重读。与 root/012（管道退出码遮蔽）同族：**求值时序**类 shell 陷阱。
3. **spec.replicas=0 ≠ pod 消失**：Terminating pod 持续服务、informer 在 delete 事件前仍持其路由表项 → 零副本探针得到 200。修复：V12c 先等 pod 实体清空 + 5s informer 传播，再发 502 探针。语义收获：K8s 缩容的「优雅排水」窗口是真实转发语义，不是验证噪音。
4. **minikube image ls 名称前缀**：docker driver 下镜像名带 `docker.io/` 前缀，`grep '^nano-stack/'` 落空 → 去锚点。
5. RBAC 命名空间边界：gateway 不传 `--namespace` 时 informer list 全命名空间 pods → 403；manifest 传 `--namespace default` 对齐 Role 最小权限。

## 4. 变更面

- 新增 `nano-aibrix/manifests/`（01-rbac / 02-mock-engine / 03-prometheus / 04-gateway / 05-autoscaler / verify_lv2.sh）
- c2-6 无组件代码改动；c2-1~c2-5 已随 009 提交（85b58e2）

## 5. 遗留

- KPA 双轨（stable+panic）仍为 stretch（§2.3）
- T6 真引擎接线：带 `model.aibrix.ai/name` 标签 + 说 C2 即被 informer 收编——V11 已用 mock pod 实证该机制
