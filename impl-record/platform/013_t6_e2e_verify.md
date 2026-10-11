# platform/013 — T6 端到端验证收官：E1–E6 全绿 + 编译风暴根因

日期：2026-10-07 ｜ 状态：T6 VERIFY 完成 ｜ 前序：012（T5c + C6）
> 编号注：原 012_t6（与 011_kpa 提交序冲突，012 已被 t5c 占用——renumber 013，见 014 记录 §前置）

## 1. 验收结论

`deploy/t6/verify_t6.sh` run14 全绿（run1–run13 为排障链，见 §2）：

```
VERIFY_JSON={"E1":"pass","E2":"pass","E3":"pass","E4":"pass","E5":"pass","E6":"pass"}
```

- **E1 demand-wake**：零副本期 502 → `nano_gateway_no_upstream_total` 递增 → autoscaler demand floor 写 1 → GPU pod 冷启动 → 200（autoscaler min=0 终态语义下，E1 只能以需求先行形态验证）
- **E2 路由闭环**：gateway informer 直拨 podIP:8000 → 真引擎 200（B 案拓扑，platform/009）
- **E3 负载**：loadgen 300/300 ok、0 重试、12.3 rps、p50 0.64s / p95 0.72s（引擎全程在线）
- **E4 伸缩上行**：autoscaler `scale_up` 事件 ×3（256-token 请求提供持续队列压力）
- **E5 归零→唤醒**：静默 30s 稳定窗 → 0 → 502 → demand floor → 冷启动在预算内（as-built 420s，DESIGN v1.1）
- **E6 观测闭环**：`nano_queue_depth` 序列在 Prometheus（labels: engine/model + instance/job/pod）+ autoscaler 决策日志
- 编译风暴确认已除：E3 期间无 recompile（idle worker 池 + host load 1.06，对比 run11 的 load 308）

## 2. 排障链（run8 → run14）

1. **词表 OOV（run8）**：char-level 词表 65 itos 仅含数字 `'3'`、无 OOV fallback，引擎 400 拒收越表字符（`"Prompt 41: bravo"`）；共享前缀 1840 字符超 1024 上下文。修复：loadgen prompt 全部落入词表安全字符，前缀缩至 552 字符（552+10+256 < 1024）。
2. **DNS fake-IP 污染（run8）**：autoscaler 解析 `nano-prometheus.nano-demo.svc.cluster.local` 得 198.18.0.31（宿主 Clash TUN fake-IP 段）——节点 resolv.conf 继承宿主 `search lan`，ndots:5 时 FQDN 先试 search 后缀，`.lan` 查询被 CoreDNS forward 上游劫持。修复：05-autoscaler.yml 加 `dnsConfig ndots:1`（FQDN 绝对名优先）。短名（0 dots）第一跳即真实权威名，loadgen 天然免疫。
3. **需求证人失明（run9）**：gateway pod 无抓取注解 → Prometheus 无 `nano_gateway_no_upstream_total` 序列 → demand probe 恒空 → floor 死 → E1 永远 502。修复：04-gateway.yml 加 `prometheus.io/scrape/port/path` 三注解。
4. **min=0 终态 vs 脚本时序（run10）**：E1/E2 与压测段之间 ~1 分钟无流量间隙，queue=0 + 30s 稳定窗 → 引擎正确归零 → loadgen 300 发瞬时全 502。**系统行为正确，脚本时序错**。修复：loadgen 加重试语义（502/503/504/传输错误可重试，4xx 快速失败；重试流量本身持续产生 demand 信号，引擎压测中段自愈唤醒）。
5. **torch inductor 编译风暴（run11）**：API server TLS 握手超时风暴 + host load 308（14 核）。根因：上游 nano-vllm 四处无条件 `@torch.compile`（RMSNorm×2 / Silu / RoPE），continuous batching 每步 token 维变化 → 每形状重编译 → inductor 20-worker 编译池 × 4 pod。`--enforce-eager` 只门控 CUDA graph（model_runner），够不到装饰器。修复：全部改 `@torch.compile(dynamic=True)`（submodule `4feba6c`，fork 内一次编译、动态形状复用）。
6. **nn import 失踪（run12）**：编辑 activation.py 时误删 `from torch import nn` → 引擎 import 即崩 `NameError: nn` → CrashLoopBackOff → E1/E2 全 502。修复：submodule `818954f`。教训：**改完必须跑镜像内 import 自检（C4 §6）再上节点**——run12 跳过了自检，run13 起恢复。
7. **构建上下文（run12 前夜）**：重建镜像 ID 不变——`nano-vllm/Dockerfile` 的 `COPY nano-vllm/ /opt/nano-vllm/` 要求构建上下文 = **stack 根**，不是组件目录（C4 §4 契约）。
8. **shell 优先级（run13 首射）**：`A && nohup B &` 把整条链后台化，中断连带杀掉未启动的 B。同族陷阱：求值时序（platform/010 §3.2）之后又一例。
9. **E6 断言偏离 DESIGN（run13）**：脚本 grep `"metric_type"`——该 label 不存在于任何代码；DESIGN §4 E6 本义即「序列存在 + 决策日志」。修复：断言回归 DESIGN（grep `nano_queue_depth`）。系统本身自 run14 前 E1–E5 已全绿。
10. **环境事件（宿主休眠重启）**：会话空闲窗口内宿主重启（uptime 断档 5.5h），docker daemon 强杀 minikube 节点容器（Exited 137）→ `minikube start` 恢复控制面；镜像 tag 丢失但内容无损（`<none>:<none>` 58ac2aafd678），节点内 `docker tag` 恢复，免一次 7GB load。另：多次同 tag 重建遗留 dangling 层，`docker image prune` 清理。

## 3. 变更面

- **新增** `deploy/t6/`（01-rbac 复用 + 02-engine + 03-prometheus + 04-gateway + 05-autoscaler + 06-loadgen-job + verify_t6.sh）
- **新增** `demos/loadgen.py`（stdlib-only，shared-prefix 40% + unique 60%，重试语义）+ `demos/Dockerfile`（loadgen:t6）
- **新增** `doc/overview.md`（T6 交付物：数据流图 + 8 层边界 + 契约冻边 + as-built 偏差表）
- **修改** `doc/topics/t6_e2e_demo.md`（DESIGN v1 → v1.1：E1 demand-wake 形态、E5 预算 420s）
- **新增** `doc/topics/t4_mini_sglang.md`（T4a DESIGN：fork-and-modify 裁决、S1–S4 绿、工具链五件套锁 13.0.48-1；T4 实现推迟）
- **submodule** nano-vllm → `818954f`（`4feba6c` dynamic-shape torch.compile + `818954f` nn import 修复）
- mini-sglang 弃用的 Dockerfile diff（上游基座 + uv，违反 C4 基座单例）已回滚，工作树干净

## 4. as-built 偏差（declared）

- 单引擎接线（nano-vllm）；mini-sglang 引擎接入推迟到 T4 后补，wire-in 方式 = 带 model 标签的 pod 上线即被 informer 收编（platform/009 §5 声明）
- 验证脚本化（verify_t6.sh）替代手工验收；E6 断言以 DESIGN 为准修正
- 负载形态：300 请求 × 8 并发、256-token 输出（C2 上限内），p95 0.72s 为 char-level nano 模型量级，非生产基准

## 5. 遗留

- 宿主 Clash 建议 fake-ip-filter 加 `*.cluster.local`（环境级，不入仓）
- 幽灵 `minikube` profile 宿主重启后已消（Exited 137），如再启需清理
- T4（mini-sglang 引擎）推迟后补为增量 topic；甘特图回写（PLAN = root 写域）
- loadgen 重试语义依赖重试流量自举 demand——极端冷启动超 2m demand 窗时可能饿死，属 min=0 语义已知边界（记录在案，不修）
