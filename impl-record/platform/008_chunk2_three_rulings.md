# platform/008 · chunk 2 三未决项裁决（stabilization window / scale-from-zero / hit-ratio 门）

- 日期：2026-10-05
- 线：platform（nano-aibrix）
- 触发：用户对 chunk 2 DESIGN 三项推荐逐条裁决（"according to your recommendation"），未决项全部收敛。
- 归属：t5_nano_aibrix.md §2.2（②改写）+ §2.3（新增「分期 3 三项裁决」块）。

## 裁决

1. **stabilization window（原未决项①）**
   - 机制：K8s HPA 形态——下行取窗口内推荐值最大，上行即时（锚 K8s HPA 行为，通用知识）。
   - 落地：autoscaler flag `--stabilization-window`，生产默认 300s（K8s 默认值）；LV2 V12 测试 override 30s（declared 测试加速）。
   - 依据（推断，platform/007 已立）：缩容触发只用 queue_depth，queue 暂态秒级平衡，窗口无须为 KV 缓热撑长。
2. **scale-from-zero 触发源（原未决项②）**
   - 决策：gateway（非零组件）产生信号，autoscaler 经 Prometheus 消费。载体 = 新 counter `nano_gateway_no_upstream_total`（`ErrNoReadyPod` → 502 递增）。
   - 关键事实（锚定 chunk 1 代码）：现有 `routed`/`failover` 计数均不发——`ErrNoReadyPod` 在选 pod 前返回，无转发尝试；复用会污染"转发尝试"语义，故新增独立计数器。
   - autoscaler 规则：`rate(nano_gateway_no_upstream_total) > 0`（短窗）→ desired ≥ 1（压过 engine 指标缺失）；首 pod Ready 后双信号接管。
   - 边界：gateway 保持零 K8s 依赖；请求排队/activator 形态不做（C2 网关只转发，502 即拒绝，declared）。
   - 被否候选及理由：`absent()` 告警做控制面（延迟不可控）；预留 1 pod 底线（与 V12 to-zero 冲突）；gateway 直调 Scale API（把 client-go/RBAC 拖进 gateway，破镜像边界）。
   - 生产对照（锚定）：aibrix KPA 的同题解法 = queue-proxy activator 形态；nano 无该组件，gateway 即信号源。
3. **hit ratio 缩容门（原未决项③）**
   - 决策：接口预留 + 降级运行——chunk 2 缩容 = queue-only + stabilization window（结构盲，declared）；`DesiredReplicas` 缩容路径预留 hit-ratio 输入挂点；T3 真 engine 暴露 `PrefixCacheStats` 兼容指标（vllm stats.py:115-129 锚）后启用，不阻塞平台线于引擎线。

## 附带修正

- 会话中"0 pod 时没有任何引擎在报指标，谁拉起第一个"的表述被用户纠正：gateway 恒在（非零），engine 才为零——触发源问题本质是"非零组件到伸缩机构的通道选择"，非"系统全灭"。文档 §2.2 原候选清单本已含"网关计数反推"，聊天压缩失真，无文档错误。

## 明确不做

- 不在本记录实现代码——三项落地均在 chunk 2 IMPLEMENT（flag、counter、挂点）。
- 不引入 gateway 请求排队（activator 全形态）。
