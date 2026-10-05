# platform/007 · T5 分期 3 chunk 2 设计输入——扩缩容指标选型裁决

- 日期：2026-10-05
- 线：platform（nano-aibrix）
- 触发：chunk 1 交付（platform/006）后的指标选型讨论（会话：queue/KV 反弹机制 → utilization 歧义 → 指标全景），用户确认落档（"yes"）。
- 归属：doc/topics/t5_nano_aibrix.md §2.3「指标选型」表 + §2.4 expfmt 行真值对齐。

## 裁决（每条三态标注）

1. **缩容触发只用 `nano_queue_depth`（决策）**；`nano_kv_cache_utilization` 仅作扩容触发之一（双信号 max）+ 缩容护栏（池不满不缩），**不作负载信号**。
   - 依据（推断）：KV utilization = f(负载, 共享结构) 复合量，单独不可逆推请求数——同一读数可对应"少而胖"（无共享）或"多而瘦"（高共享）；scale-up 由 `DesiredReplicas` max 合流兜底盲区，scale-down 无兜底。
   - 生产锚点（锚定）：KV 公式 `1 − free/total`（vllm block_pool.py:869-880 → loggers.py:566-573）；waiting 计数（vllm scheduler.py:2805）。
2. **观测组（TTFT/TPOT/token 计数/running_batch）不驱动扩缩（决策）**——滞后指标只作扩缩效果验收读数；mock 已实现（C2 冻结），autoscaler 不消费。
3. **prefix hit ratio 推迟（决策 = 推迟 + 未决项清单 +1）**：`PrefixCacheStats.queries/hits`（vllm stats.py:115-129，get-and-reset kv_cache_manager.py:238-248）可测共享结构，但 mock 无共享模型——造数即说谎；待 T3 真 engine 到位后由 chunk 2 DESIGN 裁决是否作为缩容共谋证据接入。
4. **CPU/GPU utilization 不实现（决策，依据为推断）**：无 vllm/aibrix 主信号地位；compute-bound prefill 下满载 ≠ 过载，与 LLM 积压不相关。

## 机制要点（进入裁决理由的分析，非独立决策）

- flapping 根因：摘 pod 销毁 prefix cache（物理块不迁移）→ 剩余 pod 对丢失前缀全量重算 → queue（时间侧）与 KV（空间侧，共享丢失 N× 膨胀）双双反弹 → 扩回 → 缓热后再缩 → 循环。指标描述的是"刚被决策摧毁的拓扑"。
- 时机不对称（锚定 K8s HPA 行为 + aibrix drain podset_controller.go:45）：上行即时（误扩 = 花钱），下行需 stabilization window（误缩 = SLO 违约；K8s 默认 300s，通用知识）。**窗口取值 chunk 2 DESIGN 裁决**；KV 驱动缩容要的不是更长窗口而是共谋证据（hit ratio 稳定 + queue 同步低）。

## 文档对齐

- t5 §2.3 尾部新增「指标选型」表（本次裁决的文档落点）。
- t5 §2.4 首行修正：解析器落地为**直接移植 Python 解析器**（platform/006 偏差①），原文残留的 `expfmt.TextParser` 预告失效；`7 项` 修正为 `8 项` `nano_*`（与 mock_engine.py HELP 行实测一致）。

## 明确不做

- 不改 `internal/autoscaler/hpa.go`（ScalingPolicy 双信号结构已与裁决一致，V4 已测）。
- 不在 mock 造 hit ratio / 共享模型（保真缺口声明于 t5 §2.5）。
- stabilization window / drain 不在本记录实现——属 chunk 2 daemon DESIGN + LV2 范围。
