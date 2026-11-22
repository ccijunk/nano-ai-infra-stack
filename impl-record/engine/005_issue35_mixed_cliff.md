# engine/005 · issue-35：长短混跑 Prefill HoL 交错调度与 KV 抢占悬崖保护

- **日期**: 2026-11-22
- **线**: engine
- **相关设计**: [doc/topics/issue35_mixed_workload_kv_cliff.md](../../doc/topics/issue35_mixed_workload_kv_cliff.md)、[issue #35](https://github.com/ccijunk/nano-ai-infra-stack/issues/35)

## 交付与决策

1. **Decode-Prefill 交错调度与预算开关（`nano-vllm`）**：
   - [config.py](../../nano-vllm/nanovllm/config.py) 与 [model_runner.py](../../nano-vllm/nanovllm/engine/model_runner.py) 新增 `max_num_kvcache_blocks`（`>0` 时限制全池 KV 块数上限，同时解除 `#10` 多副本单卡显存预算前置）与 `schedule_policy`（`"prefill_first"` | `"interleave"`）。
   - [scheduler.py](../../nano-vllm/nanovllm/engine/scheduler.py) 拆分 `_schedule_prefill` / `_schedule_decode` 并在 `interleave` 模式下于 `waiting` 与 `running` 同时非空时交替推进 decode 步与 chunked prefill 切片；同时修复全 running 序列被抢占进 waiting 时旧代码 `assert scheduled_seqs` 崩溃的边界陷阱。
2. **抢占观测与高水位准入保护（[server.py](../../nano-vllm/nanovllm/server.py)）**：
   - `Scheduler.preempt` 递增 `num_preemptions`，`server.py` 暴露 `nano_preemptions_total` Counter；`EngineService` 新增 `kv_admission_watermark`（`<1.0` 时在 `kv_utilization >= watermark` 拒绝新请求返回 `503 engine_overloaded`，保护在途请求不陷入级联重算）；CLI 暴露 `--max-num-batched-tokens`、`--max-num-kvcache-blocks`、`--schedule-policy`、`--kv-admission-watermark`。

## 验收证据

- **LV1（`nano-stack/engine:vllm` `--gpus all --network none`，`pytest -v -s tests/test_issue35_mixed_cliff.py tests/test_t3c.py`，22/22 passed in 13.80s）**：
  - **HoL 对比（4×900-token 未命中长 Prompt 注入运行中短 decode）**：
    - `prefill_first` (`max_num_batched_tokens=256`)：`max_prefill_streak_during_decode=16`、`max_decode_gap_ms=38.41`
    - `interleave` (`max_num_batched_tokens=128`)：`max_prefill_streak_during_decode=1`、`max_decode_gap_ms=4.28`（-88.9%）
  - **KV 抢占悬崖对比（`max_num_kvcache_blocks=6`，4×550-token 并发无前缀复用）**：
    - `kv_admission_watermark=1.0`：`num_preemptions=1`、`nano_preemptions_total=1.0`
    - `kv_admission_watermark=0.50`：`codes=[200, 200, 503, 503]`、`new_preemptions=0`
- **LV2（`minikube -p nano-stack`，`nano-gateway` → `nano-vllm-engine` SSE 流式实测，3 并发未命中 800-char 长请求背景流 + 8×64-token 短 SSE 流，512 samples）**：
  - `prefill_first` (default `16384`)：`tpot_p50_ms=0.04`、`tpot_p95_ms=0.25`、`tpot_p99_ms=133.16`、`short_e2e_avg_s=0.183`
  - `interleave` + `max_num_batched_tokens=128`：`tpot_p50_ms=0.08`、`tpot_p95_ms=0.27`、`tpot_p99_ms=4.37`（**133.16ms → 4.37ms，-96.7%**）、`short_e2e_avg_s=0.2081`

## 教训

- 首版测试用相同前缀 `"!" * 300` 触发了 `BlockManager` 的全池 prefix cache 共享（4 请求仅占 5 块未触发抢占），改用异首字符消除前缀复用后稳定复现抢占悬崖。
- 压测未命中长请求时，只有首字符变化才能绕过 prefix cache；若用同一长字符串，768/800 tokens 会直接命中缓存，测不出真实 prefill 计算与调度延迟。
