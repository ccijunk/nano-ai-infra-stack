# T3 · nano-vllm 引擎 A（C1 接入 + C2 server + 多池 block manager）设计

状态：IMPLEMENT/VERIFY 完成（2026-10-05，engine/001）｜T3a/T3b/T3c/T3e 全绿（LV1-b 22 passed；LV2 16 passed + 1 skip）｜v1.1 修订：offline KV 层（nano-LMCache 同构）**接口先行、实现延期**——接口定义落 T3b，主线不实现（用户裁决 2026-10-04）｜实现：`nano-vllm/`（fork 内改造）+ `nano-vllm/Dockerfile`（L2）+ `deploy/cluster/engine/`（LV2）
契约输入：C1 v1（权重加载）、C2 v1.2（server/metrics 实现方）、C3（KV 组织声明语义）、C4 v1.1（L2 镜像 / flash-attn wheel / 上下文）、C5 v2.1（LV1-b / LV2 命令形态）
上游基座：GeeeekExplorer/nano-vllm @ `bb823b3`（~1.4k 行，2026-10-04 全量通读，模块表见 §1）
上游消费：T4 跨引擎一致性（需 T3 完成）、T5 gateway/autoscaler（C2 + /metrics 消费者）；不参与训练（C1 随机权重 fixture 验证正确性）

## 1. 基座读懂摘要（「读懂基座是改造前提」的证据）

| 文件 | 行数 | 职责与关键机制 |
|---|---|---|
| `engine/llm_engine.py` | 90 | 编排：tokenizer + scheduler + runner；`generate()` while-step 循环；TP>1 时 spawn 子进程 |
| `engine/scheduler.py` | 92 | prefill 优先调度 + chunked prefill（仅首 seq）+ decode 抢占（内存不足时 pop 尾部 re-prefill）|
| `engine/block_manager.py` | 120 | 分页 block（默认 256 tok）+ ref_count 引用计数 + xxhash 前缀缓存（`hash_to_block_id`，`can_allocate` 命中复用）|
| `engine/model_runner.py` | 257 | TP shm 广播（rank0 写 / worker 读）+ CUDA graph capture/replay（bs 档位 [1,2,4,8,16...]）+ `prepare_prefill/decode`（varlen cu_seqlens / paged slot_mapping）|
| `engine/sequence.py` | 83 | Sequence 状态机（WAITING/RUNNING/FINISHED）+ `__getstate__` 走 shm 传输 |
| `models/qwen3.py` | 216 | 并行层原语拼装；`packed_modules_mapping`（q/k/v→qkv_proj 分片、gate/up→gate_up_proj 分片）|
| `layers/attention.py` | 75 | flash_attn varlen（prefill，前缀缓存时 k/v=全量池+block_table）/ with_kvcache（decode）+ Triton `store_kvcache`；全局 context 单例传参 |
| `layers/linear.py` | 156 | Column/Row/合并分片 Linear，per-param `weight_loader`（TP 切片逻辑在 loader 不在层内）|
| `utils/loader.py` | 28 | safetensors 遍历 + packed mapping + `get_parameter` 未知 key 即抛错（C1「未知 key 报错」天然满足）|
| `utils/context.py` | 27 | 全局 Context dataclass（is_prefill / cu_seqlens / slot_mapping / block_tables）|

数据流：`add_request → scheduler.schedule() → runner.run() → postprocess → finished outputs`。

**关键判断：C1 键名 = HF Qwen3 风格是 T1a 有意设计**（C1 §「基座事实」已预言「T3 适配退化为 config 构造」）——`loader.py` 与 `packed_modules_mapping` 原样可用，模型适配 = 新模型类 + config/tokenizer 侧车化，不动 loader/scheduler/block_manager。

## 2. 契约如何约束本设计（逐条落点）

| 契约 | 约束 | 落点 |
|---|---|---|
| C1 | 键表/侧车 config.json/vocab.json 一致；未知 key 报错；tie 不存 lm_head | T3b 模型类 + 侧车 Config；loader 原样满足 |
| C2 | 端点 4 个、请求/响应包络、错误体、422/503 语义、metrics 7 指标、H1–H4 预留 | T3c `nanovllm/server.py` |
| C3 | KV 组织声明（pools / per_token_bytes / layout）是下游分池依据 | T3b 单池声明（GQA）；T3d pools=2 消费 |
| C4 | L2 `FROM base:torch-cu13-py312`、上下文=stack 根、flash-attn 预编译 wheel（§4.1 **明确不采纳 SDPA 改造**）、自检入口 | T3a Dockerfile |
| C5 | VERIFY 恒以 docker/minikube 开头；LV1-b=engine:vllm 挂载 pytest；LV2=Deployment+C2 断言；机器可读结论 | §4 每片命令 |

## 3. 切片与接口

### T3a · L2 镜像（改造点④，其余切片的 LV1-b 载体）

`nano-vllm/Dockerfile`（构建上下文 = stack 根，C4 R4）：

```dockerfile
FROM nano-stack/base:torch-cu13-py312
ARG PIP_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
ARG ASTRAL_CU130=https://wheels.astral.sh/simple/cu130/
# 通用依赖走 TUNA；flash-attn 按 C4 §4.1 零编译策略（--no-deps 防跨源拉 sdist）
RUN pip install --break-system-packages --index-url ${PIP_INDEX} \
    "transformers>=4.56.0,<=4.57.3" xxhash einops fastapi "uvicorn[standard]" prometheus_client
RUN pip install --break-system-packages --no-deps --index-url ${ASTRAL_CU130} flash-attn==2.8.3.post1
COPY nano-vllm/ /opt/nano-vllm/
RUN pip install --break-system-packages --no-deps /opt/nano-vllm
```

注：fastapi/uvicorn/prometheus_client 为 C2 server 依赖，C4 §3 清单未列——属「各线在自己的 L2 Dockerfile 内加层」权限（C4 R7），RECORD 记一笔。

### T3b · 模型侧适配（改造点①）

| 文件 | 内容 |
|---|---|
| `nanovllm/config.py`（改） | `Config.__post_init__` 读侧车 `config.json`（NanoConfig 字段名）→ 构造 HF 兼容名适配对象（`num_hidden_layers`/`num_attention_heads`/`num_key_value_heads`/`head_dim`/`hidden_act="silu"`/`dtype`→torch.dtype），ModelRunner/qwen3 式模型代码零改动消费；不再 `AutoConfig.from_pretrained` |
| `nanovllm/char_tokenizer.py`（新） | 读侧车 `vocab.json`（`{"itos": [...]}`，nano-model CharTokenizer 同格式）；`encode/decode/eos=None` |
| `nanovllm/models/nano_model.py`（新） | `NanoForCausalLM`：qwen3.py 同构（QKVParallelLinear + gate_up + q/k_norm + get_rope + tie_word_embeddings），~120 行；**qwen3.py 保留不改**（upstream 对照物）|
| `nanovllm/engine/llm_engine.py`（改） | AutoTokenizer → CharTokenizer；`config.eos = -1`（char 模型无 EOS，见 §6）|
| `nanovllm/engine/model_runner.py`（改） | `Qwen3ForCausalLM` → `NanoForCausalLM`（一行）|
| `nanovllm/layers/sampler.py`（改） | temperature=0 → 逐行 argmax 贪心分支（C2「greedy 显式传 0」）；去 `@torch.compile`（nano 尺度无收益，分支在 compile 下有 guard 开销）|
| `nanovllm/kv_offload.py`（新，**仅接口**） | offline KV 层 seam（nano-LMCache 同构，v1.1 用户裁决接口先行）。BlockManager 构造期增 `tier: KVOffloadTier | None = None`（None = 现状零行为变化）：<br>`class KVOffloadTier(Protocol): put(block_hashes, blocks) -> None  # GPU→offline`<br>`get(block_hashes) -> list[Block | None]  # offline→GPU`<br>`capacity_bytes() -> int`<br>接缝语义：preempt 时 tier 存在则 `put`（swap）否则释放（recompute，现状）；重调度时 `get` 命中则恢复、未命中回退 recompute（vLLM v0 swap / LMCache put-get 同构）。T3 主线不传 tier、不写实现——定义 seam 防 T3d 多池改造把块管理写死；实现（抢占 swap / T5b PD KV 传输）= 独立 stretch Topic 待裁决 |
| `tests/`（新，C5 R3） | C1 fixture（随机权重直写 C1 键表 safetensors + 侧车两件，**不依赖 nano-model 包**——契约即接口）+ 全部断言 |

C3 单池声明（GQA）：`NanoForCausalLM.kv_org = (pools=1, per_token_bytes=2*n_kv*head_dim*2, layout="paged_kt_vt")`——跨仓库无包依赖，声明在 engine 侧复制，数值与 C1/C3 一致性由测试锚定（§4 E-B3）。

### T3c · C2 server + /metrics（改造点②③）

`nanovllm/server.py`（新）+ `nanovllm/engine/llm_engine.py` 轻改（暴露调度器状态只读视图）：

```
端点：POST /v1/completions · GET /v1/models · GET /health · GET /metrics
执行模型：FastAPI handler 入队 → 引擎线程 step 循环 → 每请求 Future 回填
  - 引擎核心（scheduler/block_manager/runner）不改；全部包装在 server 层（T5 无状态前提，C2 H4）
错误语义：400 字段校验 / 404 model_not_found / 422 context_length_exceeded / 503 engine_overloaded（排队 > max_waiting_seqs）
metrics：counter/histogram 在 server 包装层记（ttft=首 token 时刻-start、tpot=逐步累计）；
  gauge（queue_depth/running_batch/kv_cache_utilization）= 每次抓取时从 scheduler/block_manager 现读
seed：请求带 seed → 准入时 torch.manual_seed（进程级；并发 seed 语义限制见 §6）
temperature=0 → Sampler 贪心分支（T3b）
finish_reason：max_tokens 用尽 → "length"；无 EOS → "stop" 分支保留不触发（§6）
```

### T3d · SWA 多池 block manager（PLAN 关键点，独立记录 engine/002）

C3 pools=2 消费（swa_csa 变体 serving）：swa 滑窗块可回收（O(W) 有界）+ cmp 压缩池只读共享（对齐 vLLM per-layer-type pool）；block manager 按池分自由链，scheduler 感知窗口驱逐。需 T1c decode 路径在引擎侧 attention 落地（窗口 gather + top-k gather）。**GQA 主线（T3a–c,e）不依赖本片**；本片 DESIGN 在 T3 主线 VERIFY 绿后细化。

### T3e · LV2 部署断言（交付形态）

`deploy/cluster/engine/`（engine 线写域）：Deployment（GPU pod，探针=/health）+ 断言 Job（LV1 同一组 C2 断言打 Service）。镜像 `minikube -p nano-stack image load`（C4 R5）。

## 4. 验证标准（机器可验）与 C5 确切命令

| # | 片 | 断言 |
|---|---|---|
| E-A1 | T3a | `docker run --rm nano-stack/engine:vllm python3 -c "import flash_attn; from nanovllm import LLM"`（C4 §6 自检）退出码 0 |
| E-B1 | T3b | C1 fixture 加载：`load_model` 后模型权重与 fixture 逐键 bitwise 相等（packed 分片还原正确）|
| E-B2 | T3b | **batch greedy decode ≡ 朴素逐 token 参考**（核心，PLAN 验证①）：同 C1 权重，引擎批内 4 seq 生成 vs 测试内 naive GQA 参考（repeat_interleave+手工 softmax，V3 精神防同源循环论证）逐 token id 完全一致；logits allclose atol=1e-2（bf16，V8 先例）|
| E-B3 | T3b | KV 账面：`block_bytes == 2*n_layers*block_size*n_kv*head_dim*itemsize` 且 = kv_org.per_token_bytes × n_layers × block_size（C1/C3 数值锚定，256 B/token/层）|
| E-B4 | T3b | 前缀缓存正确：同前缀两请求共享块（`hash_to_block_id` 命中），输出与非缓存路径一致 |
| E-C1 | T3c | C2 合规矩阵：4 端点 × 正常/异常用例（400/404/422/503 + 错误体三字段 + finish_reason + usage 计数），TestClient 断言 |
| E-C2 | T3c | 同 seed 同输出：单请求 seed=42 两次，token ids bitwise 相等 |
| E-C3 | T3c | /metrics 文本可解析且 7 指标名/类型/标签符合 C2 schema |
| E-D1 | T3c | 并发吞吐 > 串行（PLAN 验证②）：bench 脚本 N 并发 vs 逐个串行 tokens/s 对比 |
| E-E1 | T3e | 集群内 Job 断言 = E-C1 同一组断言打 Service（C5 R5「LV2 复用 LV1 同组断言」）|

命令（C5 R1/R3 形态；LV1-b 挂载 live 代码压过镜像内拷贝）：

```bash
# E-A1 自检
docker run --rm nano-stack/engine:vllm \
  python3 -c "import flash_attn; from nanovllm import LLM"

# T3b/T3c LV1-b（GPU 必要：flash-attn CUDA kernel；断网：fixture 自足）
docker run --rm --gpus all --network none \
  -v "$PWD":/w -w /w/nano-vllm -e PYTHONPATH=/w/nano-vllm \
  -v "$PWD/.cache":/opt/cache -e HF_HOME=/opt/cache/hf \
  nano-stack/engine:vllm python3 -m pytest tests -q

# T3e LV2
docker build -f nano-vllm/Dockerfile -t nano-stack/engine:vllm . \
  && minikube -p nano-stack image load nano-stack/engine:vllm \
  && kubectl -n nano-stack apply -f deploy/cluster/engine/ \
  && kubectl -n nano-stack wait --for=condition=complete job/engine-assert --timeout=300s
```

## 5. 源码映射表

| nano-vllm 机制 | 生产参照（harness `repos/`，只读） | fork 基座锚点 |
|---|---|---|
| continuous batching / 抢占 | `repos/vllm vllm/v1/core/sched/scheduler.py` | `nanovllm/engine/scheduler.py:25-73` |
| paged block manager + 前缀缓存 | `repos/vllm vllm/v1/core/kv_cache_manager.py` + `prefix_caching.py` | `nanovllm/engine/block_manager.py:58-73`（xxhash 命中）|
| varlen/paged attention backend 抽象 | `repos/vllm vllm/v1/attention/backends/flash_attn.py` | `nanovllm/layers/attention.py:59-74` |
| 权重加载 + packed mapping | `repos/vllm vllm/model_loader/weight_utils.py` | `nanovllm/utils/loader.py:12-28` |
| CUDA graph decode | `repos/vllm vllm/v1/worker/gpu_worker.py`（piecewise cudagraph）| `nanovllm/engine/model_runner.py:222-257`（全图 capture）|
| OpenAI server | `repos/vllm vllm/entrypoints/openai/` | T3c 新增（上游无 server，PLAN 差异点②）|
| offline KV 层接口 | vLLM：`repos/vllm vllm/distributed/kv_transfer/kv_connector/v1/base.py`（KVConnectorBase_V1 两侧接口：scheduler 侧 get_num_new_matched_tokens/request_finished/take_events，worker 侧 start_load_kv/save_kv_layer 逐层异步 + handle_preemptions；lmcache/offloading/simple_cpu_offload connector 均为其实现）；SGLang：`repos/sglang python/sglang/srt/mem_cache/`（hiradix_cache.py 驱逐策略 + memory_pool_host.py HostKVCache 页搬运 + hicache_storage.py 存储后端；PoolName 枚举含 SWA/INDEXER 池） | nano `KVOffloadTier` = 三家最小公分母（块粒度同步 put/get + preempt/恢复两时机）；有意丢弃：逐层流式、scheduler/worker 两侧分离、存储后端分层、事件流（v1.1 §6.9）|

## 6. 有意偏差与限制清单（显式声明，非遗漏）

1. **char tokenizer 替代 HF AutoTokenizer**：C1 契约的 tokenizer = vocab.json（itos 列表）；nano char 模型无 BOS/EOS 特殊 token → `config.eos=-1`，finish_reason 仅 "length" 可触发，"stop" 分支保留（C2 枚举兼容）。
2. **Sampler 去 `@torch.compile` + temperature=0 贪心分支**：基座 sampler 除 0 得 NaN（上游从未处理 greedy=0）；nano 尺度 compile 收益小于分支 guard 开销。
3. **seed = 进程级 `torch.manual_seed`**：并发批量下同 seed 请求不保证各自确定性重放（共享 RNG）；C2「同 seed 同输出」的验证与 T4 一致性对照均在单请求形态进行。真 per-request RNG = future work（engine 内每 seq 独立生成器）。
4. **KV 组织声明 engine 侧复制**：nano-vllm 与 nano-model 无包依赖（C4 engine:vllm 不装 nano-model），C3 声明以同构 dataclass 复制，数值一致性由 E-B3 测试锚定；C3 演进时两处同步。
5. **server 依赖进 L2**：fastapi/uvicorn/prometheus_client 为 C4 §3 清单外新增层（R7 各线 L2 加层权限内）。
6. **qwen3.py 保留不改**：upstream 对照物与潜在 HF 路径回退；engine 主路径 = NanoForCausalLM。
7. **随机权重 C1 fixture**：T2 训练权重未交付且非 T3 正确性前提（正确性与权重数值无关）；fixture 由测试直写 C1 键表（契约即接口的实证）。
8. **TP=1 主线**：单卡 4GB；TP 机制（shm/nccl）保留不删，T5 扩容或多卡时再验。
9. **offline KV 层接口先行、实现延期**（v1.1 用户裁决）：`KVOffloadTier` Protocol + BlockManager `tier` 参数位落 T3b，主线恒 None（零行为变化，E-B 断言不受影响）；实现不排期——候选切口①抢占 swap（recompute vs swap 账面对比）、②T5b PD 分离 KV 传输；动机 = 契约先行防 T3d 多池改造锁死块管理语义（与 C2 H1 钩子同一哲学）。

## 7. 记录与提交计划

- engine 线记录：`impl-record/engine/001_t3_nano_vllm.md`（T3a/b/c/e 主线）、`002_t3d_swa_multipool.md`（SWA 多池，若本 Topic 拆分推进）
- fork 侧（ccijunk/nano-vllm）commit 随切片推进；stack 侧 commit 在 RECORD 之后（顺序不可反）
- 完成声明「待回写甘特图」（线 agent 不改 PLAN.md）
