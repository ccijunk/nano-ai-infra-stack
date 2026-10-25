# Issue #29 — DeepSeek-V4.1-Flash 三引擎实现对比与可视化

> Topic：doc/topics/issue29_v41_flash_arch.md
> 对应 issue：https://github.com/ccijunk/nano-ai-infra-stack/issues/29
> 参照仓 pin：vLLM `64856080b0`（2026-09-15）、SGLang `a25f213b`（2026-09-15）、DeepInfer `774ce24`（2026-10-20）
> 官方工件：`deepseek-ai/DeepSeek-V4.1-Flash-1017`（HF，2026-10-17）

## 1. What / Why

「DeepSeek-V4.1-Flash 的网络长什么样」有三个答案来源：

- **官方工件**给出模型的定义（config 超参 + 48 分片 tensor 清单 + `inference/model.py` 参考实现）；
- **三个生产引擎**给出各自的实现选择（同一个 `compress_ratios`、同一个 384 专家 MoE，落到代码里的结构并不相同）；
- 差异本身是证据：哪些是模型要求、哪些是引擎取舍。

本 Topic 的产出是**可复查的图与表**，不是文字描述。所有权重都不下载。

## 2. 官方事实基线（已核实）

`config.json` 的 `text_config`：

| 项 | 值 | 项 | 值 |
|---|---|---|---|
| `num_hidden_layers` | 40（+ `num_nextn_predict_layers=3`） | `n_routed_experts` / `n_shared_experts` | 384 / 1 |
| `hidden_size` | 5120 | `num_experts_per_tok` | 6 |
| `num_attention_heads` | 64 | `moe_intermediate_size` | 2304 |
| `num_key_value_heads` | 1 | `scoring_func` / `topk_method` | `sqrtsoftplus` / `noaux_tc` |
| `head_dim` / `qk_rope_head_dim` | 512 / 64（MLA） | `sliding_window` | 128 |
| `q_lora_rank` / `o_lora_rank` / `o_groups` | 1280 / 1024 / 8 | `hc_mult` / `hc_sinkhorn_iters` | 4 / 20 |
| `compress_ratios` | 43 项 {0:5, 1:20, 2:18} | `engram_layer_ids` | [1, 14] |
| `max_position_embeddings` | 1048576（YaRN ×16） | `vision_config.num_hidden_layers` | 32 |

**43 = 40 主干 + 3 MTP 层**：DeepInfer 在加载期直接断言该恒等式（`DeepInfer/deepinfer/hugging_face/config.py:151`），可作为 E1 的机器证据。

分片索引实测：96,085 个 tensor；前缀 `layers.`(40) / `mtp.`(3) / `vision.blocks.`(32) / `embed` / `head` / `norm` / `aligner` / `image_start|newline|end`。

量化：`fp8` block 32×32 + `ue8m0` scale，专家权重 `fp4`（`config.json:quantization_config`）。

## 3. 三引擎入口（已核实）

| 引擎 | 入口 | 顶层模型 | 单层 |
|---|---|---|---|
| vLLM | `vllm/models/deepseek_v41/nvidia/vl_model.py:118` `DeepseekV41ForCausalLM` | `nvidia/model.py:1063` `DeepseekV41LLMForCausalLM` → `:455` `DeepseekV4Model` | `nvidia/model.py:166` `DeepseekV4DecoderLayer` |
| SGLang | `python/sglang/srt/models/deepseek_v4.py:3339` `DeepseekV4ForCausalLM` | `:2976` `DeepseekV4Model` | `:2058` `DeepseekV4DecoderLayer` |
| DeepInfer | `deepinfer/model_executor/models/deepseek.py:251` `DeepseekForCausalLM` | `:59` `DeepseekModel` | `models/decoder_layer.py` `DeepseekDecoderLayer` |

## 4. 结构图（mermaid）

### 4.1 vLLM

```mermaid
graph TD
  A["DeepseekV41ForCausalLM<br/>nvidia/vl_model.py:118"] --> B["vision: DeepseekV4ViT"]
  A --> C["aligner: DeepseekV4Aligner"]
  A --> D["language_model: DeepseekV41LLMForCausalLM<br/>nvidia/model.py:1063"]
  D --> E["DeepseekV4Model<br/>nvidia/model.py:455"]
  E --> F["embed_tokens: VocabParallelEmbedding"]
  E --> G["layers: DeepseekV4DecoderLayer ×40"]
  E --> H["engram_layout / engram_hash: NgramHashState"]
  E --> I["norm → lm_head"]
  G --> J["engram（仅 layer 1/14）"]
  G --> K["attn = _select_dsv4_attn_cls() → DeepseekV4Attention"]
  G --> L["ffn: DeepseekV4MoE"]
  G --> M["attn_norm / ffn_norm: RMSNorm"]
  G --> N["hc_mult=4 流 + MHC TileLang kernel"]
  K --> O["compressor: DeepseekCompressor"]
  K --> P["indexer: DeepseekV4Indexer"]
  K --> Q["swa_cache_layer: DeepseekV4SWACache"]
```

### 4.2 SGLang

```mermaid
graph TD
  A["DeepseekV4ForCausalLM<br/>deepseek_v4.py:3339"] --> B["DeepseekV4Model<br/>:2976"]
  B --> C["embed_tokens: VocabParallelEmbedding"]
  B --> D["layers: DeepseekV4DecoderLayer ×40<br/>:2058"]
  B --> E["norm → lm_head"]
  B --> F["alt_streams ×5（CUDA/NPU）"]
  B --> G["hc_head_fn / hc_head_base"]
  D --> H["self_attn: _build_self_attn → MQALayer<br/>:904"]
  D --> I["mlp: DeepseekV2MoE(is_deepseek_v4=True)<br/>:2094"]
  D --> J["input / post_attention layernorm"]
  D --> K["hc 混合参数: make_hc_mixing_params<br/>:2112"]
  D --> L["use_fused_mhc_post_pre"]
  H --> M["MqaAttentionBase<br/>:625"]
```

MTP / 投机：`deepseek_v4_nextn.py`、`deepseek_v4_dspark.py:646` `DeepseekV4ForCausalLMDSpark`。
KV 池：`mem_cache/deepseek_v4_memory_pool.py` `DeepSeekV4TokenToKVPool`。

### 4.3 DeepInfer

```mermaid
graph TD
  A["DeepseekForCausalLM<br/>deepseek.py:251"] --> B["DeepseekModel<br/>:59"]
  B --> C["embed_tokens ← containers.MultimodalEmbedding"]
  B --> D["layers: DeepseekDecoderLayer ×N<br/>（包装 HF source_layers）"]
  B --> E["hc_head: HCHead / GPTHead"]
  B --> F["output_norm"]
  B --> G["engram_runtime: EngramRuntime"]
  B --> H["shared_topology: SharedLayerTopology<br/>cross_layer.py:22"]
  B --> I["yoco prefill/consumer 切分边界"]
  D --> J["V4AttentionBase:65 → V4Attention:228"]
  D --> K["Compressor:56 / KProject:32"]
  D --> L["moe: TopKGate:40 / FusedExperts:70 / ReplicatedSharedExpert:24"]
  D --> M["HC: HCLayerMixin:57"]
  D --> N["index_attn.py / mla_attn.py"]
  D --> O["DFlash（mtp/dflash.py）"]
```

## 5. 对比表（8 维度 × 3 引擎）

| 维度 | vLLM | SGLang | DeepInfer |
|---|---|---|---|
| 建模方式 | 由 HF config 从零构造 `nn.Module` | 同左 | **从 HF checkpoint 的 `source_layers` 逐层包装**（`deepseek.py:92-103`），并接 `shared_topology` 做跨层共享 |
| 层内组成 | engram?(182-193) → attn(196) → MoE ffn(205) → 双 RMSNorm(211-212) → hc(213-255) | self_attn(2074) → `DeepseekV2MoE`(2094) → 双 LayerNorm(2104-2107) → hc(2109-2124) | `DeepseekDecoderLayer` wrapper → V4Attention / Compressor / MoE / HCLayerMixin |
| 注意力分派 | **类级策略**：`_select_dsv4_attn_cls()` 按层选实现类（`model.py:196`） | **单类 + 参数**：`MQALayer` 内按 `compress_ratio_override` 分支（`:2068`） | **组合式**：`V4AttentionBase` 组合 Compressor / CrossLayerRuntime / index_attn |
| 稀疏索引 | `DeepseekV4Indexer` + `DeepseekV4IndexerCache`（`attention.py`） | 同文件内 index 逻辑（`MQALayer`） | `index_attn.py` 独立模块 |
| 跨层共享 | `kv_source_layers` / `index_source_layers` / `candidate_block_buffer`（`model.py:491-504`） | config 侧 `compress_ratios`（`configs/deepseek_v4.py:105`） | `cross_layer.py` `SharedLayerTopology` + `CrossLayerRuntime`（`:277`） |
| MoE | 独立 `DeepseekV4MoE`(`model.py:89`)，MegaMoE 后端**强制 EP**（`:466-471`） | 复用 `DeepseekV2MoE(is_deepseek_v4=True)`（`:2094`） | 拆三段：`TopKGate` / `FusedExperts` / `ReplicatedSharedExpert` |
| hc / engram / 投机 | MHC 走 TileLang kernel（`model.py:217-221`）；engram 按 `engram_layer_ids` 条件构造；DSpark/Eagle3 另设 | `make_hc_mixing_params` 参数化（`:2112`）；nextn/dspark 独立文件 | `HCLayerMixin` + `HCHead`；`EngramRuntime`；`DFlash` |
| kernel 后端 | flashinfer 稀疏 MLA + FlashMLA + TileLang(MHC)（`nvidia/flashinfer_sparse.py`、`flashmla.py`） | Triton / CUDA / NPU 后端（`hardware_backend/npu/attention/ascend_dsv4_backend.py`） | **TileLang**（`layers/tilelang_ops/`） |
| 独有实现 | 多模态外层（ViT+aligner）与 LLM 分层清晰 | 多后端（CUDA/ROCm/NPU/XPU）统一抽象 | **yoco prefill 截断**：按 `n_prefill_layer` 把层切 prefill/consumer（`deepseek.py:118-138`）；KV 格式显式化 `V41_FORMAT=(64,133)`（`cache_common.py:391`） |

## 6. 类图（工具产物）

由 `pyreverse`（pylint 4.1.3，astroid 4.3.4，纯 AST 解析，未执行任何引擎代码）生成：

| 图 | 节点数 | 输入文件 |
|---|---|---|
| `doc/figures/classes_vllm_v41.svg` | 30 | `deepseek_v41/{nvidia/model.py, nvidia/vl_model.py, nvidia/dspark.py, nvidia/engram.py, attention.py, compressor.py, sparse_mla.py, common/engram.py}` |
| `doc/figures/classes_sglang_v4.svg` | 13 | `deepseek_v4.py`, `deepseek_v4_nextn.py`, `deepseek_v4_dspark.py` |
| `doc/figures/classes_deepinfer_v41.svg` | 49 | `models/deepseek.py` + `v4_modules/*.py`（25 模块） |

复现命令（容器内，C5 LV1）：

```bash
docker run --rm -v <repos>:/repos:ro -v /tmp/viz:/out python:3.12-slim bash -c \
  'apt-get update -qq && apt-get install -y -qq graphviz && pip install -q pylint && \
   pyreverse -o dot -p vllm_v41 -d /out <files...> && \
   sed -i "s/{'"'"'\([a-zA-Z_]*\)'"'"'}/('\''\1'\'')/g" /out/*.dot && \
   for f in /out/*.dot; do dot -Tsvg "$f" -o "${f%.dot}.svg"; done'
```

> `sed` 那步是必须的：pyreverse 把 `TypedDict` 里的 `dynamic_dims={'np'}` 原样写进 record label，`dot` 会报 `bad label format`。

## 7. 未完成 / 待办

- E2 参数表：尚未对 48 个分片发 HTTP Range 读取 header（当前只用了 index 的名字清单）。
- E3 官方 `inference/model.py` 的 `torch.fx` trace：需要 torch 容器；本机单卡 4GB，只能 `meta` device。
- E5 交叉核对：激活参数 8B/16B 与 KV 压缩比尚未做数值反算。
- 三引擎对比表中的 kernel 后端一列只到文件级，尚未到具体 kernel 函数。

## 8. 源码映射

| 机制 | vLLM | SGLang | DeepInfer |
|---|---|---|---|
| compress_ratios 长度校验 | — | `configs/model_config.py:384` | `hugging_face/config.py:151`（含 `n_layer+nextn` 断言） |
| 候选块两级过滤 | `nvidia/model.py:491-504` | `MQALayer` 内部 | `cross_layer.py` / `index_attn.py` |
| hc 参数 | `nvidia/model.py:213-216` | `deepseek_v4.py:2109-2119` | `v4_modules/hc.py:57,367` |
| MTP | `model_executor/models/deepseek_mtp.py` | `deepseek_v4_nextn.py` | `mtp/dflash.py` |
