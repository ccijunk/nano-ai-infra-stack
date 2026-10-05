# T3d · SWA 多池 block manager（engine 线，record engine/002）

状态：已完成（2026-10-05；DESIGN v1 签核 → IMPLEMENT（含决策②实现期扩展）→ LV1-b 26 passed → record engine/002）
上游基座：nano-vllm @ fbbd20f（T3 主线交付态）
契约输入：C3（**只读消费**——`KVOrganization.pools: int` 语义不扩展）、C5 v2.1（LV1-b）、C7（production mapping 必附）
上游消费：T1c SWA+CSA2 变体落地 engine 线时的模型侧消费者（本 topic 只建引擎机制，测试用临时混合模型验证）

## 0. 问题与范围

SWA（sliding window attention）层只保留最近 W 个 token 的 KV。单池现状下，SWA 层的块与全注意力层同生命周期（活到 seq 结束）——SWA 的省显存收益完全丢失。PLAN L146 关键点：**per-token（GQA）与 SWA 滑窗块走不同池**（对齐 vLLM per-layer-type pool / KVCacheGroups）。

范围：**引擎机制 only**——多池 BlockManager、pool-aware Context/ModelRunner、窗口 attention。生产模型（char nano-model）pools=1 零变化；pools=2 的生产消费者是 T1c（未落），本 topic 用测试专用混合模型验证机制。

## 1. 池声明协议（C3 不动）

C3 冻结：`KVOrganization(pools: int, per_token_bytes, layout)`。T3d 定义**消费协议**（engine 侧语义，不改 C3 文件）：

| 配置 | 语义 |
|---|---|
| `kv_org.pools == 1` | 现状：全池，忽略窗口字段（零行为变化，22 测试回归锚） |
| `kv_org.pools == 2` | 两池形态：**pool 0 = 全注意力层**（prefix cache 语义），**pool 1 = SWA 层**（窗口 W） |
| 其他值 | 断言拒绝（nano 两池封顶，不做 N 池抽象） |

层→池映射从**侧车 config**（C1 侧车文件，模型自带）读，新增两个可选字段：

- `sliding_window: int`——窗口 W（token 数）
- `sliding_window_layers: [层号列表]`——SWA 层号；不在列表中的层 = 全注意力

engine 启动时一致性断言：`pools==2 ⟺ 两个字段齐备且列表非空`；`pools==1 ⟺ 两字段缺省`。

## 2. 机制设计

### 2.1 BlockManager（两池显式形态，不做池列表抽象）

```python
class BlockManager:
    def __init__(self, num_blocks: int, num_blocks_swa: int, block_size: int,
                 tier: KVOffloadTier | None = None): ...
```

- pool 0：现有字段原样（blocks/free_block_ids/hash_to_block_id/used），操作对象 = `seq.block_table`（**保留原名 = 全池**，prefix cache / hash 逻辑不动）
- pool 1：平行字段集 `*_swa`，操作对象 = `seq.swa_block_table`（新字段）；**SWA 池不参与 hash/prefix cache**（决策②）
- `can_allocate/allocate`：分配预算 = 全池需求 + SWA 池需求（两者各查各的 free list）
- `can_append/may_append`：两池各判一次/各分配一次
- **窗口回收（本 topic 的存在理由）**：decode 增长使最早块完全滑出窗口时，`swa_block_table` 从头部弹出并对块 `ref_count -= 1` → 归零即回 free list。窗口可见范围 = `[floor((L-W)/bs)*bs, L)`，swa table 长度上限 = `ceil(W/bs) + 1`（饱和后恒定，E-D2 断言依据）
- preempt/recompute：deallocate 两池；重算从零重建两表（Sequence 携带 swa_table 状态，`__getstate__` 走 shm 同步加字段）

### 2.2 KV cache 张量与层挂载（ModelRunner）

- `allocate_kv_cache`：两块张量 `kv_cache[2, L_full, blocks_full, bs, kvh, D]` / `kv_cache_swa[2, L_swa, blocks_swa, ...]`（`L_p` = 该池层数；GQA 下每层每 token 字节同构，池大小按层集合分开算）
- 池容量预算（可断言的确定性公式，不做动态挤占）：
  - `blocks_swa = max_num_seqs × (W // bs + 2)`（每 seq 窗口饱和占用 + 尾块余量）
  - `blocks_full = (可用字节 − blocks_swa × swa_bytes) // full_bytes`（SWA 先按需扣除，余额全给全池）
- Attention 模块按层号获得 `pool_idx`（0/1）与 `window`（pool 1 = W，pool 0 = None）；挂载对应池的 k_cache/v_cache 视图
- `config.num_kvcache_blocks` 语义保持 = 全池块数；新增 `config.num_kvcache_blocks_swa`

### 2.3 Context 与 attention 前向

Context 增可选字段（pools=1 时恒 None，零开销路径）：

| 字段 | 全池 | SWA 池 |
|---|---|---|
| `slot_mapping` | 现有 | `slot_mapping_swa`（同一 token 的 swa 池槽位） |
| `block_tables` | 现有 | `block_tables_swa`（**裁剪后**的窗口表） |
| `context_lens` | L | `context_lens_swa = L − window_start` |

`Attention.forward` 分派（flash-attn 2.x 原生 `window_size` 参数）：

- **prefill**（两池都写 cache，KV 来源不同）：
  - 全池：现状不变（varlen + prefix cache block_table）
  - SWA 池：`flash_attn_varlen_func(..., window_size=(W−1, 0))`，k/v 用**本次计算内**的 k/v（无 block_table——SWA 池无前缀缓存，窗口外键本就不该看）
  - **实现期边界（IMPLEMENT 发现，2026-10-05）**：in-compute 路径要求窗口内键全部在本次计算中 → SWA 模型**不支持 chunked prefill**（`prepare_prefill` 断言 `start == 0`）；且 prefix cache 命中会让窗口内前缀键不可回放 → 见决策②扩展
- **decode**：
  - 全池：现状不变（with_kvcache + 全表 + cache_seqlens=L）
  - SWA 池：`flash_attn_with_kvcache(..., block_table=裁剪表, cache_seqlens=L−window_start)`——表已窗口对齐裁剪，flash 只见窗内键

CUDA graph：decode capture 变量增 `slot_mapping_swa / block_tables_swa / context_lens_swa`（pools=1 时以最小占位张量进图，语义不变）；冒烟测试覆盖。

### 2.4 模型侧

`NanoForCausalLM` 构造时按 config 算 `self.kv_org`（实例属性覆盖类默认 pools=1）：有窗口层 → `KVOrg(pools=2, per_token_bytes=..., layout="paged_kt_vt|paged_kt_vt_swa")`。层构建把 pool_idx/window 传给 NanoAttention。

**测试专用模型**（tests/，不入生产包）：`MixedWindowForCausalLM`——layer 0 = full，layer 1 = swa(W)；权重 = C1 fixture 原样复用（GQA 结构相同，加载路径同 E-B1）。生产消费者 T1c 落地时只需自带声明，不改引擎。

## 3. 验证标准（C5 LV1-b；LV2 声明）

- **E-D1 回归**：现有 22 测试零回归（pools=1 全路径含 prefix cache / seam / C2 server）
- **E-D2 账面**：长 prompt（> W+bs）decode：全池占用单调增长；SWA 池占用饱和后**恒定** ≤ `ceil(W/bs)+1` 块/seq；`blocks_swa` 预算公式可复核
- **E-D3 正确性**：MixedWindow batch greedy ≡ serial ≡ fp32 naive **带窗**参考（reference_model 增 window mask；decisive 步 gap≥5e-2 前置，同 E-B2 方法）
- **E-D4 回收**：seq A 跑至窗口饱和 → 退出；seq B 启动复用 A 释放的 SWA 块（free list 观察 ref_count 归零→复用）
- **E-D5 graph 冒烟**：pools=2 + CUDA graph（enforce_eager=False）decode 输出与 eager 一致
- **LV2 声明**：T3e 的 LV2 部署断言与池内部无关（C2 断言集模型无关）；pools=2 的 LV2 部署待 T1c 生产消费者落地后随其 topic 声明——本 topic LV1-b 收口

## 4. 决策

| # | 决策 | 依据 |
|---|---|---|
| ① | C3 不动，多池走消费协议（pools=2 + 侧车 config 两字段） | C3 = root 线冻结契约，修订须 root topic；engine 只读；`pools: int` 足以承载 |
| ② | SWA 池不做 prefix cache（hash 只在全池）。**IMPLEMENT 扩展（2026-10-05）**：pools=2 模型**整体禁用 prefix cache**（`can_allocate` 窗口短路）——调度层单一 `can_allocate` 无法混组（全池 cacheable × SWA 池窗口键不可回放，in-compute prefill 会静默丢失窗口内前缀键）；vLLM 同构 = `SlidingWindowSpec.prefix_cacheable=False` | 窗口裁剪使缓存命中依赖绝对位置，SGLang SWARadixCache 的复杂度对 nano 不成比例；pools=1 全池缓存不受影响（22 测试回归锚） |
| ③ | 两池**显式双字段**而非 N 池列表抽象 | nano 纪律：最小机制；pools ∈ {1,2} 断言封顶；T4 mini-sglang 若需 N 池再泛化 |
| ④ | 池容量确定性公式（SWA 先扣、余额归全池） | 可机器断言（E-D2）；动态挤占是 vLLM 混合分配器的生产级复杂度，nano 不背 |
| ⑤ | `seq.block_table` 保留原名 = 全池，新增 `swa_block_table` | 最小 diff：prefix cache / scheduler / engine 主路径零改动 |
| ⑥ | 测试专用 MixedWindow 模型，机制与生产消费者解耦 | T1c 未落；引擎机制先行可验（依赖 DAG：T3d 不依赖 T1c） |

## 5. 源码映射（C7 production mapping）

| nano 机制 | 生产锚点 | 宿主/语言 |
|---|---|---|
| 两池分型（full/swa） | vLLM `vllm/v1/kv_cache_interface.py`——`KVCacheSpec` 子类按层分组为 KVCacheGroups；`SlidingWindowSpec` | GPUModelRunner 同进程，Python |
| 窗口语义进 attention 后端 | vLLM attention backend `window_size` 透传（FA2 `flash_attn_varlen_func(window_size=...)`） | 同上 |
| SWA 独立 KV 池类 | SGLang `python/sglang/srt/mem_cache/memory_pool.py`——`SWATokenToKVPool` 与 `MHATokenToKVPool` 平行实例 | Scheduler 同进程，Python |
| SWA 块生命周期（窗口驱逐） | SGLang `swa_radix_cache.py`（SWA token 独立驱逐路径）；vLLM hybrid allocator 按组独立分配 | 同上 |
| 降级声明 | 不做：N 池泛化（vLLM groups）、SWA radix cache（SGLang）、动态池容量挤占（vLLM hybrid allocator） | nano = 两池显式 + 静态预算 |

## 6. 记录计划

`impl-record/engine/002_t3d_swa_multipool.md`（目录当前 001 → 002）；RECORD 先于 commit；T3d 完成 后声明「待回写甘特图」。
