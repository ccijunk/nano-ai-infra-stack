# T1a · 核心切片 + 契约冻结 — 设计文档

状态：DESIGN（2026-10-02）｜线：root｜验证标准全部机器可验证（§4）

## 1. what / why

**what**：nano_model 的最小可训练/可加载/可生成切片——decoder-only transformer（RMSNorm、RoPE、GQA、SwiGLU、pre-norm + residual）+ char-level tokenizer + safetensors 保存/加载 + `AttentionLayer`/FFN registry（注册项：GQA / dense）+ naive greedy generate。

**why**：这是全栈依赖根。T1a 冻结三条契约后，四条线（train/variants/engine/platform）只依赖契约、不依赖彼此实现，才能技术并行（root/004）。GQA 选择理由：与 fork 基座 nano-vllm 的 Qwen3 实现同构，映射最直接。

**范围外（明确不做）**：MLA/SWA/KDA/MoE（T1b–e）、flash 执行策略（T1e）、flash_attn 依赖、分布式训练（T2）、paged KV cache（T3 的 block manager）。

## 2. nano 尺度定界（GPU-first，RTX 3050 Ti 4GB）

| 字段 | 值 | 说明 |
|---|---|---|
| hidden_size | 256 | |
| n_layers | 4 | |
| n_heads / n_kv_heads | 8 / 2 | GQA 4:1 |
| head_dim | 32 | q_size=256, kv_size=64 |
| intermediate_size | 768 | SwiGLU 3× |
| vocab_size | 语料决定 | tiny-shakespeare char-level（~65） |
| max_position_embeddings | 1024 | |
| rope_theta | 10000.0 | |
| rms_norm_eps | 1e-6 | |
| tie_word_embeddings | true | lm_head 不单独存权重（C1） |
| 存储dtype | bfloat16 | 计算侧 fp32/bf16 autocast 均可 |

参数量 ≈ 3.0M；KV 每 token = 2×n_kv×head_dim×n_layers×2B = **1 KB/token**（1024 上下文 → 1MB，time-slicing 演示友好）。

## 3. 接口签名（C3 registry 代码即规范：`src/nano_model/registry.py`）

```python
@dataclass(frozen=True)
class KVOrganization:
    """每变体声明自己的 KV 组织——下游 KVCacheManager 分池依据（T3 消费）。"""
    pools: int                        # KV 池数量：GQA=1，MLA=1（latent），SWA=2（full+swa）
    per_token_bytes: Callable[[NanoConfig], int]   # 每 token KV 字节
    layout: str                       # cache 张量组织描述，如 "paged_kt_vt"

class AttentionLayer(nn.Module):
    kv_org: ClassVar[KVOrganization]          # 变体必须以类属性声明
    def forward(self, positions: Tensor[B,T],        # 绝对位置
                hidden_states: Tensor[B,T,D],
                attn_impl: str = "naive",             # 执行策略插槽：T1a 仅 naive
                ) -> Tensor[B,T,D]: ...

class FFNLayer(nn.Module):
    def forward(self, hidden: Tensor[B,T,D]) -> Tensor[B,T,D]: ...

def register_attention(name: str) -> Callable        # 装饰器；重名 raise ValueError
def register_ffn(name: str) -> Callable
def build_attention(name: str, config: NanoConfig) -> AttentionLayer   # 未知名 raise KeyError
def build_ffn(name: str, config: NanoConfig) -> FFNLayer

@dataclass
class NanoConfig:      # JSON round-trip（save/load config.json）
    vocab_size: int; hidden_size: int = 256; n_layers: int = 4
    n_heads: int = 8; n_kv_heads: int = 2; head_dim: int = 32
    intermediate_size: int = 768; rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0; max_position_embeddings: int = 1024
    tie_word_embeddings: bool = True; dtype: str = "bfloat16"
    attn_impl: str = "naive"      # 执行策略（T1e 扩展 flash）

class NanoModel(nn.Module):
    def forward(self, input_ids: Tensor[B,T], positions: Tensor[B,T]) -> Tensor[B,T,D]
    def compute_logits(self, hidden: Tensor[B,T,D]) -> Tensor[B,T,V]   # tied lm_head
    def save_pretrained(self, dir) -> None    # model.safetensors + config.json（C1）
    @classmethod
    def load_pretrained(cls, dir) -> "NanoModel"

class CharTokenizer:   # 语料 → sorted(set(chars))；vocab.json 持久化
    def encode(self, text: str) -> list[int]
    def decode(self, ids: list[int]) -> str

def generate(model, tokenizer, prompt: str, max_new_tokens: int) -> str
    # naive greedy：全量重算、batch=1、无 KV cache（T3 换 paged 路径）
```

结构决策：
- **pre-norm + 独立 residual 缓冲**（同 nano-vllm Qwen3DecoderLayer 形态）：`x = x + attn(norm1(x))`；`x = x + ffn(norm2(x))`——训练侧不做 fused add_rms（那是引擎优化，映射到 nano-vllm layernorm.py 的 add_rms_forward）
- **q_norm/k_norm on head_dim**（Qwen3 忠实，qkv_bias=False 路径）
- **注册制而非 if-else**：T1b–e 挂变体时不改NanoModel 一行——这正是「registry 真可插拔」的验收口径
- 执行策略作为 forward 参数而非独立类（T1e 若策略复杂化再升级为策略对象——不过度设计）

## 4. 验证标准（`uv run python -m nano_model.selftest`，全过才算完）

| # | 验证 | 断言 |
|---|---|---|
| V1 | 形状 | (B=2,T=16) 前向 → logits (2,16,V) |
| V2 | 因果性 | 扰动末位 token，前 T-1 个位置 hidden 全等 |
| V3 | GQA 语义 | 与 SDPA 参考实现（repeat_interleave kv）allclose atol=1e-5 |
| V4 | RMSNorm | 与公式 x/√(mean(x²)+ε)·w allclose |
| V5 | RoPE | 相对位置旋转不变性：rot(q_p)·rot(k_{p+r}) 与 rot(q_0)·rot(k_r) 一致 atol=1e-5 |
| V6 | registry | build("gqa")/build("dense") 成功；未知名 KeyError；重名注册 ValueError；`kv_org.pools == 1` |
| V7 | C1 符合性 | save 后 key/shape/dtype 与 `doc/contracts/weight_format.md` 表逐一相等 |
| V8 | 往返 | save→load→logits 与连续两次 load 结果：后者逐位相等；前者 max\|Δ\| < 1e-2（bf16 量化容差） |
| V9 | tokenizer | 语料样本 encode→decode 恒等 |
| V10 | 训练冒烟 | tiny-shakespeare 50 步，loss_final < 0.9 × loss_initial（单进程 torch，非 T2 分布式） |
| V11 | 生成 | greedy 确定性：同 prompt 两次生成逐位相同 |

## 5. 源码映射表（证据纪律）

| 机制 | nano_model（T1a 实现） | fork 基座 nano-vllm | 生产参照 repos/ |
|---|---|---|---|
| GGA→q/k/v 投影+split+q/k_norm | `model/attention.py` GQAAttention | nanovllm/models/qwen3.py:14-88 Qwen3Attention | vllm/model_executor/models/qwen3.py Qwen3Attention |
| RMSNorm（fused add 变体） | `model/norms.py`（仅 rms_forward 形态） | nanovllm/layers/layernorm.py:5-49 | vllm/model_executor/layers/layernorm.py |
| RoPE | `model/rotary.py` | nanovllm/layers/rotary_embedding.py | vllm/model_executor/layers/rotary_embedding.py |
| SwiGLU dense FFN | `model/ffn.py` DenseFFN | nanovllm/models/qwen3.py:91-117 Qwen3MLP | 同上 Qwen3MLP |
| pre-norm block | `model/block.py` | nanovllm/models/qwen3.py:120-159 | 同上 Qwen3DecoderLayer |
| HF 权重加载/C1 消费 | save_pretrained 产出 | nanovllm/utils/loader.py:12-28（packed_modules_mapping 分片合并） | vllm/model_executor/model_loader/weights_util.py |
| registry（差异点：nanovllm 无） | `registry.py` | — | vllm/attention/selector.py（backend registry 概念）、vllm/model_executor/models/registry.py |
| KV 组织声明 | KVOrganization（C3） | nanovllm/layers/attention.py:43-57（cache 形状硬编码） | vllm/v1/attention/backends（每 backend 声明 KV layout） |

差异点标注：nano_model 是**训练态自包含**模型（无 context/thread-local、无 paged cache、无 TP）——T3 以适配器桥接（C1 加载 + KVOrganization 接 block manager 分池），不把引擎概念倒灌进训练模型。

## 6. 目录

```
nano-model/
├── pyproject.toml            # uv 管理；package = nano_model（src layout）
├── src/nano_model/
│   ├── __init__.py  config.py  registry.py
│   ├── tokenizer.py  model.py（block/attention/ffn/norms/rotary 或分文件）
│   ├── generate.py  selftest.py（V1–V11）
└── data/tiny_shakespeare.txt   # 下载脚本一次性获取（T2 共享）
```
