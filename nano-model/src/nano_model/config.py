from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass
class NanoConfig:
    """nano_model 配置。字段与 C1 侧车 config.json 一一对应（doc/contracts/weight_format.md）。"""

    vocab_size: int
    hidden_size: int = 256
    n_layers: int = 4
    n_heads: int = 8
    n_kv_heads: int = 2
    head_dim: int = 32
    intermediate_size: int = 768
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    max_position_embeddings: int = 1024
    tie_word_embeddings: bool = True
    dtype: str = "bfloat16"
    attn_impl: str = "naive"
    # MLA（T1b；GQA 模型忽略这三个字段，C1 键表不受影响）
    mla_nope: int = 32        # qk_nope_head_dim
    mla_pe: int = 16          # qk_rope_head_dim（q/k 共用）
    mla_latent: int = 64      # kv_lora_rank
    # SWA+CSA（T1c；GQA/MLA 模型忽略，C1 键表不受影响）
    swa_window: int = 32      # 滑窗宽度 W：原始 KV 条目数上限（超 W 弃头）
    compress_ratio: int = 4   # 压缩块长度：每 ratio 个 token 产出 1 条压缩条目
    csa_topk: int = 16        # indexer 每查询选中的压缩条目数（短序列自然截断）
    compress_dim: int = 64    # compressor 输出向量维度
    csa_pool_mult: int = 4    # CSA2 候选池大小 = csa_topk × csa_pool_mult（仅 CSA2 消费）
    # KDA（T1d；GQA/MLA/SWA 模型忽略，C1 键表不受影响）
    kda_d_g: int = 64         # 低秩瓶颈维度（K3 同款；nano 下无参数节省意义，保结构锚点）
    kda_g_min: float = -5.0   # 有界衰减下界：g = g_min·sigmoid(e^A·z) ∈ (g_min,0)，α = exp(g)
    kda_conv_kernel: int = 4  # key 短卷积 kernel（depthwise 因果，只作用于 key）
    # MoE（T1e；dense 路径忽略，C1 键表不受影响）
    moe_n_experts: int = 8      # 专家数 E（Mixtral 8x7B 同款）
    moe_top_k: int = 2          # 每 token 路由专家数 k（选中集合不重归一化）
    moe_intermediate: int = 256 # 专家 FFN 中间维（DeepSeek 式小专家；dense 为 768）

    def __post_init__(self) -> None:
        assert self.n_heads % self.n_kv_heads == 0, "GQA group size must be integral"
        assert self.hidden_size == self.n_heads * self.head_dim, "hidden_size must equal n_heads * head_dim"

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, d: dict) -> "NanoConfig":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json())

    @classmethod
    def load(cls, path: str | Path) -> "NanoConfig":
        return cls.from_dict(json.loads(Path(path).read_text()))
