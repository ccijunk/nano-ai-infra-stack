"""T1c · SWA + CSA2（doc/topics/t1c_swa_csa.md §2/§3）。

单层 = 近端全看（SWA 窗口）+ 远端精选（indexer 从压缩池选 top-k）+ K̃ = [K_swa ‖ K_cmp] 单次 softmax。
CSA2 三模式（V4.1 报告 2.3 节跨层分摊；nano 2 层手工接线，pool = topk×4）：
  full    —— 自己全量打分建候选池（backbone 默认路径，单层语义）
  reindex —— 复用前层 cmp 条目 + 候选池，用自己的 W_iq 池内重打分
  reuse   —— 直接复用前层 top-k 索引，零打分

cache 语义（同 T1b：裸张量，selftest 手搓维护；forward 收历史、内部拼当前步）：
  swa_cache = (k [B,S,KV,Dh], v [B,S,KV,Dh])     滚动窗口，S ≤ W（超 W 弃头 = 物理删除）
  cmp_cache = (k_cmp [B,Nb,KV,Dh], v_cmp [B,Nb,KV,Dh])   压缩池，块级追加，CSA2 跨层只读共享
压缩条目由调用方「块满即算」产出（调 _compress_blocks），本模块无状态（有意偏差③）；
块边界对齐绝对位置网格：块 b 覆盖 [4b, 4b+3]，条目 K 按块尾位置 4b+3 旋转（"截至此块"，V4 同构）。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .config import NanoConfig
from .norms import RMSNorm
from .registry import AttentionLayer, KVOrganization, register_attention
from .rotary import RotaryEmbedding


@dataclass
class CSA2Pool:
    """layer-1 Full 填充、layer-2 消费的跨层共享对象；cmp 条目经 cmp_cache 只读共享，不复制。"""

    pool_indices: torch.Tensor | None = None  # [B,T,pool] layer-1 全量打分 top-pool（分数降序）
    topk_indices: torch.Tensor | None = None  # [B,T,topk] layer-1 的 top-k（= pool 前缀，Reuse 直接复用）


@register_attention("swa_csa")
class SWACSAAttention(AttentionLayer):
    """SWA+CSA：窗口原始 KV + 压缩条目双池，indexer 内容驱动选块，单次 softmax 双源合并。"""

    kv_org = KVOrganization(
        pools=2,
        per_token_bytes=lambda cfg: 2 * cfg.n_kv_heads * cfg.head_dim * 2  # SWA 池 256B/token
        + (2 * cfg.n_kv_heads * cfg.head_dim * 2) // cfg.compress_ratio,  # cmp 池折算 64B/token
        layout="swa_window+cmp_block",  # 池 0：滑窗原始 KV（O(W) 可回收）；池 1：压缩条目（块级追加）
    )

    def __init__(self, config: NanoConfig, mode: str = "full", pool: CSA2Pool | None = None) -> None:
        super().__init__()
        if mode not in ("full", "reindex", "reuse"):
            raise ValueError(f"unknown mode '{mode}'（可选 full/reindex/reuse）")
        if mode != "full" and pool is None:
            raise ValueError(f"mode='{mode}' 需要 layer-1 Full 产出的 CSA2Pool")
        self.mode, self.pool = mode, pool
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.window = config.swa_window
        self.ratio = config.compress_ratio
        self.topk = config.csa_topk
        self.pool_size = config.csa_topk * config.csa_pool_mult
        self.scale = config.head_dim ** -0.5
        self.i_scale = config.head_dim ** -0.5  # indexer 打分 scale（设计 §2：/sqrt(head_dim)）

        # GQA 半边（attention.py 同款：q/k_norm + RoPE）
        self.q_proj = nn.Linear(config.hidden_size, config.n_heads * config.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, config.n_kv_heads * config.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, config.n_kv_heads * config.head_dim, bias=False)
        self.o_proj = nn.Linear(config.n_heads * config.head_dim, config.hidden_size, bias=False)
        self.q_norm = RMSNorm(config.head_dim, config.rms_norm_eps)
        self.k_norm = RMSNorm(config.head_dim, config.rms_norm_eps)
        self.rotary = RotaryEmbedding(config.head_dim, config.max_position_embeddings, config.rope_theta)

        # compressor：c_b = RMSNorm(Σ_{t∈block} σ(W_g·h_t) ⊙ (W_v·h_t))，条目 K/V 独立投影
        C = config.compress_dim
        self.w_gate = nn.Linear(config.hidden_size, C, bias=False)
        self.w_value = nn.Linear(config.hidden_size, C, bias=False)
        self.cmp_norm = RMSNorm(C, config.rms_norm_eps)
        self.k_cmp_proj = nn.Linear(C, config.n_kv_heads * config.head_dim, bias=False)
        self.v_cmp_proj = nn.Linear(C, config.n_kv_heads * config.head_dim, bias=False)

        # indexer：独立 query 投影 W_iq（施 RoPE@i → 与块尾旋转的 K_cmp 构成相对位置打分）；
        # K 侧直接复用压缩条目 k_cmp，免独立 index 缓存池（有意偏差②）
        self.w_iq = nn.Linear(config.hidden_size, config.n_kv_heads * config.head_dim, bias=False)

        self._dbg: dict = {}  # scoring_width / cmp_idx / cmp_valid / win_cols / cmp_cols（S3/S4/S6/S7/S8 消费）

    # ---------- 公共 helper（selftest 手搓 cache 同样调用，M5 惯例） ----------

    def _qkv(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """GQA 投影 + RoPE。返回 q [B,T,H,Dh] / k [B,T,KV,Dh]（已归一化+旋转）/ v [B,T,KV,Dh]。"""
        B, T, _ = hidden_states.shape
        q = self.q_norm(self.q_proj(hidden_states).view(B, T, self.n_heads, self.head_dim))
        k = self.k_norm(self.k_proj(hidden_states).view(B, T, self.n_kv_heads, self.head_dim))
        v = self.v_proj(hidden_states).view(B, T, self.n_kv_heads, self.head_dim)
        q, k = self.rotary(positions, q, k)
        return q, k, v

    def _compress_blocks(
        self, hidden_states: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """块满即算：对给定 chunk 内的完整块产出压缩条目（尾部不满块丢弃）。

        返回 (k_cmp [B,Nb,KV,Dh] 已按块尾 RoPE, v_cmp [B,Nb,KV,Dh])；无完整块返回 None。
        块内顺序无关（σ(gate)⊙value 求和）→ 任意块对齐的 chunk 切分结果一致（append 一致性自动成立）。
        """
        B, T, _ = hidden_states.shape
        nb = T // self.ratio
        if nb == 0:
            return None
        h = hidden_states[:, : nb * self.ratio]
        s = (torch.sigmoid(self.w_gate(h)) * self.w_value(h)).view(B, nb, self.ratio, -1).sum(dim=2)
        c = self.cmp_norm(s)  # [B,Nb,C]
        k_cmp = self.k_cmp_proj(c).view(B, nb, self.n_kv_heads, self.head_dim)
        v_cmp = self.v_cmp_proj(c).view(B, nb, self.n_kv_heads, self.head_dim)
        end_pos = positions[:, self.ratio - 1 : nb * self.ratio : self.ratio]  # [B,Nb] 块尾绝对位置
        k_cmp, _ = self.rotary(end_pos, k_cmp, k_cmp)  # 条目 K 按块尾 4b+3 旋转；V 不转
        return k_cmp, v_cmp

    def _iq(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        """indexer query：W_iq + RoPE@i（位置感知，V4 indexer 同构），摊平 [B,T,KV*Dh]。"""
        B, T, _ = hidden_states.shape
        q_i = self.w_iq(hidden_states).view(B, T, self.n_kv_heads, self.head_dim)
        q_i, _ = self.rotary(positions, q_i, q_i)
        return q_i.reshape(B, T, -1)

    def _gather_cmp(
        self, cmp_flat: torch.Tensor, cmp_idx: torch.Tensor, topk_n: int, T: int
    ) -> torch.Tensor:
        """按行索引从压缩池 gather：[B,Nb,D] + [B,T,topk_n] → [B,T,topk_n,KV,Dh]。"""
        B, nb, D = cmp_flat.shape
        idx = cmp_idx.reshape(B, T * topk_n, 1).expand(B, T * topk_n, D)
        return cmp_flat.gather(1, idx).view(B, T, topk_n, self.n_kv_heads, self.head_dim)

    # ---------- 选择（indexer top-k，三模式分叉） ----------

    def _select(self, positions, hidden_states, k_cmp, block_end):
        """返回 (topk_idx [B,T,topk_n], topk_valid [B,T,topk_n])；无效候选以 -inf 沉底后截断。"""
        B, T, _ = hidden_states.shape
        nb = k_cmp.shape[1]
        device = hidden_states.device
        empty_i = torch.empty(B, T, 0, dtype=torch.long, device=device)
        empty_b = torch.empty(B, T, 0, dtype=torch.bool, device=device)
        if nb == 0 or self.topk == 0:  # 无候选池 / topk=0：跳过选择（S2 纯 SWA）
            self._dbg["scoring_width"] = 0
            return empty_i, empty_b

        if self.mode == "full":
            # 全量打分 O(blocks) → 候选池（降序）→ top-k = 池前缀（结构保证 topk ⊆ pool）
            qf = self._iq(positions, hidden_states)
            scores = torch.einsum("btd,bnd->btn", qf, k_cmp.reshape(B, nb, -1)) * self.i_scale
            valid = block_end.unsqueeze(1) <= positions.unsqueeze(2)  # [B,T,Nb] 块级因果
            scores = scores.masked_fill(~valid, float("-inf"))
            pool_idx = scores.argsort(dim=-1, descending=True, stable=True)[:, :, : min(self.pool_size, nb)]  # stable：-inf 平票/截断边界确定性（issue #7①）
            topk_idx = pool_idx[:, :, : min(self.topk, pool_idx.shape[-1])]
            topk_valid = scores.gather(-1, topk_idx) > float("-inf")
            if self.pool is not None:  # layer-1 职责：填充跨层共享对象
                self.pool.pool_indices, self.pool.topk_indices = pool_idx, topk_idx
            self._dbg["scoring_width"] = nb
        elif self.mode == "reindex":
            # 复用前层候选池，自己的 Q 池内重打分 O(pool)
            pool_idx = self.pool.pool_indices  # [B,T,pool_n]
            pool_n = pool_idx.shape[-1]
            pe = block_end.gather(1, pool_idx.reshape(B, -1)).view(B, T, pool_n)
            pool_valid = pe <= positions.unsqueeze(2)
            qf = self._iq(positions, hidden_states)
            kp = self._gather_cmp(k_cmp.reshape(B, nb, -1), pool_idx, pool_n, T)
            s2 = torch.einsum("btd,btpd->btp", qf, kp.reshape(B, T, pool_n, -1)) * self.i_scale
            s2 = s2.masked_fill(~pool_valid, float("-inf"))
            topk_cols = s2.argsort(dim=-1, descending=True, stable=True)[:, :, : min(self.topk, pool_n)]
            topk_valid = s2.gather(-1, topk_cols) > float("-inf")
            topk_idx = pool_idx.gather(-1, topk_cols)  # 池列下标 → 块索引（对外语义 = 块索引）
            self._dbg["scoring_width"] = pool_n
        else:  # reuse：直接复用前层 top-k 索引，不算不打分
            topk_idx = self.pool.topk_indices  # [B,T,topk_n]
            pe = block_end.gather(1, topk_idx.reshape(B, -1)).view(B, T, topk_idx.shape[-1])
            topk_valid = pe <= positions.unsqueeze(2)  # 有效性纯位置推导（无需打分）
            self._dbg["scoring_width"] = 0
        return topk_idx, topk_valid

    # ---------- 前向 ----------

    def forward(
        self,
        positions: torch.Tensor,        # [B, T] 绝对位置
        hidden_states: torch.Tensor,    # [B, T, D]
        attn_impl: str = "naive",
        *,
        swa_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        cmp_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if attn_impl != "naive":
            raise NotImplementedError(
                f"attn_impl '{attn_impl}' 未实现（SWA+CSA 豁免 flash：窗口+top-k 双源 mask，"
                "S4 的 LSE 重缩放合并已是 flash 同族数学——收口见 T1e 设计 §3）"
            )
        if swa_cache is None:
            return self._forward_prefill(positions, hidden_states, cmp_cache)
        return self._forward_decode(positions, hidden_states, swa_cache, cmp_cache)

    def _forward_prefill(self, positions, hidden_states, cmp_cache):
        B, T, _ = hidden_states.shape
        q, k, v = self._qkv(positions, hidden_states)
        device = hidden_states.device

        # 压缩条目来源：full 自算；reindex/reuse 用前层共享条目（只读）
        if self.mode == "full":
            if cmp_cache is not None:
                raise ValueError("mode='full' 自算压缩条目，不接受 cmp_cache")
            out = self._compress_blocks(hidden_states, positions)
            k_cmp, v_cmp = out if out is not None else (k[:, :0], v[:, :0])
        else:
            if cmp_cache is None:
                raise ValueError(f"mode='{self.mode}' 需要前层共享 cmp_cache=(k_cmp, v_cmp)")
            k_cmp, v_cmp = cmp_cache
        nb = k_cmp.shape[1]
        block_end = positions[:, self.ratio - 1 : nb * self.ratio : self.ratio]  # [B,Nb]

        topk_idx, topk_valid = self._select(positions, hidden_states, k_cmp, block_end)
        topk_n = topk_idx.shape[-1]
        self._dbg.update(cmp_idx=topk_idx, cmp_valid=topk_valid, cmp_cols=topk_n, win_cols=None)

        # 双源合并：K̃ 列 = [原始 T 列（行级 band mask） ‖ 压缩池 Nb 列（行级 top-k mask）]，单次 softmax
        # （合并池 + 行级 mask；列选择 ≡ gather，数学同构——设计 §2）
        K = torch.cat([k.transpose(1, 2), k_cmp.transpose(1, 2)], dim=2) if nb else k.transpose(1, 2)
        V = torch.cat([v.transpose(1, 2), v_cmp.transpose(1, 2)], dim=2) if nb else v.transpose(1, 2)
        row = torch.arange(T, device=device).view(T, 1)
        col = torch.arange(K.shape[2], device=device).view(1, -1)
        band = (col <= row) & (row - col < self.window)  # col ≥ T 时 col ≤ row 恒 False，天然只作用原始列
        mask = band.view(1, 1, T, -1).expand(B, 1, -1, -1).clone()
        if topk_n:  # 行级 top-k：选中且有效 → True
            cmp_mask = torch.zeros(B, T, nb, dtype=torch.bool, device=device)
            cmp_mask.scatter_(dim=-1, index=topk_idx, src=topk_valid)
            mask[:, :, :, T:] = cmp_mask.unsqueeze(1)
        o = F.scaled_dot_product_attention(
            q.transpose(1, 2), K, V, attn_mask=mask, scale=self.scale, enable_gqa=True
        )
        return self.o_proj(o.transpose(1, 2).reshape(B, T, -1))

    def _forward_decode(self, positions, hidden_states, swa_cache, cmp_cache):
        if self.mode != "full":
            raise NotImplementedError(f"CSA2 mode='{self.mode}' 仅 prefill 侧演示（设计 §4，decode 同构不单列）")
        if positions.shape[1] != 1:
            raise ValueError("decode 路径仅支持单 token（T=1）")
        B = hidden_states.shape[0]
        q, k, v = self._qkv(positions, hidden_states)
        device = hidden_states.device

        # 窗口半边：历史 + 当前步拼合后取末 W 条（超 W 弃头 = 物理删除）
        k_hist, v_hist = swa_cache
        k_all = torch.cat([k_hist, k], dim=1)
        v_all = torch.cat([v_hist, v], dim=1)
        win = min(self.window, k_all.shape[1])
        win_k, win_v = k_all[:, -win:], v_all[:, -win:]

        # 压缩半边：indexer 全池打分 → top-k → gather（无 mask：列选择即收集）
        k_cmp, v_cmp = cmp_cache if cmp_cache is not None else (k[:, :0], v[:, :0])
        nb = k_cmp.shape[1]
        if nb and self.topk:
            end = torch.arange(nb, device=device, dtype=positions.dtype) * self.ratio + self.ratio - 1
            qf = self._iq(positions, hidden_states)  # [B,1,KV*Dh]
            scores = torch.einsum("btd,bnd->btn", qf, k_cmp.reshape(B, nb, -1)) * self.i_scale
            scores = scores.masked_fill(~(end.view(1, 1, nb) <= positions.view(B, 1, 1)), float("-inf"))
            topk_idx = scores.argsort(dim=-1, descending=True, stable=True)[:, :, : min(self.topk, nb)]
            topk_valid = scores.gather(-1, topk_idx) > float("-inf")
            k_sel = self._gather_cmp(k_cmp.reshape(B, nb, -1), topk_idx, topk_idx.shape[-1], 1)
            v_sel = self._gather_cmp(v_cmp.reshape(B, nb, -1), topk_idx, topk_idx.shape[-1], 1)
            KV = self.n_kv_heads
            K = torch.cat([win_k.transpose(1, 2), k_sel.permute(0, 3, 1, 2, 4).reshape(B, KV, -1, self.head_dim)], dim=2)
            V = torch.cat([win_v.transpose(1, 2), v_sel.permute(0, 3, 1, 2, 4).reshape(B, KV, -1, self.head_dim)], dim=2)
            cmp_cols = topk_idx.shape[-1]
        else:
            topk_idx = torch.empty(B, 1, 0, dtype=torch.long, device=device)
            topk_valid = torch.empty(B, 1, 0, dtype=torch.bool, device=device)
            K, V, cmp_cols = win_k.transpose(1, 2), win_v.transpose(1, 2), 0
        self._dbg.update(
            win_cols=win, cmp_cols=cmp_cols, scoring_width=nb if self.topk else 0,
            cmp_idx=topk_idx, cmp_valid=topk_valid,
        )
        o = F.scaled_dot_product_attention(  # 无 mask：窗口列全可见、cmp 列已按有效性过滤
            q.transpose(1, 2), K, V, scale=self.scale, enable_gqa=True
        )
        return self.o_proj(o.transpose(1, 2).reshape(B, 1, -1))
