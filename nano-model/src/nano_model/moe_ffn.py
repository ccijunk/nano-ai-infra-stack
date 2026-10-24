"""T1e · MoE-FFN（doc/topics/t1e_moe_flash.md §2）——fused_moe 四阶段的纯 PyTorch 落地。

结构（vLLM fused_moe 阅读锚点，T3 消费）：
  ① route   router→softmax→top-2（Mixtral 式，选中集合不重归一化）
  ② align   slots 展平 + stable argsort 按专家分段（moe_align_block_size 的无 pad 版）
  ③ kernel  w13 [E,2I,D] gate|up 行打包单 GEMM → silu(g)·u（silu_and_mul 点积等价）→ w2
  ④ combine index_add_ 加权回写 token
方案 A = 分段逐专家 GEMM（launch E 次，零浪费）；方案 B = pad 到 max n_e 单 bmm
（1 次 launch，浪费冷门专家——块对齐 fused kernel 的简化形态，Triton 真 grouped = stretch）。
aux loss 占位（Switch 式 L = E·Σ f_e·P_e）：只计算暴露，不进训练 loss（T2c 消费）。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .config import NanoConfig
from .registry import FFNLayer, register_ffn


@register_ffn("moe")
class MoEFFN(FFNLayer):
    """MoE：Mixtral 式 router + E 个 SwiGLU 专家（专家与 dense 结构零区别，参数打包共用）。"""

    def __init__(self, config: NanoConfig) -> None:
        super().__init__()
        D, I, E = config.hidden_size, config.moe_intermediate, config.moe_n_experts
        self.n_experts, self.top_k, self.intermediate = E, config.moe_top_k, I
        self.router = nn.Linear(D, E, bias=False)
        self.w13 = nn.Parameter(torch.empty(E, 2 * I, D))  # gate(前 I 行)|up(后 I 行) 打包——单 GEMM 出两路
        self.w2 = nn.Parameter(torch.empty(E, D, I))
        nn.init.normal_(self.w13, std=0.02)  # backbone._init_weights 只覆盖 Linear/Embedding
        nn.init.normal_(self.w2, std=0.02)
        self.last_aux_loss: torch.Tensor | None = None      # 占位暴露，backbone 不消费
        self.last_route_counts: torch.Tensor | None = None

    def _route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """① route：[N,D] → (w [N,k], ids [N,k], counts [E])，副作用更新 aux 统计。

        L_aux = E · Σ_e f_e·P_e：f_e = counts/(N·k)（专家 token 占比），
        P_e = probs.mean(0)（专家平均路由概率）。均匀路由 ≈ 1，单专家塌缩 = E。
        """
        N = x.shape[0]
        probs = self.router(x).softmax(dim=-1)              # [N,E] 全局打分
        w, ids = probs.topk(self.top_k, dim=-1)             # [N,k] 直接取值，选中集合不重归一化
        counts = torch.bincount(ids.reshape(-1), minlength=self.n_experts)
        f_e = counts.float() / (N * self.top_k)
        self.last_aux_loss = (self.n_experts * (f_e * probs.mean(0)).sum()).detach()  # 仅观察暴露：detach 防挂住 probs 活图（T2c 训练消费时取活图值，issue #7①）
        self.last_route_counts = counts
        return w, ids, counts

    def _permute(
        self, x: torch.Tensor, ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """② align：slot 展平 + stable argsort（专家分段连续，段内保序）。

        返回 xs [N·k,D]（按专家排序的 token）、tok [N·k]（行→token 映射，combine 用）、
        order [N·k]（排序索引，路由权重对位用）。
        """
        slots = ids.reshape(-1)                             # slot s ↔ token s//k，权重位 s%k
        order = torch.argsort(slots, stable=True)
        tok = order // self.top_k
        return x[tok], tok, order

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """方案 A：sorted 分段逐专家 GEMM + index_add combine。"""
        B, T, D = hidden_states.shape
        x = hidden_states.reshape(-1, D)
        w, ids, counts = self._route(x)
        xs, tok, order = self._permute(x, ids)
        ws = w.reshape(-1)[order]                           # [N·k] 与 xs 行对齐的路由权重

        ys = torch.empty_like(xs)
        start = 0
        counts_l = counts.tolist()                          # 一次 host sync（逐专家 .item() = E 次 GPU sync，issue #7①）
        for e, n_e in enumerate(counts_l):                  # ③ 每专家一次（w13 单 GEMM + silu(g)·u 融合激活）
            if n_e:
                h = F.linear(xs[start:start + n_e], self.w13[e])          # [n_e,2I] gate|up 融合单 GEMM
                g, u = h.chunk(2, dim=-1)
                ys[start:start + n_e] = F.linear(F.silu(g) * u, self.w2[e])
                start += n_e
        out = torch.zeros_like(x)                           # ④ combine：加权 scatter-add 回 token（[N,D]）
        out.index_add_(0, tok, ys * ws.unsqueeze(-1))
        return out.view(B, T, D)

    def forward_grouped_b(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """方案 B：pad 到 max n_e 后单 bmm（数值等价验证用；pad 位 silu(0)·0=0 零贡献）。"""
        B, T, D = hidden_states.shape
        x = hidden_states.reshape(-1, D)
        w, ids, counts = self._route(x)
        xs, tok, order = self._permute(x, ids)
        ws = w.reshape(-1)[order]

        e_sorted = ids.reshape(-1)[order]                   # 各行专家 id（分段内相同）
        starts = torch.cumsum(counts, 0) - counts           # [E] 各段起始 offset
        pos = torch.arange(xs.shape[0], device=x.device) - starts[e_sorted]  # 段内位置
        xp = torch.zeros(self.n_experts, int(counts.max().item()), D,
                         device=x.device, dtype=x.dtype)
        xp[e_sorted, pos] = xs                              # scatter 进 padded 布局 [E,max_n,D]
        h = xp @ self.w13.transpose(1, 2)                   # [E,max_n,2I] 单 bmm（gate|up）
        g, u = h.chunk(2, dim=-1)
        y = (F.silu(g) * u) @ self.w2.transpose(1, 2)       # [E,max_n,D] 单 bmm
        ys = y[e_sorted, pos]                               # unpad gather 回 slot 序
        out = torch.zeros_like(x)                           # ④ combine（[N,D]）
        out.index_add_(0, tok, ys * ws.unsqueeze(-1))
        return out.view(B, T, D)
