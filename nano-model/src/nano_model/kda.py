"""T1d · KDA（Kimi Delta Attention）——线性注意力变体（doc/topics/t1d_kda.md）。

递归状态替代 per-token KV：每头一张 d_k×d_v 状态矩阵 S，记忆恒定 O(1) 不随序列增长。

    S_t = (I − β_t·k_t·k_tᵀ)·Diag(α_t)·S_{t-1} + β_t·k_t·v_tᵀ      （引自 notes kda_attention.md，
                                                                    源 = Kimi K3 技术报告 arXiv:2510.26692）

实现 = 官方三步 DPLR（①对角衰减 ②Rank-1 纠偏读「衰减后」状态 ③KV 写入），每步 O(d_k·d_v)，
≡ 朴素公式（K2 验证）。流水线：QKV 投影 → key 短卷积(kernel=4, depthwise 因果) → q/k L2 归一化
（Delta Rule 精确擦除前提）→ α 低秩瓶颈（SiLU→d_g→有界 sigmoid）/ β sigmoid → 逐 token 递归
→ o = qᵀS → RMSNorm + 输出门控 → o_proj。

NoPE：本层无 RoPE，位置信息隐式在门控衰减中（positions 仅 C3 接口兼容保留）。
KV 组织：per_token_bytes=0——C3 现行字段下最诚实的声明（每 token 增量为零）；
恒定量 H·head_dim²·4B/层以 layout="recurrent_state" 承载（C3 表达力缺口，T3 stretch 观察，设计 §3）。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .config import NanoConfig
from .norms import RMSNorm
from .registry import AttentionLayer, KVOrganization, register_attention


def kda_step(
    S: torch.Tensor,       # [B,H,dk,dv] 状态（行 = key 通道）
    q: torch.Tensor,       # [B,H,dk]    读取用（生成方向）
    k: torch.Tensor,       # [B,H,dk]    L2 归一化后单位范数——精确擦除前提
    v: torch.Tensor,       # [B,H,dv]    写入值
    alpha: torch.Tensor,   # [B,H,dk]    逐通道遗忘门 ∈ (0,1)（向量，非标量——KDA 与 Gated DeltaNet 的分界）
    beta: torch.Tensor,    # [B,H,1]     每头标量写入门 ∈ (0,1)
) -> tuple[torch.Tensor, torch.Tensor]:
    """单步三步 DPLR 状态更新 + 读取。返回 (S_t, o_t)，o = qᵀ·S_t（用更新后状态）。"""
    S = alpha.unsqueeze(-1) * S                                   # ① 对角衰减：Diag(α)·S，按行（key 通道）缩放
    v_old = torch.einsum("bhk,bhkd->bhd", k, S)                   # ② 读「衰减后」状态的旧值（先衰减再纠偏，顺序不可换）
    S = S - beta.unsqueeze(-1) * k.unsqueeze(-1) * v_old.unsqueeze(-2)   # ② Rank-1 纠偏：−β·k·v_oldᵀ（外积，非内积）
    S = S + beta.unsqueeze(-1) * k.unsqueeze(-1) * v.unsqueeze(-2)       # ③ KV 写入：+β·k·vᵀ（外积）
    o = torch.einsum("bhk,bhkd->bhd", q, S)                       # 读取（生成用 q，覆盖前查账用 k，两个读取别混）
    return S, o


@register_attention("kda")
class KDAAttention(AttentionLayer):
    """KDA：递归状态 + Delta Rule 精确覆盖 + 逐通道遗忘门（选择性遗忘）。

    状态（裸张量，调用方维护——T1b/T1c cache 惯例的递归版）：
      state = (S, k_hist)：S [B,H,dk,dv] 每头递归状态；k_hist [B,K−1,H·dk] 短卷积 k_raw 滚动历史
      （decode 步卷积窗口需要前 K−1 帧原始 key 投影——递归态 S 表达不了这段局部历史）。
      None = 零状态起步（prefill）；非 None = 续写，forward 内部 in-place 写回（递归态必须回流调用方）。
    """

    kv_org = KVOrganization(
        pools=1,
        per_token_bytes=lambda cfg: 0,   # 恒定状态：每 token 增量为零（C3 表达力缺口，设计 §3）
        layout="recurrent_state",        # 语义：H 张 d_k×d_v 状态，每层恒定 H·head_dim²·4B = 32KB（fp32）
    )

    def __init__(self, config: NanoConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.kernel = config.kda_conv_kernel
        self.g_min = config.kda_g_min
        dk = config.head_dim             # d_k = d_v = head_dim（v_dim=head_dim，GQA/MLA 同惯例）
        C = config.n_heads * dk          # q/k/v 投影宽度
        self.q_proj = nn.Linear(config.hidden_size, C, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, C, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, C, bias=False)
        self.conv = nn.Conv1d(C, C, config.kda_conv_kernel, groups=C, bias=False)   # depthwise 因果（左补齐）
        self.gate_up = nn.Linear(config.hidden_size, config.kda_d_g, bias=False)    # 低秩瓶颈：x→d_g
        self.gate_down = nn.Linear(config.kda_d_g, C, bias=False)                   #            d_g→H·d_k 原始分 z
        self.A = nn.Parameter(torch.zeros(1))                                       # e^A 锐度（K3 有界衰减）
        self.beta_proj = nn.Linear(config.hidden_size, config.n_heads, bias=False)  # 写入门 β（每头标量）
        self.gate_proj = nn.Linear(config.hidden_size, C, bias=False)               # 输出门控（逐通道）
        self.o_norm = RMSNorm(dk, config.rms_norm_eps)
        self.o_proj = nn.Linear(C, config.hidden_size, bias=False)

    def forward(
        self,
        positions: torch.Tensor,        # NoPE：不参与计算（位置隐式在衰减中），仅 C3 接口兼容
        hidden_states: torch.Tensor,    # [B, T, D]
        attn_impl: str = "naive",
        *,
        state: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if attn_impl != "naive":
            raise NotImplementedError(
                f"attn_impl '{attn_impl}' 未实现（KDA 豁免 flash：递归模型无 softmax，"
                "无 N×N 可省——收口见 T1e 设计 §3）"
            )
        B, T, _ = hidden_states.shape
        H, dk, K = self.n_heads, self.head_dim, self.kernel
        C = H * dk
        device, dtype = hidden_states.device, hidden_states.dtype

        if state is None:
            S = torch.zeros(B, H, dk, dk, device=device, dtype=dtype)
            k_hist = torch.zeros(B, K - 1, C, device=device, dtype=dtype)
        else:
            S, k_hist = state

        kr = self.k_proj(hidden_states).view(B, T, C)                   # 原始 key 投影（未卷积）
        # 短卷积：k_hist（前 K−1 帧）拼接后统一走 depthwise 因果卷积，取末 T 帧
        # （stateless 时 k_hist=0 等价于左补齐；输出 t 只用输入 t−K+1..t，K9 验证因果性）
        frames = torch.cat([k_hist, kr], dim=1)
        x = F.pad(frames.transpose(1, 2), (K - 1, 0))
        k_conv = F.conv1d(x, self.conv.weight, groups=C).transpose(1, 2)[:, -T:]
        k = F.normalize(k_conv.view(B, T, H, dk), dim=-1)
        q = F.normalize(self.q_proj(hidden_states).view(B, T, H, dk), dim=-1)
        v = self.v_proj(hidden_states).view(B, T, H, dk)
        z = self.gate_down(F.silu(self.gate_up(hidden_states))).view(B, T, H, dk)
        a_sharp = self.A.exp().clamp(max=80.0)  # e^A 上溢 → inf·0=NaN 且 α 塌缩；e^80 已使 sigmoid 饱和，clamp 零语义影响（issue #7①）
        alpha = (self.g_min * torch.sigmoid(a_sharp * z)).exp()    # 有界衰减：g∈(g_min,0)→α∈(e^g_min,1)
        beta = torch.sigmoid(self.beta_proj(hidden_states)).unsqueeze(-1)   # [B,T,H,1]
        ogate = torch.sigmoid(self.gate_proj(hidden_states)).view(B, T, H, dk)

        outs = []
        for t in range(T):                                              # 递归环（本质串行，无 chunked——设计偏差①）
            S, o_t = kda_step(S, q[:, t], k[:, t], v[:, t], alpha[:, t], beta[:, t])
            outs.append(o_t)
        o = ogate * self.o_norm(torch.stack(outs, dim=1))               # RMSNorm → 输出门控

        if state is not None:                                           # 递归态回流调用方（in-place 写回）
            s_buf, kh_buf = state
            s_buf.copy_(S)
            kh_buf.copy_(frames[:, -(K - 1):])                          # 滚动：弃最老帧、并入新帧
        return self.o_proj(o.reshape(B, T, -1))
