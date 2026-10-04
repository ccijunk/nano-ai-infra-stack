# T1e · MoE-FFN + 执行策略收口（naive/flash 双路径）设计

状态：DESIGN v1（2026-10-04，变体线）｜实现：`nano-model/src/nano_model/moe_ffn.py`（新文件）+ `flash_softmax.py`（新模块，执行策略非变体）+ `attention.py`/`mla.py` 增 flash 分支
上游消费：T2c stretch（训练 MoE 配置，load balancing loss 落地）；T3（`repos/vllm` FusedMoE / grouped GEMM 阅读映射）；T2 训练默认仍 GQA+dense+naive（PLAN L127）。
机制依据：notes moe_vs_dense.md（Mixtral 结构/router/参数账）、notes moe_fc_optimization.md（负载不均 6.6×、aux loss、grouped GEMM 实测）、scratch/moe_grouped_gemm.py（**方案 A=naive 逐专家 GEMM / 方案 B=padded bmm**——PLAN L125「办法 A/B」的出处）；notes deepseek_v41_flash.md（flash 分块数学）。
公开仓库边界：notes/scratch 为 harness 内部资产，本仓库不可见，公式全部自带。

## 1. what / why

T1 变体线**收口 Topic**，两个正交半场：

1. **FFN registry 补 MoE 变体**：attention 已四变体（gqa/mla/swa_csa/kda），FFN 只有 dense。MoE = router 打分 + top-2 路由 + 专家 SwiGLU + load balancing loss 占位（2026-10-02 裁决进计划——学习价值优先于链路消费者，原则 7 适用边界）。
2. **执行策略收口**：`attn_impl` 插槽 T1a 起只有 "naive"（基类注释明言 T1e 扩展 flash）。补 flash 风格路径（分块 online softmax，不 materialize N×N，纯 PyTorch ~100 行）——对应 vLLM attention backend 抽象的另一半（backend 选择 ≠ 变体选择，同一直积的两种执行方式）。

## 2. MoE-FFN 结构与 nano 简化

```
vLLM fused_moe 四阶段（T3 阅读锚点）              nano 纯 PyTorch 对应实现
──────────────────────────────────────────────────────────────────────────
① route   gate→softmax→top-k（Mixtral 不重归一化）  router(x)→softmax→topk → w[N,k], ids[N,k]
② align   moe_align_block_size：按专家排序+块对齐    slots 展平→argsort(stable) 分段
          pad                                       （方案 A 不 pad / 方案 B pad 到 max n_e）
③ kernel  w13 单 fused GEMM + silu_and_mul + w2      w13[E,2I,D] 单 GEMM→chunk→silu(g)·u→w2
                                                     （A 逐专家 GEMM / B 单 bmm）
④ combine 加权求和回写 token                        index_add_(0, tok, w·y)

专家 = SwiGLU（与 dense 结构零区别，I_moe=256）
输出 = Σ_{i∈top2} w_i · Expert_{id_i}(x)
aux loss（占位）：L_aux = E · Σ_e f_e · P_e
  f_e = 路由到 e 的 token 占比 = counts/(N·k)，P_e = router 对 e 的平均概率
  （Switch Transformer 式；均匀路由 ≈ 1，单专家塌缩 = E；计算+暴露，不进训练 loss——T2c 消费）
```

config 增字段（带默认值，dense 路径零影响）：`moe_n_experts=8`、`moe_top_k=2`（Mixtral 同款）、`moe_intermediate=256`（专家比 dense 的 768 小——DeepSeek 式小专家，4GB VRAM 友好）。

nano 有意偏差（显式声明）：

1. **Mixtral 路由形态**：softmax 全局打分后直接取 top-2 权重（选中集合**不重归一化**，Mixtral 同构）；DeepSeek-V3 的 sigmoid+bias 无 aux loss 路线不做（另一教学点，避免双形态并置）。
2. **无 shared expert**（DeepSeek-V3 有 2 个共享专家；Mixtral 无——取 Mixtral 形态）。
3. **aux loss 占位**：forward 内计算并存 `self.last_aux_loss` 属性，不改 block/backbone 训练 loss；路由分布（各专家 token 计数）存 `self.last_route_counts` 供检查。
4. **grouped GEMM 主线 = 纯 PyTorch 方案 A/B，结构对齐 fused_moe**（用户裁决⑤「以 fused MoE 为设计中心」）：
   「融合」在纯 PyTorch 的落点 = ① w13[E,2I,D] gate|up 行打包，单 GEMM 出两路（省一次 launch）；
   ② 激活一次完成 silu(g)·u（vLLM silu_and_mul 的点积等价）；③ 方案 B 单 bmm 处理全部专家。
   方案 A = sorted 分段逐专家 GEMM（launch E 次，零浪费）；方案 B = pad 到 max n_e 后单 bmm
   （1 次 launch，浪费冷门专家——vLLM moe_align_block_size 块对齐的简化形态）。
   真 grouped（一次 kernel 处理所有形状）需 Triton = stretch 插槽（同一接口）；notes 实测教训
   （padded 反而慢 2×：41.9 vs 82.6 ms，浪费 115% 算力）以打印演示复现，nano 规模不作硬断言。
5. fp32 随机权重验证，不参与训练（T2c stretch 才训 MoE）。

参数账（教学点，notes 方法论）：总参数/激活参数分离——总 = E×3×I_moe×D，激活 = top_k×3×I_moe×D；与 dense 的 3×768×D 并列对比。

## 3. flash 执行策略（收口范围待裁决①）

```
分块 online softmax（flash-2 数学，纯 PyTorch）：
  外环 KV 块（C=64），内环该块内 online 归约：
    m_new = max(m, rowmax(Q·K_bᵀ))         # running max
    l     = l·exp(m−m_new) + rowsum(exp(S−m_new))
    acc   = acc·exp(m−m_new) + exp(S−m_new)·V_b
  终止：o = acc / l
因果 = 块级跳过（block_start > query_pos 的块整块跳过）+ 块内行级 mask。
```

- 挂载：`GQAAttention.forward` 与 `MLAAttention` 的 materialize 路径按 `attn_impl` 分支调 `flash_softmax.flash_mha(q, k, v, ...)`——MLA materialize 还原 k/v 后即 MHA，天然复用同一 kernel（执行策略与变体正交的实证）；absorb（MQA decode）保持原路径。
- **KDA 豁免**（机制层面无 softmax，递归无 N×N 可免；其分块对偶 = WY/UT chunked，T1d 已声明不做）。
- **SWA+CSA 待裁决**：PLAN L126 字面是「每个 attention 变体」；但双源（band mask + 行级 top-k mask）flash 化的边际教学价值低——T1c S4 的 LSE 重缩放合并**本来就是 flash-decoding 数学**，已演示过。推荐豁免（naive 为其唯一实现，attn_impl≠naive 时显式报 NotImplementedError——收口 = 每个变体对 attn_impl 有明确答复，不是每个变体都有 flash）。
- 结构性断言边界：「不 materialize N×N」无法用输出数值断言——GPU 下打印两路 `max_memory_allocated` 对比（不作硬断言，nano 张量太小差异不显著）+ 代码内块尺寸常量 C=64 上限即证据；声明此验证盲区。

## 4. 接口签名

```python
# nano-model/src/nano_model/moe_ffn.py（新文件；__init__.py 增一行 import）
@register_ffn("moe")
class MoEFFN(FFNLayer):
    def __init__(self, config): ...          # router Linear(D,E) + w13 [E,2I,D]（gate|up 打包）+ w2 [E,D,I]
    def _route(self, x): ...                 # ① softmax→top-2（不重归一）+ aux 统计 → last_aux_loss/last_route_counts
    def _permute(self, x, ids): ...          # ② slots 展平 + stable argsort 分段（moe_align 的无 pad 版）
    def forward(self, hidden_states) -> torch.Tensor: ...            # ③④ 方案 A：分段逐专家 GEMM + index_add
    def forward_grouped_b(self, hidden_states) -> torch.Tensor: ...  # ③④ 方案 B：pad→单 bmm→gather→combine

# nano-model/src/nano_model/flash_softmax.py（新模块，执行策略非变体）
def flash_mha(q, k, v, *, scale, is_causal=True, q_offset=0, block_size=64) -> torch.Tensor:
    ...  # [B,H,Tq,Dh] 进出；分块 online softmax，不 materialize [Tq,S]；scale 必传（两变体各自持有）

# attention.py：attn_impl ∈ {naive, flash}；mla.py：materialize 路径 ∈ {materialize, flash}（absorb 不变）
# kda / swa_csa：attn_impl != "naive" → NotImplementedError，消息含豁免理由（F3 断言「豁免」字样）
```

基类签名不动（attn_impl 是既有形参）；config 的 `attn_impl` 字段沿用（backbone block.py 已传播），selftest 显式构造 flash 实例验证，默认路径零影响。

## 5. 验证标准（E 系 = MoE，F 系 = flash）

三类检查覆盖（等价 / 独立语义 / 结构，T1c 教训）：

| # | 断言 | 类型 | 方法 |
|---|---|---|---|
| E1 | 注册 | 结构 | `"moe" ∈ registered()`；build_attention 不受影响 |
| E2 | MoE 输出 ≡ 稠密参考（PLAN L125①） | 等价 | 实现（方案 A dispatch）vs 参考（**全专家全 token 计算** + top-2 掩码加权，无 dispatch 代码）allclose 1e-5 |
| E3 | 方案 A ≡ 方案 B（PLAN L125 办法对齐） | 等价 | gather/scatter vs padded bmm 输出 allclose 1e-5；pad 位零贡献账面 |
| E4 | 路由分布不塌缩（PLAN L125②） | 独立语义 | 随机 router + 随机输入 3 seed：各专家 token 占比 ≤50%（大数定律）；aux ≈ 1（均匀下界，塌缩上界 = E） |
| E5 | 参数账（总 vs 激活） | 结构 | 总参数 = 8×3×256×256，激活 = 2×3×256×256（按 cfg 断言 numel 账） |
| E6 | top-2 权重语义 | 独立语义 | 手造 router logits：最大两专家权重 = 全局 softmax 值（不重归一），第三名权重不出现在输出 |
| F1 | GQA flash ≡ naive | 等价 | 同权重同输入 attn_impl 两路 allclose 1e-5（T=200 = 3×64+8，尾块 8 行） |
| F2 | MLA flash ≡ materialize naive | 等价 | materialize 路径 attn_impl 两路 allclose 1e-5 |
| F3 | 收口语义 | 结构 | kda / swa_csa 的 attn_impl="flash" → NotImplementedError 且消息含「豁免」理由（裁决①定稿） |
| F4 | 显存账面（打印不作断言） | 演示 | GPU 下 T=1024 两路 max_memory_allocated 对比 + 代码内块上限 C=64 常量即「不 materialize」证据 |

全部 fp32（随机权重）；device 跟随 `torch.cuda.is_available()`；E2–E6 用 T=128、B=2；E4 多 seed 重复 3 次防偶然。

## 6. 源码映射与范围边界

| nano 机制 | 生产参照（锚点引自 notes，一手 = Mixtral config.json 实测 / Switch Transformer 论文公式） | 备注 |
|---|---|---|
| router softmax + top-2 | notes moe_vs_dense.md（Mixtral 8x7B：experts=8, top-k=2，8x7B 命名辨析） | nano E=8, k=2 同款 |
| 专家 = SwiGLU（与 dense 结构零区别） | notes moe_vs_dense.md §「Dense FFN vs 单个专家」 | I_moe=256 小专家（DeepSeek 式） |
| aux loss 占位 | Switch Transformer L_aux = E·Σ f_e·P_e；notes moe_fc_optimization.md §5 负载均衡条目 | T2c stretch 落地训练 |
| grouped GEMM 方案 A/B | scratch/moe_grouped_gemm.py 实测（naive 41.9ms vs padded 82.6ms——padded 反而慢） | 纯 PyTorch 主线；Triton 真内核 = stretch（同一接口） |
| fused_moe 阅读映射 | `repos/vllm` fused_moe 层（PLAN L146，T3 消费，只读不实现） | |
| flash 分块 online softmax | flash-2 论文数学；notes deepseek_v41_flash.md（分块/LSE 重缩放同族）；vLLM backend 抽象（PLAN L126「backend 抽象的另一半」） | 纯 PyTorch ~100 行，非 Triton |
| **不做**（future work） | DeepSeek sigmoid+bias 无 aux loss 路由、shared expert、EP all-to-all（EP 是分布式形态，归 T2c 概念映射）、Triton grouped GEMM / FA2 真内核（stretch） | 声明即收口 |

**待裁决项汇总**（IMPLEMENT 前定稿）：
① flash 收口范围：gqa+mla 收口、swa_csa/kda 显式豁免（推荐——S4 已演示 LSE 数学，KDA 无 softmax）vs 含 swa_csa（PLAN L126 字面「每个变体」）vs 仅 gqa；
② MoE 尺寸：E=8 / top-2 / I_moe=256（推荐，Mixtral 形态 + DeepSeek 式小专家）vs I_moe=768（Mixtral 同规模专家）；
③ 路由权重：Mixtral 不重归一化（推荐，notes 同构）vs 选中集合内 softmax 重归一化；
④ grouped GEMM 打印基准：保留方案 A/B 耗时对比演示（推荐，notes 教训复现）vs 纯数值验证不加基准。

## 7. 裁决记录（2026-10-04）

① 用户两轮澄清后确认本 Topic 焦点 = MoE，未对 flash 范围分叉表态 → **按推荐项定稿：gqa+mla 加 flash，swa_csa/kda 显式 NotImplementedError**（歧义已显式上会两次并记录于此，非静默缩窄）；②③④ 均按推荐执行。
⑤ 第三轮上会：用户裁决「**flash 与 MoE 无关（正交），T1e 以 fused MoE 为设计中心**」→ §2 改写为 fused_moe 四阶段结构（route→align→fused GEMM→combine），w13 gate|up 打包为「融合」的纯 PyTorch 落点；flash 半场不再上会，按 ① 推荐项执行。

