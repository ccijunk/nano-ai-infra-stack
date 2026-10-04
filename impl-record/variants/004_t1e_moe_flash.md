# variants/004 · T1e MoE-FFN + flash 收口：fused_moe 四阶段落地 + 执行策略与变体正交

日期：2026-10-04｜线：variants（T1e，T1 变体线收口）｜设计：doc/topics/t1e_moe_flash.md（DESIGN v1 + §7 裁决 ①–⑤，⑤=用户裁决「flash 与 MoE 正交，以 fused MoE 为设计中心」）

## WHAT

### 半场一：MoE-FFN（主体，fused_moe 四阶段结构）

注册 `moe` FFN 变体（C3 挂载，`src/nano_model/moe_ffn.py` 新文件），结构对齐 vLLM fused_moe 四阶段（T3 阅读锚点）：

- **① route**：router Linear(D→E) → softmax → top-2（Mixtral 式，选中集合**不重归一化**）；副作用更新 aux 统计 `last_aux_loss = E·Σ f_e·P_e`（Switch 式，均匀≈1/塌缩上界=E）与 `last_route_counts`——只计算暴露不进训练 loss（T2c 消费）
- **② align**：slots 展平 [N·k] + `argsort(stable)` 按专家分段（moe_align_block_size 的无 pad 版），`tok = order // k` 建立排序行→token 映射
- **③ kernel**：专家权重打包 `w13 [E,2I,D]`（gate|up 行拼接，**单 GEMM 出两路**）+ `w2 [E,D,I]`，激活一次完成 `silu(g)·u`（vLLM silu_and_mul 的点积等价）——「融合」在纯 PyTorch 的落点
  - 方案 A = 分段逐专家 GEMM（launch E 次，零浪费）＝默认 forward
  - 方案 B = pad 到 max n_e 后单 bmm（1 次 launch，浪费冷门专家）＝`forward_grouped_b`（无循环：scatter 进 padded 布局 → 两次 bmm → gather 回）
- **④ combine**：`index_add_(0, tok, ys·ws)` 加权 scatter-add 回 token
- 配置：E=8 / top-2 / I_moe=256（Mixtral 形态 + DeepSeek 式小专家）；参数账：总 1,574,912 vs 激活 395,264（dense 层 589,824）——总/激活两账分离（Mixtral 8x7B 46.5B/12.9B 同理）
- 范围边界：无 shared expert（取 Mixtral 形态，DeepSeek sigmoid+bias 路线不做）；Triton 真 grouped GEMM = stretch 插槽（同一接口）；fp32 随机权重验证不参与训练

### 半场二：flash 执行策略收口（与 MoE 正交）

`src/nano_model/flash_softmax.py` 新模块（执行策略非变体）：`flash_mha(q,k,v,*,scale,is_causal,q_offset,block_size=64)`——分块 online softmax（flash-2 数学，纯 PyTorch ~40 行），外环 KV 块 + running max/sum + acc 重缩放累积（与 T1c S4 的 LSE 合并同族）。

- **挂载**：`GQAAttention`（attn_impl ∈ {naive, flash}）+ `MLAAttention` materialize 路径（attn_impl ∈ {materialize, absorb, flash}，flash = 还原 k/v 后换内核，`q_offset=s_prev` 支持前缀缓存）——执行策略与变体正交的实证
- **收口**：kda / swa_csa 的 attn_impl≠naive → NotImplementedError，消息含豁免理由（KDA 递归无 softmax 无 N×N；SWA+CSA 的 S4 LSE 合并已是 flash 同族数学）——收口 = 每变体对 attn_impl 有明确答复
- **m_safe 陷阱**：全遮行 `exp(-inf − (-inf)) = nan`，`m_safe = where(m_new == -inf, 0, m_new)`；因果下每行必有可见 key，终态 l>0
- scale 必传参数（GQA=1/√32、MLA=1/√48 各自持有，内核不做假设）；n_kv < n_q 块内 repeat_interleave
- 配套：config.py 增 `moe_n_experts=8 / moe_top_k=2 / moe_intermediate=256`（dense 路径零影响）；__init__.py 增 flash_softmax/moe_ffn 导入；selftest 增 E1–E6 + F1–F3 断言与 F4/E3 打印演示，V6 名单更新 `["dense","moe"]`

## VERIFY（GPU，LV1-b 容器，44/44 全过 = V1–V11 + M1–M7 + S1–S8 + K1–K9 + E1–E6 + F1–F3）

命令：`docker run --rm --gpus all --network none -v "$PWD":/w -w /w -e PYTHONPATH=/w/nano-model/src nano-stack/base:torch-cu13-py312 python3 -u -m nano_model.selftest`

关键数值：

- E2 MoE 方案 A ≡ 独立稠密参考（全专家全 token einsum + top-2 掩码加权，无 dispatch 代码）：max|d| = **1.68e-08**
- E3 方案 A ≡ 方案 B：max|d| = **1.68e-08**
- E4 路由不塌缩：3 seed max share = **0.15**（≤0.5），aux ≈ **1.001**（均匀下界 ≈1，塌缩上界 E=8）
- E5 参数账面：总 1,574,912 = router 2,048 + E·3·I·D 1,572,864 ✓
- E6 top-2 权重语义：手造 logits 下 max|d| = **0（bitwise）**——权重 = 全局 softmax 值 p[0,4]=[0.375,0.228]，未重归一化
- F1 GQA flash ≡ naive（T=200 = 3×64+8 尾块 8 行）：max|d| = **2.38e-07**
- F2 MLA flash ≡ materialize：max|d| = **5.96e-08**
- F3 kda/swa_csa flash → NotImplementedError 含「豁免」理由 ✓
- F4 演示：T=1024 手工 softmax materialize [T,T] = **87.7 MiB** vs flash 分块 = **31.9 MiB**（不作断言）
- E3 演示：nano 规模 A 0.72 ms vs B **0.40 ms**——方向与 notes 大规模结论相反（见教训 3）

## 教训

1. **combine 输出 buffer 的形状由目标决定，不由输入决定**：`zeros_like(xs)`（[N·k,D]，slot 维）vs 应为 `zeros_like(x)`（[N,D]，token 维）——dispatch 类代码里 slot 流水线（xs/ws/ys）与 token 流水线（tok/out）两条账并行，写 ④ combine 时容易顺着 ③ 的上下文拿错锚。E1 model-plug 测试（而非单测 MoEFFN）直接抓出。
2. **einsum 下标教训复发（003 教训 2 同族新形态）**：上回是输出下标不在输入中（`->bhv`），这回是输出下标出现两次（`nd,ede->ene` 的 e）——w13 [E,2I,D] 三维张量的下标命名要提前规划，e 既是专家维又想当中间维。两次都是运行时即报，无静默风险，但 confirms：einsum 前先写下每个下标的含义。
3. **基准结论必须标注规模边界**：notes 大规模实测「padded 比 naive 慢 2×（41.9 vs 82.6 ms，浪费 115% FLOPs）」，nano 规模（D=256, I=256, N·k=192）方案 B 反而快 1.8×（0.40 vs 0.72 ms）——小 GEMM 下 launch 开销主导（A 的 8 次串行 launch + .item() 同步），padding 浪费可忽略。两个结论都对，适用域不同；演示打印如实呈现并在设计文档声明「nano 不作硬断言」。
4. **设计期写明的陷阱 IMPLEMENT 期零成本**：m_safe（全遮行 nan）在 DESIGN §3 就写明，落码一次通过；对照组是 E 系的两个形状/下标 bug（设计未涉及实现细节处）。设计文档的「易错点清单」值得为每个数学机制维护。
5. **流程：上会问题用户未表态时，按推荐定稿 + 记录，不重复追问**：flash 范围歧义上会两轮用户均未理解问题（且第三方裁决「flash 与 MoE 正交」点破了本质——PLAN 文本把正交两件事写在同一行 L125/L126），第三轮才收敛。正交半场在 DESIGN 期就应按推荐默认 + 显式记录，把上会预算留给真正需要用户偏好的分叉。

## 边界遵守

- 设计文档先于实现（DESIGN v1 → §7 裁决 ①–⑤ 定稿 → IMPLEMENT），歧义三次上会全部留痕于 §7
- 记录边界：variants 工作只记 stack 侧 impl-record/variants/004，harness 侧无记录（root/012 边界裁决）
- 只动本 Topic 文件（moe_ffn.py / flash_softmax.py / attention.py / mla.py / kda.py / swa_csa.py / config.py / selftest.py / __init__.py / 设计文档 / 本记录），T2 submodule 与 T3 开题文件未碰
- C5 合规：LV1-b 容器内挂载运行（live 代码压镜像内产物），`--network none`，宿主零依赖

## Pending

- PLAN 甘特图 writeback（t1e → done，T1 变体线整体收口）归 PLAN 所在线，随下轮裁决
- T2c stretch：aux loss 进训练 loss + MoE 训练形态（EP all-to-all 概念映射）
- Triton grouped GEMM / fused_moe 真内核 = stretch 插槽（MoEFFN 接口已预留）；`repos/vllm` fused_moe 层阅读映射归 T3
- flash 的 `q_offset` 前缀缓存路径已实现但未入 selftest（M5 式 decode 走 absorb；T3 KVCacheManager 联调时补）
