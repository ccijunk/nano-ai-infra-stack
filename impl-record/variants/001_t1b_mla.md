# variants/001 · T1b MLA：nope/pe 双通道 + latent KV，materialize/absorb 双路径

日期：2026-10-03｜线：variants（T1b）｜设计：doc/topics/t1b_mla.md（DESIGN 冻结版，评审追加 M6b/M7）

## WHAT

注册 `mla` 注意力变体（C3 挂载，`src/nano_model/mla.py` 新文件）：

- 维度定稿：nope=32 / pe=16 / latent=64，H=8，v_dim=nope（DeepSeek 同构，缩值不缩形状关系）
- 缓存 = `[c_KV(64) ‖ k_pe(16)]` 跨头共享，kv_org：pools=1 / layout=mla_latent_pe / 160 B/token/层
- 归一化：q_norm 作用 per-head 48 维（拆分前），kv_norm 只归一化 latent，k_pe 不归一化只旋转（deepseek_v2.py:524,608 同构）
- 双路径同 scale `1/sqrt(nope+pe)`：materialize（每头还原 k/v → MHA，prefill 语义）；absorb（q_nope·W_UKᵀ 吸收进 Q 侧 → 对共享 latent 做 MQA，输出过 W_UV，decode 语义；vllm mla_attention.py forward_mqa 同构）
- forward 增 keyword-only `kv_c_cache/k_pe_cache`（append 式 decode；基类签名兼容扩展）
- 配套：config.py 增 `mla_nope/mla_pe/mla_latent`（默认值，GQA 路径零影响）；__init__.py 增 mla 导入；selftest 增 M1–M7、V6 注册表人口更新为 ["gqa","mla"]

## VERIFY（GPU，20/20 全过 = V1–V11 + M1–M7）

关键数值：
- M4 吸收等价：max|d| = **6.89e-08**（fp32；小于笔记 512 维 scratch 的 5.72e-06，维度越小累积越少）
- M7 低精度惩罚：bf16 双路径 max|d| = **9.77e-04**，是 fp32 的 ~10⁴ 倍——「吸收放大低精度误差」在 nano 上可复现
- M6 KV 账：MLA 160 B < GQA 256 B/token/层，且改头几何（4头×64维）MLA 账不变、GQA 账 256→512
- M6b 尺度外推：DeepSeek-V3 MHA 65536 B vs MLA 1152 B = **56.9×**（纯公式断言）
- M5：16 步逐 token append（absorb + 裸张量 cache）≡ materialize full forward
- M3：nope/latent 通道位置无关（bitwise），pe 通道随位置旋转

## 教训

1. **等价性检查对「共享错误」免疫**：causal mask 造反了（广播方向把 [key,query] 上三角喂给按 [query,key] 解读的 SDPA = 反因果），但 M4（absorb≡materialize）与 M5（append≡full）都同用这个错 mask，**互相一致地错**——只有 M2 的独立语义检查（改尾 token 不动前缀）抓得住。推论：每个新 kernel 必须同时配「等价性检查」与「独立语义检查」，缺一不可。
2. 测试侧 pos 长度（12）与输入 token 数（16）不匹配，在 rotary 索引处才炸——CUDA 形状错误报在数据流深处，构造输入时先对齐长度。
3. V6 注册表断言是**精确人口**（当前 ["gqa","mla"]）：T1c/T1d 注册时会再次打破——后续变体落地时同步更新，或届时改为子集断言。

## 边界遵守

- C3：registry.py / model.py 零改动（C3 约束达成）
- C1：零变更（变体不落盘，V7 的 46-key 表不受影响；若未来导出 MLA 模型，key 表扩展走 root 线契约流程）
- 仓库卫生（待 root 线处理）：__pycache__/*.pyc 已被 git 跟踪，本次未提交其变更；建议 .gitignore + git rm --cached

## Pending Gantt writeback

variants 线 t1b → done（root 线写 PLAN.md 甘特图时回填）。
