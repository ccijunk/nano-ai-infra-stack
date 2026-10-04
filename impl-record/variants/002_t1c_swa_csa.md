# variants/002 · T1c SWA+CSA2：滑动窗口 + 压缩稀疏注意力 + 跨层分摊三模式

日期：2026-10-04｜线：variants（T1c）｜设计：doc/topics/t1c_swa_csa.md（DESIGN v2，用户裁决纳入 CSA2；实现期补两处澄清见下）

## WHAT

注册 `swa_csa` 注意力变体（C3 挂载，`src/nano_model/swa_csa.py` 新文件）：

- 单层 = 近端全看（SWA 窗口 W=32）+ 远端精选（indexer 从压缩池选 top-k=16）+ K̃ = [K_swa ‖ K_cmp] **单次 softmax**；底座 GQA（有意偏差①，非 MLA latent）
- compressor：c_b = RMSNorm(Σ σ(W_g·h)⊙(W_v·h))，条目 K/V 独立投影，K 按块尾 4b+3 RoPE（块内顺序无关 → append 一致性自动成立）
- indexer：独立 query 投影 W_iq + RoPE@i（与块尾旋转的 K_cmp 构成相对位置打分，V4 位置感知同构）；条目侧复用压缩 K（有意偏差②，免独立 index 缓存池）
- **CSA2 三模式**（v2 裁决纳入，V4.1 报告 2.3 节）：`full`（自建候选池）/ `reindex`（复用前层池+条目，自己的 Q 池内重打分）/ `reuse`（复用前层 top-k 索引，零打分）；nano pool = topk×4 = 64，2 层 selftest 手工接线（CSA2Pool 共享对象），backbone 路径恒 full
- 双池 KV：kv_org pools=2 / per_token_bytes=**320**（swa 256 + cmp 折算 64）/ layout="swa_window+cmp_block"
- cache 语义（M5 惯例）：swa_cache=(k,v) 滚动窗口超 W 弃头；cmp_cache=(k_cmp,v_cmp) 块级追加、CSA2 只读共享；压缩条目由调用方「块满即算」调 `_compress_blocks`（偏差③无状态化），块边界对齐绝对位置网格
- dbg 属性 `_dbg`：scoring_width / cmp_idx / cmp_valid / win_cols / cmp_cols（S3/S4/S6/S7/S8 消费）
- 配套：config.py 增 `swa_window/compress_ratio/csa_topk/compress_dim/csa_pool_mult`（默认值，GQA/MLA 零影响）；__init__.py 增 swa_csa 导入；selftest 增 S1–S8、V6 注册表人口更新为 ["gqa","mla","swa_csa"]

设计文档实现期澄清（已在 doc 内同步）：① §2 indexer query RoPE 显式化（原式 (W_iq·h_i) 未写 RoPE，实现按位置感知补齐）；② §3 cache tuple 结构与「indexer 对外语义 = 块索引」（reindex 池内打分后经池列下标→块索引映射）。

## VERIFY（GPU，28/28 全过 = V1–V11 + M1–M7 + S1–S8）

关键数值：
- S4 双源单 softmax ≡ LSE 分块合并：max|d| = **2.83e-07**；错误示范（两次子 softmax 直接相加）max|d| = **9.52e-01**——正错差 6 个数量级，教学点可复现
- S5：96 步滚动窗口 + 块满即算 append ≡ full forward（t=0 空 cache 走 decode 分派亦一致）
- S6：N=64/128 decode 每步读 48 条（win 32 + cmp 16）× 256B = **12288B 常数**；打分宽度 [16,32] 随池增长——「读取常数、打分线性」的账面证据
- S7：打分 128→64（O(N)→O(pool)）；选中 ⊆ pool 结构成立；数值 max|d| = 2.68e-07；近似性 demo：layer-2 全局 top-16 与池内 top-16 平均重叠 **12.5/16**（候选池是近似过滤，V4.1 取 32× 大池的原因）
- S8：reuse 索引 bitwise == layer-1 top-k，scoring_width=0，输出 ≡ 同索引 gather 注意力
- S2：改窗口外 token，行 40+ **bitwise 不变**（全量因果下必变）——窗口物理删除的独立语义证据

## 教训

1. **001 教训 1 的续集——这次是结构检查立功**：reindex 首版把 `topk_idx` 留在池列下标空间（0..63），未映射回块索引（0..127）；参考实现按同一错误空间 gather，数值检查 max|d|=2.98e-07 照样通过（互相一致地错），是 S7① 的「选中 ⊆ pool」结构检查抓住的。推论与 001 相同但补第三条腿：**等价性检查 + 独立语义检查 + 结构（集合关系）检查，三者各有盲区**。根因：`argsort` 返回的是「被打分数组的下标」，池内打分数组的下标是池列不是块——跨间接层选择后必须显式回到物理索引空间。
2. **「块满即算」的归属方**：模块无状态（偏差③），压缩条目由调用方在块满时调 `_compress_blocks` 产出并**先 append 后 forward**——decode 在 t=4b+3 才能看到块 b，与 prefill 行语义（块尾 ≤ i 可见）逐点对齐；顺序反了 S5 就挂。无状态设计把一致性责任移到 cache 维护方，T3 block manager 要继承这个时序约定。
3. prefill 走「合并池 + 行级 mask」、decode 走「gather 后 concat」：两者数学同构（mask 列选择 ≡ gather），但 fp 归约顺序不同 → S5 只能 allclose 1e-5 不能 bitwise（M5 同款容忍度）。

## 边界遵守

- C3：registry.py / model.py 零改动；变体仅新文件 + `__init__.py` 一行 import + mode/pool 构造参数（CSA2 接线全部自包含于 swa_csa.py + selftest）
- C1：零变更（变体不落盘，V7 46-key 表原样通过）
- 001 遗留的仓库卫生项**已闭环**：`__pycache__` 历史清除 + `.gitignore` 落地见 impl-record/root/013（本线未受影响，pyc 噪音从此不进 status）
- 记录边界：本记录 = variants 线唯一 T1c 记录；harness 侧不再重复（record boundary 040 规则）

## Pending Gantt writeback

variants 线 t1c → done（root 线写 PLAN.md 甘特图时回填）。
