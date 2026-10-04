# variants/003 · T1d KDA：递归状态 + 三步 DPLR + 逐通道门控，记忆恒定 O(1)

日期：2026-10-04｜线：variants（T1d）｜设计：doc/topics/t1d_kda.md（DESIGN v1.1，推荐项默认定稿：①K3 有界衰减 ②d_g=64 ③β 每头标量 ④kv_org 声明形态）

## WHAT

注册 `kda` 注意力变体（C3 挂载，`src/nano_model/kda.py` 新文件）：

- 核心递归：`S_t = (I−βkkᵀ)·Diag(α_t)·S_{t-1} + β·k·vᵀ`（列向量约定，S∈R^{d_k×d_v} 行=key 通道）；实现走官方**三步 DPLR**（①对角衰减 ②Rank-1 纠偏读「衰减后」状态 ③KV 写入），每步 O(d_k·d_v)，与朴素公式等价（K2）
- 完整流水线：QKV 投影 → **key 短卷积**（kernel=4 depthwise 因果，conv1d 左补齐）→ q/k **L2 归一化**（精确擦除前提）→ **α 低秩瓶颈**（SiLU(256→64)→W_down→K3 有界衰减 g=g_min·sigmoid(e^A·z)，g_min=−5，A 可学习标量）/ **β sigmoid 每头标量** → 逐 token 递归 → o=qᵀS → RMSNorm+输出门控 → o_proj
- **NoPE**：positions 参数不参与计算（位置隐式在衰减中），仅 C3 接口兼容
- 维度：d_k=d_v=head_dim=32，H=8；状态每层恒定 H·head_dim²·4B = 32768B（32KB），不随序列增长
- kv_org：pools=1 / per_token_bytes=0 / layout="recurrent_state"——**C3 表达力缺口**（per_token_bytes 语义装不下「每层恒定状态」，0 是现行字段下最诚实声明；T3 stretch 观察时触发 C3 演进，PLAN L144）
- **state 二元组** `(S, k_hist)`：S [B,H,dk,dv] 递归态 + k_hist [B,K−1,H·dk] 短卷积 k_raw 滚动历史（decode 卷积窗口需要前 3 帧，递归态表达不了这段局部历史——**实现期发现，DESIGN v1.0→v1.1 修订**）；forward in-place 写回（递归态必须回流调用方，与 T1b/T1c「调用方可重算 cache」不同）
- 配套：config.py 增 `kda_d_g=64 / kda_g_min=-5.0 / kda_conv_kernel=4`（默认值，GQA/MLA/SWA 零影响）；__init__.py 增 kda 导入；selftest 增 K1–K9（K6/K7 为打印演示），V6 注册表名单更新（sorted 序 `["gqa","kda","mla","swa_csa"]`）
- 范围边界（设计显式偏差）：无 chunked 并行（WY/UT/FlashKDA 是训练效率机制，PLAN L113 范围=「递归状态」）；无 3:1 KDA:MLA 交错（层间混合是模型配置）；fp32 随机权重验证，不参与训练

## VERIFY（GPU，LV1-b 容器，35/35 全过 = V1–V11 + M1–M7 + S1–S8 + K1–K9）

命令：`docker run --rm --gpus all --network none -v "$PWD":/w -w /w -e PYTHONPATH=/w/nano-model/src nano-stack/base:torch-cu13-py312 python3 -u -m nano_model.selftest`

关键数值：

- K2 三步 DPLR ≡ 朴素公式：max|d| = **2.38e-07**
- K3 causal 前向 ≡ 独立参考实现（显式 tap 求和卷积 + 手工归一化 + 朴素公式，与 conv1d/F.normalize/kda_step 不同源）：max|d| = **1.37e-06**
- K4 64 步 state 续写 decode ≡ full forward（含 k_hist 滚动）
- K5 Delta Rule 精确覆盖：同 key 二次写入后 kᵀS ≈ v_new，max|d| = **4.77e-07**
- K6 演示：切换 token 处标量 α=0.05 → A:[0.15,0.09]（全删）vs 逐通道 α → A:[2.89,1.74]（稳定通道保留）——「选择性遗忘」可复现
- K7 演示：纠偏读未衰减状态（顺序错误）max|d| = 8.64e-02——先衰减再纠偏顺序敏感
- K8 O(1) 账面：N=64/256 状态 shape (1,8,32,32)=32768B 恒定 + per_token_bytes=0 自洽
- K9 短卷积因果：改 token 40 → 位置 <40 输出 bitwise 不变

## 教训

1. **β 的形状契约在 5 处重复编码，4 处各错各的**：β [B,H,1]→[B,H,1,1] 的升维在 kda_step、K2 朴素路径、K7 演示、_ref_kda 各写一遍，4 处漏 3 处（全是运行时广播错误，非数值错误所以好抓）。等价性检查的两侧代码独立就各自可能错——「独立参考实现」的代价是形状契约无单一事实源；[B,H,1]→[...,None] 应进 helper 或至少在 step docstring 里写死。
2. **einsum 输出下标必须出现在输入里**：`bhk,bhkd->bhv` 的 v 不在任何输入中（S 第二维标的 d）——把输出命名当自由变量是 einsum 常见笔误，运行时即报，无静默风险。
3. **管道 stdout 缓冲吞 traceback**：python 管道输出时 stdout 块缓冲、stderr 无缓冲 → 崩溃时 traceback 先落盘，stdout 积压在退出时才 flush，`tail` 看到的末尾是积压的 PASS 行而非真实错误——自测命令一律 `python3 -u`（T1c 的 `set -o pipefail` 教训之后同族第二课：错误可见性）。
4. **registered() 返回 sorted 序**：V6 预期名单要按字典序写（kda 插在 gqa 后）——名单类断言别按注册顺序心算。
5. **递归变体的 cache 语义与窗口/latent 类根本不同**：SWA/MLA 的 cache 调用方可从 k/v 重算，KDA 的 (S, k_hist) 不能——状态转移是 forward 的黑盒函数，必须 in-place 回流。这直接写进了 C3 的 layout 语义（recurrent_state），T3 block manager 消费时注意。

## 边界遵守

- 设计文档先于实现（DESIGN v1 → v1.1 修订 → IMPLEMENT），裁决项按推荐默认定稿并在记录头声明
- 记录边界：variants 工作只记 stack 侧 impl-record/variants/003，harness 侧无记录（root/012 边界裁决）
- 只动本 Topic 文件（kda.py/config.py/selftest.py/__init__.py/设计文档/本记录），root 线未提交变更不碰
- C5 合规：LV1-b 容器内挂载运行（live 代码压镜像内产物），`--network none`，宿主零依赖

## Pending

- PLAN 甘特图 writeback（t1d → done）归 PLAN 所在线，随下轮裁决
- C3 演进钩子：per_token_bytes 无法表达恒定状态——T3 block manager 做 KDA stretch 时触发（PLAN L144）
- fla 库 chunked KDA（WY/UT）与 FlashKDA 内核 = future work（学习价值高但无链路消费者，PLAN L113 范围外）
