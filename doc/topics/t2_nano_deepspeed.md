# T2 · nano-deepspeed — 训练线设计（DESIGN 2026-10-03）

状态：DESIGN 完成，待 sign-off 进入 IMPLEMENT ｜ 线：train（记录落 `impl-record/train/001`，该线首编号）
改造域：全部改动在 `nano-deepspeed/` fork（submodule, ccijunk/nano-deepspeed）；`nano-model/`（T1 产物）与其他线组件不动。

## What / Why

把 T1 的 nano_model 接入 fork 基座的 nano-deepspeed 训练栈（train → export → serve 链的 train 环节）：

```
tiny-shakespeare(char-level) → CharTokenizer → block Dataset
  → nano-deepspeed initialize()（ZeRO 0/1/2 + grad accumulation, 双形态: 本地/2-pod）
  → engine 级 checkpoint save/resume（optimizer shard + RNG state, 落 PV）
  → 导出 C1 safetensors = train→serve 交接物（T3/T4 的 serve 输入）
```

基座盘点结论（全部源码确认）：

| 能力 | 基座现状 | T2 动作 |
|---|---|---|
| ZeRO 0/1/2 | `zero_optimizer.py` flat packing + 分区 fp32 master + rank-local shard state_dict（L411-446）| 直接用 |
| grad accumulation | `engine.py` backward 除以 grad_accum（L45）、`step()` 边界感知 no-op（L54-74）| 直接用 |
| 分布式 | `distributed.py` torchrun env 初始化，gloo/nccl 自动选（L10-19）| 直接用 |
| **engine checkpoint** | 无（仅 optimizer.state_dict） | 新建 `checkpoint.py` |
| **Tensor Parallel** | 无——`api.py:49` 显式 `del mpu` | 新建 `tensor_parallel.py` + TP 模型 builder |
| 训练脚本范式 | `examples/train_qwen3_zero12_nano.py`（HF Qwen SFT + wandb） | 参照循环写法，换 nano_model + tiny-shakespeare |

## 接口签名

### 1. TP 线性层（fork 新增 `nano_deepspeed/tensor_parallel.py`，Megatron 语义）

```python
class ColumnParallelLinear(nn.Module):
    """Y = XA，A 沿输出维切分：Y_local = X @ A[rank]。
    无通信（gather_output=False 默认）。用于 q/k/v/gate/up。"""

class RowParallelLinear(nn.Module):
    """Y = XA，A 沿输入维切分：输入已并行（input_is_parallel=True），
    本地 GEMM 后 all-reduce（reduce_output=True 默认）。用于 o_proj/down_proj。
    语义锚点：repos/vllm/vllm/model_executor/layers/linear.py:430（Column）、:1623（Row，
    reduce_results → all-reduce :1775）——vllm 的 Megatron 式并行层实现即生产对照。"""

def init_tp_groups(tp_size: int) -> ProcessGroup  # tp_group = world（nano 只做 tp=dp_world 单轴）
```

切分位置映射（GQA + SwiGLU）：

| 层 | 形状（nano） | 并行方式 | 通信 |
|---|---|---|---|
| q/k/v_proj | [256,256] / [64,256]×2 | Column | 无 |
| o_proj | [256,256] | Row | all-reduce |
| gate/up_proj | [768,256]×2 | Column | 无 |
| down_proj | [256,768] | Row | all-reduce |
| embed_tokens / lm_head（tied）| [vocab,256] | **replicated**（char vocab ~65，切分无学习价值） | 无 |
| RMSNorm / q_norm / k_norm / RoPE | — | replicated（head_dim 切后 norm 按 rank 内头数重复） | 无 |

GQA 切分安全：n_heads=8, n_kv_heads=2, tp=2 → 每 rank q=4 heads + kv=1 head，
`enable_gqa` 约束 q_heads % kv_heads == 0 仍满足；RoPE cos/sin 与 head 无关，天然安全。
`assert n_heads % tp == 0 and n_kv_heads % tp == 0`。

### 2. TP 版模型（fork 新增 `nano_deepspeed/tp_nano_model.py`）

```python
class TPNanoModel(nn.Module):
    """同 C1 架构（RMSNorm/RoPE/GQA/SwiGLU），Linear 换并行版。
    Megatron 模式：建模代码 ≠ 并行建模代码（Megatron 自有 GPTModel + TP 实现，
    HF 权重经 checkpoint 转换进入）——故 TP 模型为 fork 内独立 builder，
    C1 safetensors = 交换格式，nano-model/ 零改动。"""
    def __init__(self, config: NanoConfig, tp_group: ProcessGroup) -> None: ...
    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor: ...  # hidden
    def compute_logits(self, hidden: torch.Tensor) -> torch.Tensor: ...

def load_tp_model(ckpt_dir: str | Path, tp_group) -> TPNanoModel
    # 读 C1 safetensors，按 rank 切片（Column 取 w[:, r*s:(r+1)*s]，Row 取 w[r*s:(r+1)*s, :]）
```

### 3. Checkpoint（fork 新增 `nano_deepspeed/checkpoint.py`）

```python
def save_checkpoint(ckpt_dir: Path, engine: DeepSpeedEngine, *,
                    tokenizer: CharTokenizer, config: NanoConfig,
                    step: int, epoch: int) -> Path
def load_checkpoint(ckpt_dir: Path, engine: DeepSpeedEngine) -> dict  # meta（step/epoch/...）
```

布局 `ckpt_dir/<tag>/`：

| 文件 | 内容 | 写入者 |
|---|---|---|
| `model/`（C1: model.safetensors + config.json + tokenizer.json） | rank0 全量（TP 模式先 gather）——**resume 后可直接被 T3/T4 消费** | rank0 |
| `optim_rank{r}.pt` | optimizer.state_dict()（stage1/2 = rank-local shard；stage0 = full） | 每 rank |
| `rng_rank{r}.pt` | torch CPU RNG + CUDA RNG（如有）+ python random state | 每 rank |
| `meta.json` | step、epoch、world_size、zero_stage、tp_size、git sha | rank0 |

resume 语义：同 world_size 同 stage（optimizer.load_state_dict 已强制校验，zero_optimizer.py L457-459）；
数据顺序经 `DistributedSampler.set_epoch(epoch)` 恢复。**不支持跨 world_size resume**（显式报错，与基座一致）。

### 4. 训练脚本（fork 新增 `train_nano_model.py`）

```
--data data/input.txt  --seq-len 256  --batch-size 8  --grad-accum 4
--steps 200  --lr 3e-4  --clip 1.0  --zero-stage {0,1,2}  --tp-size {1,2}
--val-ratio 0.05  --ckpt-dir runs/t2  --save-every 100  --resume <tag>(可选)
```

循环（参照上游 example 的边界感知用法）：

```python
loss = F.cross_entropy(logits[:, :-1].flatten(0, 1), labels[:, 1:].flatten())  # shift-CE
engine.backward(loss)   # 内部除以 grad_accum
engine.step()           # 边界外自动 no-op（engine.py L60-63）
```

模型输出接线：NanoModel.forward 返回 hidden（model.py:31），logits 走 compute_logits（:35）——
脚本内 `logits = model.compute_logits(model(input_ids, positions))`。
positions = arange(seq_len)（训练无 KV cache）。

依赖接线：本地 `uv pip install -e ../nano-model`（path dep）；
**Docker 构建上下文 = stack 根目录**（dockerfile 指 `nano-deepspeed/Dockerfile`，COPY nano-model 源码进镜像）——
fork 单独目录无法构建是接受代价，T3/T4 沿用同一决策。

## 验证标准（V1–V10，全部机器可验）

| # | 验证 | 判定 |
|---|---|---|
| V1 | 数据管线：CharTokenizer round-trip；block loader X/Y 严格 shift 对齐；positions=arange | assert |
| V2 | 训练收敛：stage0 单进程 200 steps | `mean(loss[-20:]) < 0.7 × ln(vocab_size)`（随机初始化基准） |
| V3 | ZeRO 等价：stage0/1/2 同 seed 各 200 steps（本地 torchrun 2-proc gloo） | 两段式：前 64 步 `max\|Δ\| < 1e-5` 且终点 `\|Δ\| < 5e-3` |
| V4 | ZeRO 分区账（结构性断言，非 RSS——CPU RSS 噪声 > nano 级 delta）：partition_size == aligned_total/world_size；per-rank state numel == full/world_size；stage2 无 grad_full 缓冲 | assert |
| V5 | resume 等价：100 步 → checkpoint → resume 至 200 vs 直通 200（同 seed 同数据序） | loss 曲线逐点一致（tol 1e-6）；meta.json step/epoch 正确续跑 |
| V6 | checkpoint 导出 = C1 合规：model/ 目录过 T1 V7 同款 key/dtype 校验（NanoModel.load_pretrained round-trip） | assert |
| V7 | TP 前向等价：TPNanoModel(tp=2, 本地 2-proc gloo) vs NanoModel 单进程，同 C1 权重同 batch | logits `max abs diff < 1e-5`（fp32） |
| V8 | TP 训练等价 vs 单进程（tp=2），拆两级：**V8a 梯度级**（同 batch 同 loss 公式，逐参数 rel<1e-3，sharded all_gather 还原——确定性主判据）+ **V8b 曲线级**（200 steps 同 seed，前 64 步 <1e-3 且终点 <5e-3——混沌容忍） |
| V9 | K8s 交付：2-pod torchrun Job（gloo CPU，hostPath PV）跑通；checkpoint 落 PV；meta.json 完整 | Job Completed + PV 文件在 |
| V10 | train→serve 交接 smoke：导出 C1 → nano_model.load_pretrained → greedy generate 200 字符 | 输出为可辨认 shakespeare 风格字符分布（非乱码），留档 |

执行形态：V1–V8 本机（`uv run python selftest_t2.py [v1..v8]`，多进程用 torchrun）；
V9–V10 minikube（T0b 工具链，hostPath PV）。

> **qk-norm 梯度跨 TP 规约（2026-10-03，V8a 实测抓到）**：q_norm/k_norm 对每头的
> q/k 做 RMSNorm，TP 下各 rank 只见自己的头切片 → 权重梯度是**局部部分和**（各 rank
> 不同），必须 all-reduce 求和（`reduce_tp_grads_`，先于外置裁剪）；其余 replicated
> 参数（embed/块内 norm/lm_head）输入经 f/g 恒等，梯度天然恒等。对应 Megatron
> finalize_model_grads.allreduce_layernorm_grads 处理 qk_layernorm 的机制（记忆知识）。
> 实测：修复前 V8a max_grad_rel=1.1，修复后 2.2e-06；V8b 曲线噪声底同步从 2.29e-4
> 落回 4.77e-7——此前观察到的「V8 混沌噪声」混有该 bug 的贡献，**不可对被 bug 污染的
> 噪声底校准容差**，确定性梯度探针（V8a）先行是正确顺序。

> **V3/V8 判据两段式（2026-10-03，VERIFY 实测）**：不同数值路径（stage 0 全量 master
> vs stage 1/2 分片 master；tp 的 repeat_interleave vs SDPA gqa）的曲线在最初几步就有
> ulp 级 fp 噪声（实测 2.4e-7@step3），经 AdamW 动力学混沌放大（200 步内 ~7000×，
> 实测 1.7e-3@step172）——单段 `max|Δ|<1e-4` 对 200 步长程比对数值上不可满足且无判别力。
> 改两段式：**前 64 步 max|Δ| < 1e-5**（真实分区/切分 bug 是 O(0.1+)，立即可见）+
> **终点 |Δ| < 5e-3**（容忍混沌；同一实现重跑仍是逐位确定，V5 逐位等价不受影响）。

> **epoch 对齐 grad_accum（2026-10-03，VERIFY 实测）**：每 epoch 只消费
> `L_aligned = L - L % grad_accum` 个 micro（尾部非整组丢弃，直通/续训丢同一批）。
> 否则 accumulation 组跨 epoch 边界，opt step 边界落在 `micro_in_epoch` 非 grad_accum
> 倍数处，resume 断言（本地 `_micro_steps` 从 0 起数与全局组对齐）必挂——200 steps
> 实测复现（quick 4 steps 不跨 epoch 故侥幸通过）。2-proc 下 L=257 → 256 = 64 opt
> steps/epoch。

> **V2 判据标定修正（2026-10-03，VERIFY 实测）**：原判据 `0.7 × mean(loss[:20])` 中，
> first20 在前 20 步已显著下降（实测 4.17→3.38），作为"初始损失"低估真实降幅（真实
> 4.17→2.39 = 0.574×）。改为对随机初始化基准 `ln(V)` 比较——语义不变（学到东西 vs 随机），
> 基准不受训练时长影响。修正记录进 impl-record/train/001。

## 非目标

- TP × DP 联合（tp=2 × dp=2 四 pod）——两轴分开验证（PLAN 未要求联合）
- NCCL / time-slicing GPU Job 变体——分布式逻辑验证 gloo 全覆盖；GPU 多 pod 训练对比归 T5（GPU pod vs CPU pod 吞吐对比项）
- ZeRO stage 3 / offload（基座显式 NotImplementedError，api.py L58-59）
- vocab 切分（VocabParallelEmbedding）——char vocab 太小无学习价值
- 流水线并行、fp16（nano 用 fp32 训练；bf16 autocast 基座已支持，不做验证重点）
- wandb（上游 example 有，nano 版去掉，loss 打 stdout + JSONL）

## 源码映射表

| T2 机制 | 生产对照（只读） | 说明 |
|---|---|---|
| Column/RowParallelLinear | repos/vllm `vllm/model_executor/layers/linear.py:430/:1623`（Row all-reduce :1775） | Megatron 列/行切的 vllm 同构实现，行号即证据 |
| TP 语义（切分+通信规则） | Megatron-LM 论文概念（无本地 repo）——vllm linear.py 为可查替身 | 概念锚点 + 代码锚点双轨 |
| ZeRO 0/1/2 | 基座 `nano_deepspeed/zero_optimizer.py`（fork 本体）+ DeepSpeed 论文 stage 语义 | 已实现，只验证不改 |
| 分布式 checkpoint（分 rank 落盘 + meta + 恢复校验） | MindSpeed/Megatron 分布式 checkpoint 思想（概念映射，harness 无该 repo，不标行号） | nano 版为同步朴素实现 |
| torchrun/K8s Job | torch.distributed launcher（`distributed.py:10-19`）；生产 = MindSpeed on K8s 多 pod | 形态保真：CPU pod + gloo |
| C1 交接 | stack `doc/contracts/weight_format.md` + `nano-model/src/nano_model/model.py` save/load_pretrained | train→serve 交接物 |
