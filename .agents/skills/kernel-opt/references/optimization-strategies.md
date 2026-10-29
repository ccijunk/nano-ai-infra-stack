# 优化策略目录（按瓶颈分类）

本文件是 `SKILL.md` 第 8 节引用的知识库：**agent 在 Step A 之后、Step B 之前读它**。
顺序是「先确认硬件能不能用 → 再判断瓶颈 → 最后按类挑策略」，倒过来做必然白干。

## §0 指令门槛自查表（写在最前面）

选任何策略前，先确认目标 GPU（compute capability，下称 CC）**有那条指令**：

| 原语 | 最低 CC | 说明 |
|---|---|---|
| `mma.sync`（m16n8k16） | 7.0 / 8.0 | Ampere 消费级（SM86）可用 |
| `cp.async` | 8.0 | 异步拷贝，绕寄存器 |
| `ldmatrix` | 7.5 | smem → 寄存器矩阵加载 |
| TF32 tensor core | 8.0 | 消费级 Ampere 也有 |
| BF16 / FP16 tensor core | 8.0 | |
| FP8 | 8.9 / 9.0 | SM86 **没有** |
| TMA（`cp.async.bulk` + descriptor） | 9.0 | SM86 **没有** |
| thread block cluster / DSMEM | 9.0 | SM86 **没有** |
| `wgmma`（warpgroup MMA） | 9.0 | SM86 **没有** |
| tcgen05 MMA / TMEM | 10.0 | SM86 **没有** |

**若某个策略依赖 SM90+ 原语，而目标是 SM86：直接跳过，不要"试试看"** —— 编译或加载会失败，浪费时间。

## §1 瓶颈分类（Step A 的产出之一）

| 分类 | 判据 | 典型信号 |
|---|---|---|
| `launch-bound` | kernel 耗时 ≈ 启动开销（几微秒），计算量极小 | 改 `num_warps` 几乎无变化；profile 显示 kernel 时间与 CPU 提交时间同量级 |
| `memory-bound` | 实测带宽 / 峰值带宽 > 60%，算力占用低 | HBM 读写是主因；算术强度 < 10 FLOP/Byte |
| `compute-bound` | 算力占用 > 60%，带宽占用低 | 大矩阵乘、tensor core 打满 |
| `balanced` | 两者都在 40–60% | 需要具体 profile 才能定向 |

**必须先量化再分类**。凭"这是 attention 所以是 compute-bound"下判断，是本 skill 最常见的失败来源。

## §2 `launch-bound` 的策略（按收益排序）

1. **合并调用**：把 T 次 launch 压成 1 次（循环放进 kernel 内部）
2. **减少 kernel 数量**：融合相邻的 elementwise 操作
3. **CUDA Graph**：把固定形状的多 kernel 序列捕获成图（注意：图内不能编译新 kernel）
4. **persistent kernel**：一次启动常驻，循环取任务（nano 尺度通常不需要）

> nano 尺度的核心教训：`grid` 只有几个 block 时，任何"更聪明的 kernel"都不会快；
> 唯一有效的优化就是**减少 launch 次数**。

## §3 `memory-bound` 的策略

1. **合并访存**：保证相邻线程读相邻地址；用 128-bit 向量化（`tl.load` 的块宽对齐到 4 个 fp32）
2. **减少往返**：把「读 → 写 → 再读」压成「读一次，算完就写」
3. **提高复用**：把复用的中间量留在寄存器/smem，而不是反复回 HBM
4. **packed varlen**：变长序列打包成一段连续内存，去掉 padding 浪费
5. **批量摊薄**：每 token 必须读一遍的常量（如递归状态）→ 一次读多个 token 分摊
6. **跳过无用写回**：只读不写的场景用 output-only kernel

> 判据公式：`理论下限(μs) = 必需字节数 / 有效带宽`。
> 算出来和实测差一个数量级，说明问题不在带宽，回到 §1 重新分类。

## §4 `compute-bound` 的策略

1. **喂饱 tensor core**：分块形状对齐 MMA atom（m16n8k16 的整数倍）
2. **提高算术强度**：算子融合，减少中间结果落盘
3. **提高 occupancy**：降寄存器压力（`maxnreg` / 减小 tile），让更多 warp 驻留
4. **流水**：`num_stages` ≥ 2，让搬运与计算重叠
5. **减少 mask 与分支**：边界处理放在外层，内层用无分支代码

## §5 度量纪律（结论可信度）

1. **warmup 必做**：首次调用包含编译/JIT，至少丢弃 20 次
2. **同进程对比**：v0 与 vN 在同一个进程里交替测，避免跨进程时钟差异
3. **报中位数 + p10/p90**：只报最小值会掩盖抖动
4. **带尺度**：每个结论必须写清 shape；`T=64` 的结论不能外推到 `T=8192`
5. **关闭干扰**：固定 clock、不要同时跑其他 GPU 任务
6. **CUDA Graph 场景**：图捕获后的回放只排队不等待，`elapsed_time` 需在 `synchronize` 之后读

## §6 反模式

- 在 SM86 上尝试 TMA / cluster / tcgen05 路径（见 §0）
- 用 `torch.nn.functional` 或 PyTorch 算子兜底，再宣称 kernel 加速
- 只在一个 shape 上验证就下结论
- 把 `autotune` 打开却不检查编译开销（单 shape 下常常倒亏）
- 改 `bench_spec.py` 的形状让它"看起来更快"（G3 直接红）
- 看到慢就调 `num_warps`，不做 profile（多数时候瓶颈不在 warp 数）
