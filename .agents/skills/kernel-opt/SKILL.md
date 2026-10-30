---
name: "kernel-opt"
description: "Drives a measured kernel-optimization loop (analyze → validate → benchmark → profile → decide) with strict file ownership: the agent writes only kernel files, never tests or benchmarks. Invoke when writing a GPU kernel from a PyTorch reference, or when making an existing kernel faster in nano-ai-infra-stack."
---

# Kernel Opt — 测-判-改循环（CoVeR 变体）

把「从 PyTorch 参考实现出发，写一个 GPU kernel 并把它逼到最快」拆成**可审计的循环**，而不是一次成稿。
核心不是提示词，是两条硬约束：**只能改 kernel 文件**、**假设必须先于测量写下**。

## 0. 何时用 / 不用

**用**：
- 有一个 PyTorch 参考实现（或朴素 kernel），要写一个更快的版本
- 已有 kernel 要提速（换分块、改访存、加融合、调 `num_warps`）
- 需要把「快了 X 倍」变成可复现、带尺度的数字

**不用**：
- 只是想理解 kernel 原理（那是笔记的事，见 `notes/`）
- 改动会触及接口契约（`doc/contracts/`）—— 那是 root 线的 Topic
- 目标硬件根本跑不了目标指令（先查指令门槛，见 `references/optimization-strategies.md` §0）

## 1. 文件分权（硬约束，先于一切）

| 角色 | 路径 | 权限 |
|---|---|---|
| agent **可写** | `optimization/{kernel}/`（工作区）、kernel 源文件 | 写 |
| agent **只读** | 测试文件、`selftest`、`bench_spec.py`、`original_{kernel}.py` | 读 |
| agent **禁止** | `doc/contracts/`、`PLAN.md`、其他 Topic 的 doc、C5 命令形态 | 改 |

理由只有一句：**能改测试就能作弊，能改契约就能"通过"**。
落到本仓库：计数器不是「agent 会不会老实」，而是 `scripts/check_scope.py` 每次提交前跑一次，越界即红。

## 2. 工作区布局

```
optimization/{kernel}/
├── profile.md            基线档案（Step A 产出，之后只追加不重写）
├── original_{kernel}.py  基线快照（只读；后续所有对比都以它为 v0）
├── bench_spec.py         测速规格：入口函数 + 固定 shape 列表（只读）
├── {kernel}_v1.py        变体代码（唯一的可写产物）
└── {kernel}_v1_notes.md  变体笔记（模板见 templates/trial-notes.md）
```

`bench_spec.py` 只读是关键：它定义了「怎么量」，agent 不能改尺子。

## 3. 五步循环

### Step A · Analyze（一次性）

读参考实现与 `bench_spec.py`，写 `profile.md`，必须包含四项：

1. **shape 清单**：B / T / H / D，以及边界 case（非 2 的幂、非整除）
2. **瓶颈分类**：`launch-bound` / `memory-bound` / `compute-bound` / `balanced`
   —— 判据是 arithmetic intensity 与实测带宽/算力占用，不靠感觉
3. **硬件事实**：compute capability、可用 smem 上限、是否有该代指令（TMA / tcgen05 / cluster）
4. **基线数字**：v0 在**每个** shape 下的 latency（中位数，含 warmup）

漏掉任何一项，后面的"加速"都无法解释。

### Step B · Validate（CPU 侧，不跑 GPU）

只看静态约束，通过才允许上机：

- 语法与 import 能解析（`python -c "import ast; ast.parse(open(f).read())"`）
- 不含禁用项：`torch.nn.functional` 兜底、Python 侧 `for t in range(T)` 循环、硬编码 shape
- 边界处理存在：mask / 尾部块 / `tl.program_id(0).to(tl.int64)`
- 精度契约：fp32 累加、`tl.dot(..., input_precision="ieee")`（若参考是 fp32）
- `check_scope.py` 通过

失败 → 标 `REJECTED`，编号 +1，继续。**不许上 GPU 试运气**。

### Step C · Benchmark

```bash
python scripts/bench.py <module:attr> --kwargs '<json>' --warmup 20 --repeat 100
```

输出 JSON（median / p10 / p90），写进变体笔记。同一进程内对比 v0 与 vN，避免跨进程时钟漂移。

### Step D · Profile（按需，仅当 C 的结果与预期不符）

NCU 看 memory throughput / compute throughput / occupancy / 主要 stall。
没有 profile 就不许写"因为 X 所以 Y"的解释。

### Step E · Decide

按 order：**正确性 → 契约 → 更快**。三者任一不过即淘汰。
更新笔记（假设 → 结果 → 结论），更新 best_variant。

## 4. 变体笔记纪律

- **假设先写，结果后补**（防事后合理化）
- 生成新变体前必须读完全部旧笔记（循环要能学到东西）
- 每条结论必须带**尺度**：`"T=2048 时 1.4x；T=64 时 0.8x"`，禁止只写 `"1.4x"`

## 5. 护栏（四条）

| # | 护栏 | 判据 |
|---|---|---|
| G1 | 正确性 | 对拍参考实现，fp32 `allclose 1e-5`；含 T 非整除、B=1、D 非 2 幂 |
| G2 | 契约 | 接口签名不变；state 语义不变（如 in-place 写回、`data_ptr()` 不变） |
| G3 | 反作弊 | `scripts/check_scope.py` 通过；测试/bench_spec 的 git blob 未变。**先提交 DESIGN 文档再跑**，否则 `doc/` 会误报越界 |
| G4 | 收益 | 至少一个目标 shape 上 ≥1.05x，且无 shape 劣化超过 5% |

**停止条件**（任一即停）：
- 连续 2 个变体无提升（收益递减）
- `max_variants` 用尽（默认 8）
- 达成 `target_metric`

不许因为"还能再试一个"而跳过停止条件。

## 6. 命令形态（C5）

所有验证命令以 `docker run` 开头，宿主零依赖：

```bash
docker run --rm --gpus all --network none -v "$PWD":/w -w /w \
  -e PYTHONPATH=/w/nano-model/src nano-stack/base:torch-cu13-py312 \
  python3 -u -m nano_model.selftest
```

`scripts/check_scope.py` 只用标准库，宿主可直接跑；`scripts/bench.py` 在有 torch 时用 `cuda.Event` 计时，
无 torch 时退化为 `perf_counter`（纯 CPU 场景）。**正式测量一律在容器内跑**。

## 7. 反模式清单

- 跳过 Step A 直接写 kernel（无法解释加速来源）
- 只在大 shape 上报数字（尺度边界教训：结论会反向）
- 让 agent 顺手"修"测试（G3 直接红）
- 用 `torch.nn.functional` 兜底再宣称加速
- 在 `bench_spec` 里挑对自己有利的 shape
- 把 `autotune` 当万能键（nano 只有一种 shape，编译开销吃掉收益）

## 8. 参考文件

- `references/optimization-strategies.md` —— 按瓶颈分类的策略目录（含指令门槛自查表）
- `references/kda.md` —— KDA 事实卡（三步 DPLR / 状态规模 / chunk 与 split / 架构白名单 / 来源清单）
- `templates/trial-notes.md` —— 变体笔记模板
- `templates/kernel_triton.py` —— Triton kernel 骨架（含本仓库的精度与边界惯例）
- `scripts/bench.py` —— 通用测速器（输出 JSON）
- `scripts/check_scope.py` —— 文件分权检查（越界即红）
