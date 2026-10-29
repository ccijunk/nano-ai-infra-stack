# 变体笔记 · {kernel} v{N}

> 纪律：**假设先写，结果后补**。生成这个变体之前，必须已读完 v1..v{N-1} 的全部笔记。

## 1. 假设

（一句话说清：改了什么 → 预期为什么变快，以及预期在**哪个 shape** 上变快）

- 改动：
- 预期机制：
- 预期受益 shape：
- 预期风险（哪个 shape 可能变慢）：

## 2. 改动摘要

| 项 | v0（基线） | v{N} |
|---|---|---|
| tile / BLOCK | | |
| num_warps / num_stages | | |
| 访存方式 | | |
| 精度路径 | | |
| kernel 数量 | | |

代码：`{kernel}_v{N}.py`

## 3. 验证（Gate G1 / G2 / G3）

| 闸门 | 结果 | 证据 |
|---|---|---|
| G1 正确性（allclose 1e-5，含边界 shape） | pass / fail | |
| G2 契约（签名、state 语义） | pass / fail | |
| G3 分权（`check_scope.py`） | pass / fail | |

失败的变体到此为止 —— **不许"修好再测"绕过记录**，修好就是下一个变体。

## 4. 测量

| shape | v0 median (μs) | v{N} median (μs) | speedup | p10/p90 |
|---|---|---|---|---|
| | | | | |
| | | | | |

原始 JSON：`bench/../{kernel}_v{N}.json`

## 5. 结论

- 假设成立 / 不成立，原因：
- 是否更新 best_variant：
- 下一个变体该试什么（依据本表哪一行）：

## 6. 若与预期不符，profile 说什么

（没有 profile 就不许写机制解释。贴关键指标：memory throughput / compute throughput / occupancy / 主要 stall）
