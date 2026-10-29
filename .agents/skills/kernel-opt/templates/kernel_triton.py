"""Triton kernel 骨架 —— 复制此文件为 optimization/{kernel}/{kernel}_v1.py 后逐项替换。

本骨架只编码「容易出错且与性能无关」的惯例；性能决策留给变体。
配套：SKILL.md（循环与护栏）、references/optimization-strategies.md（策略目录）。
"""

import torch
import triton
import triton.language as tl


# ── 主机侧包装（唯一对外接口；签名一旦定下，变体之间不许改）────────────────
def {kernel}(x: torch.Tensor, *, out: torch.Tensor | None = None) -> torch.Tensor:
    """{一句话说明语义}。shape/dtype 契约写在这里。"""
    x = x.contiguous()                      # 不硬编码内存布局
    if out is None:
        out = torch.empty_like(x)           # 或按需分配中间量
    n = x.numel()
    BLOCK = triton.next_power_of_2(n)       # 或按 tile 规则推导
    grid = (triton.cdiv(n, BLOCK),)
    _{kernel}_kernel[grid](x, out, n, BLOCK=BLOCK, num_warps=4, num_stages=2)
    return out


# ── kernel ──────────────────────────────────────────────────────────────
@triton.jit
def _{kernel}_kernel(
    X_ptr, OUT_ptr,
    n,                                      # 标量放最后
    X_stride: tl.constexpr,                 # 编译期常量用 constexpr
    BLOCK: tl.constexpr,
):
    # 1) pid 必须转 int64：B*T*H 很容易超过 2^31，32 位指针算术语义上会溢出
    pid = tl.program_id(0).to(tl.int64)

    # 2) 偏移与 mask（尾部块、非 2 幂 shape 都要覆盖）
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n

    # 3) 载入：other=0 保证 mask 位置不引入垃圾值
    x = tl.load(X_ptr + offs * X_stride, mask=mask, other=0.0)

    # 4) 计算 —— 精度契约：参考实现是 fp32 时，dot 必须显式 ieee
    #    acc = tl.dot(a, b, input_precision="ieee")   # 不许默认 tf32
    y = x                                        # TODO: 替换为实际计算

    # 5) 写回
    tl.store(OUT_ptr + offs * X_stride, y, mask=mask)


# ── 自检（宿主直接跑；正式验证仍以 docker run 为准）──────────────────────
if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(1024, device="cuda", dtype=torch.float32)
    ref = x.clone()                       # TODO: 换成 PyTorch 参考实现
    got = {kernel}(x)
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5), (got - ref).abs().max()
    print("ok")
