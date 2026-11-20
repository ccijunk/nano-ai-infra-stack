# root/029 · SMEM 空闲分配探针——脚手架就绪，C5 结论待跑

- 日期：2026-11-20
- 线：root（环境与契约之外的实测工具，载体 `demos/`）
- 触发：issue #33「多尺寸 block 交错是否产生无法复用的 SMEM 空洞」
- 状态：**DESIGN + 探针代码完成；宿主 `nvcc` 只做语法自检，C5 结论数据尚未产出**

## 决策

1. **只做行为层，不逆向分配算法。** 时间戳只能看见"驻留数"，看不见洞的地址；位图/首次适配/buddy 的判别不在本 issue。理由：公开文档（CUDA Guide / Runtime API / PTX ISA / CUTLASS）没有任何一处描述 SMEM 空闲块管理，先确认"现象是否可观测"才有资格谈算法。
2. **`HIT` 只标 `suspect`，不作为洞的证据。** 判定同时要求（a）有 block 在等，（b）某 SM 空闲 ≥ 32 KB，（c）窗口内该 SM 的 `used_bytes` 保持不变。即使三条全中，也无法区分"洞"与"调度器不做紧凑放置"，故 HIT 的唯一用途是触发 E3/E4 加码。
3. **尺寸取 64 / 32 / 16 KB。** 正好是 100 KB 的 1/2、1/3、1/6，`floor` 上界分别为 1、3、5——三者都整除，排除掉"按 2 的幂取整"这一混淆项后可干净地比较。

## 意外（初版探针的 7 个坑）

| # | 现象 | 根因 | 修法 |
|---|---|---|---|
| 1 | 编译报错 | `cudaOccupancyAvailableDynamicSMemPerBlock` 第一参数是 `size_t*`，实参写成 `int` 地址 | 形参改 `size_t avail` |
| 2 | 编译报错 | kernel 前多写了 `extern` | `__global__ void probe` |
| 3 | E1 非法访存 | `atomicAdd(slot,1)` 被 128 个线程都执行，每 block 写 256 条记录，环形缓冲溢出 | 记录写入包进 `if (threadIdx.x == 0)` |
| 4 | E1 满屏假 HIT | 判定用 `free_min > 0`，但一个 64 KB block 独占 100 KB SM 天然剩 36 KB 空闲 | 改为 `free_min >= SMEM_B[KID_A]` |
| 5 | 出现 `smid=20, free_peak=102400` 的假 HIT | `%smid` 是 0-based，循环写成了 `1..sms` | 循环 `0..sms-1`，向量尺寸改 `d.sms` |
| 6 | E2 根本没交错 | 原 `launch()` 内部 `cudaStreamSynchronize`，A 全跑完 B 才入队 | 拆成 `alloc_job` / `submit`（只入队）/ `collect`，两次 `submit` 后统一 `cudaDeviceSynchronize` |
| 7 | E1 出现瞬时假阳性 | 过渡帧（block 正在进出）被计入 | 只统计非过渡帧；过渡帧数单独打印 |

第 5 条最危险：它制造的假 HIT 看起来正是要找的现象，若不修会把结论直接钉死在错误的答案上。

## 本机数据（RTX 3050 Ti，20 SM，100 KB/SM）

仅供对照，**不是 C5 结论**（宿主 `nvcc -arch=sm_86` 语法自检路径）：

```
VERIFY_JSON {"kid":0,"smem_b":65536,"nmax":1,"avail_b":65536}
VERIFY_JSON {"kid":1,"smem_b":32768,"nmax":3,"avail_b":33024}
VERIFY_JSON {"kid":2,"smem_b":16384,"nmax":5,"avail_b":19456}
E1 frames=1482  frames_with_room_for_another=0
E2 samples=2314
Q2=HIT(suspect) [E2] window=1484 us  smid=0  free_peak=36864 B  used=const 65536
```

- E0 与 `floor` 上界完全一致（1 / 3 / 5），说明占用计算确实是纯除法。
- E1 单尺寸 1482 帧内没有一帧"有空间却驻留不足"。
- E2 出现一次窗口：SM0 空闲 36 KB、`used` 恒定 64 KB，B(32 KB) 未挤入。**这正是待测现象，但第 2 条决策使其只能算 suspect**——A 还在跑、B 可能只是没被派发到这颗 SM。

## 遗留

- 按 C5 跑 `demos/smem_block_hole/run.sh`（`docker run`），把 Q1/Q2 写回本记录；E3/E4 仅在 Q2 复现时展开。
- 若 Q2 长期 MISS，结论是"未观测到不可复用空洞"，并必须带上 DESIGN 第 7 节三条局限性。

本 Topic 未完成，待验证结论回填甘特图。
