# root/029 · SMEM 空闲分配探针——E3 实测未观察到不可复用空洞

- 日期：2026-11-20
- 线：root（环境与契约之外的实测工具，载体 `demos/`）
- 触发：issue #33「多尺寸 block 交错是否产生无法复用的 SMEM 空洞」
- 状态：**E0–E3 已完成并结案**；数据来自宿主 `nvcc -arch=sm_86`，C5 的 `docker run` 经用户裁定豁免（见「C5 偏离」）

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

## 实测（RTX 3050 Ti，20 SM，100 KB/SM，`nvcc -arch=sm_86`）

```
VERIFY_JSON {"kid":0,"smem_b":65536,"nmax":1,"avail_b":65536}
VERIFY_JSON {"kid":1,"smem_b":32768,"nmax":3,"avail_b":33024}
VERIFY_JSON {"kid":2,"smem_b":16384,"nmax":5,"avail_b":19456}
E1 frames=1482  frames_with_room_for_another=0
E2 samples=2314  Q2=HIT(suspect) window=1484 us smid=0 free_peak=36864 B used=const 65536
E3 A_end_last=600.1 us  C_end_last=1408.0 us
E3 B_start_first=824.3 us  B_start_last=824.3 us
E3 verdict=REUSE
```

### 结论 1：E2 的 HIT 是派发假象，不是洞

逐条事件重排 `out/e2.csv` 后：**80 个 B block 全部在 t=1484 µs 之后才启动**，而 A 的 4 个 wave 在 1141–1302 µs 才派发完。1484 µs 前 B 处于 pending，SM 上确实有 36 KB 空闲——但原因是 work distributor 先把 A 的 grid 派发完，再把 B 的 block 放上去，与 SMEM 能否分配无关。证据：B 一旦开始进入，就与 A 的最后一 wave 共存（`used` 升到 96 KB），说明 36 KB 空间本来就能放下 32 KB block。

→ 这正好印证第 2 条决策：`HIT` 不足以证明洞，必须加 E3。

### 结论 2：E3 未观察到不可复用空洞（REUSE）

构造：A(64 KB, 600 µs) 与 C(16 KB, 1400 µs) 同时驻留，A 先退出；700 µs 时提交 B(32 KB)。

- A 全部退出于 600.1 µs，C 仍在 1408.0 µs 才结束；
- B 在 **824.3 µs** 启动——此时 C 仍驻留，SM 上只剩 16 KB 在用、84 KB 空闲；
- B 与 C 共存 ⇒ 分配器可以复用 A 腾出的区域，**不是只能在高水位之上追加**（否则 B 必须等到 1408 µs）。
- E3 窗口内 `Q2=HIT(suspect) window=224µs` 是 A 退出到 B 到达之间的派发延迟，不是阻塞。

### 结论 3：E4 / E4b——更大的请求仍被立即接纳

先修正一个前提：**6 × 16 KB 装不进一个 SM**。E0 实测 `nmax(16 KB) = 5`（5×16384 + 5×1024 保留 = 87040 ≤ 102400；第 6 个超限）。所以碎片构型改为 5 × 16 KB。

- E4：每 SM 的 ord=1、3 在 600 µs 退出（两个洞 + 15–20 KB 尾），然后提交 B(32 KB)；
- E4b：只让 ord=2 退出（单洞，避开"两个洞是否相邻"的混淆），然后提交 D(24 KB)。

```
E4  sms_with_5_blocks=20/20  long_end_min=1400.8us
E4  B_start_first=1412.1us  submit_to_start=5.1us    verdict=NOT_BLOCKED
E4b early_ends=20  long_end_min=1400.8us
E4b free_total=31744B（尾 15360 + 洞 16384） request=24576B
E4b D_start_first=602.1us  submit_to_start=23.6us     verdict=NOT_BLOCKED
```

判据改为 **提交→启动延迟**：`stamp` kernel 与目标 kernel 同 stream 入队，两者都是 `%globaltimer`。这一步是必须的——host 侧 `sleep_for(700µs)` 实测会抖到 1.4 ms（E4 那一轮 `B_start_first=1412 µs` 就是抖动，而 `submit_to_start=5.1 µs` 才是真值）。

解读与边界：

- 按"放置顺序 = 到达顺序"推，单洞 16 KB + 尾 15 KB 互不相邻，24 KB 请求本应被卡到 1400 µs；实测 23.6 µs 就进入。
- 这说明二者之一：**(a)** 分配器会合并空闲块或搬移；**(b)** 放置顺序不等于到达顺序，洞恰好与尾相邻。
- 无地址观测无法区分 (a)/(b)。因此 E4b 的 `NOT_BLOCKED` 只证明"总空闲够时请求能被满足"，不证明"用了合并/搬移"。

至此 E0–E4b 的全部构型都没有出现"总空闲 ≥ 请求、却始终无法满足"的情况。

### 结论 4：物理放置不可观测（尝试过，失败；失败本身是结论）

曾尝试用 `__cvta_generic_to_shared(&smem[0])` 记录每个 CTA 的 SMEM 偏移，以终结 (a)/(b) 的歧义。实测：

```
E4  off_values_per_sm=0/20  sample_off=+16  ⇒ 全 SM 同值
E4  B_first smid=0  off=+0
E4b D_first smid=12 off=+0
```

同一 SM 上 5 个 CTA 全报 `+16`（= 静态 smem 之后 dynamic 基址）；无静态 smem 的 `probe` 全报 `+0`。即该地址是 **CTA 相对**的，硬件访存时才叠加该 CTA 的 SMEM 基址。PTX 也不提供物理基址寄存器。

⇒ "谁占 `[16K,32K)`" 在软件侧没有任何可读接口；E4b 的 (a) 合并/搬移 与 (b) 放置顺序≠到达序 不可区分，这是接口层硬边界，不是实验设计缺陷。

**必须记住的教训**：不能用"CUDA 不暴露地址"当挡箭牌，也不要反过来假设"5 行代码就能观测"——两个方向都必须先跑一次再说。这次是先断言可观测，跑完才发现不可观测。

### 边界（不得省略）

1. 观测不到洞的**地址**：B 也可能落在 C 之上连续的尾部区间，因此"REUSE"证明的是"B 能进"，不是"低位洞被就地复用"。
2. A/C 的实际放置顺序无法验证；若 C 恰好在低位，则 A 的释放天然形成连续尾部，本实验对该排列不构成挑战。
3. 单卡 RTX 3050 Ti（CC 8.6，100 KB/SM），结论不外推到其他架构。

## C5 偏离（用户裁定，2026-11-20）

C5 R1 要求所有 VERIFY 以 `docker run` 起手。本 Topic 经用户裁定豁免，理由：

1. 本探针是**一次性实验**，不进入交付镜像、不被其他 Topic 消费，不构成 L2 依赖链的一部分。
2. 被测对象是硬件/runtime 行为，容器不改变数值——同一驱动、同一张卡、同一 `sm_86` 目标，编译产物一致；容器只提供可复现性，不提供正确性。
3. 代价不成比例：`nvidia/cuda:13.0.1-devel-ubuntu24.04` 约 6 GB，拉取 13 分钟未完成。

因此结论数据来自宿主 `nvcc -arch=sm_86`，`run.sh` 保留供他人复现（本地有 devel 镜像时可一键跑）。

## 遗留

- E4（更强的合并测试：两个相邻 16 KB block 同时释放后申请 32 KB）未做，留给后续 PR。

本 Topic 完成，待回写甘特图。
