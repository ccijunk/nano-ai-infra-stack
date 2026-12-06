# issue #33 · SMEM 空闲分配探针（DESIGN）

状态：**draft（PR 开启实验）**｜线：root｜载体：`demos/smem_block_hole/`
关联：issue #33

## 1. what / why

**要回答的问题**：同一 SM 上，来自不同 kernel、不同 SMEM 尺寸的 block 交错申请/释放，是否会留下无法被后续 block 复用的中间空洞，使实际驻留 block 数低于 `floor(容量 / 尺寸)`？

**为什么值得问**：MaaS 里多引擎/多实例共卡时，SMEM 是决定并发度的第一资源。若分配器存在不可复用空洞，则"按容量算出的并发度"在长时间运行、多尺寸负载下不可达，静态容量规划会系统性高估。目前**公开文档没有任何一处描述 SMEM 的空闲块管理算法**（CUDA Programming Guide / Runtime API / PTX ISA / CUTLASS 均无），这条结论只能靠实测。

**不在本 issue 范围内**：分配算法逆向（位图 / 首次适配 / buddy）。时间戳观测不到洞的地址，本实验只给行为层结论。

## 2. 已知公开事实（作为对照基线，非本次待测项）

| 事实 | 来源 |
|---|---|
| 分配单元 128 B（sm_2x / sm_8x）、256 B（sm_3x / 5x / 6x / 7x） | PTX `%total_smem_size` 语义：返回值为分配单元整数倍 |
| 占用计算只做 `n × size ≤ 容量` 的除法 | `cudaOccupancyMaxActiveBlocksPerMultiprocessor`、`cudaOccupancyAvailableDynamicSMemPerBlock` 的签名与语义 |
| CUTLASS 的 "fragmentation" 指 kernel 内多 buffer 的编译期偏移 | CUTLASS TS Allocators：`SmemAllocator.compute_layout()` |

## 3. 待证伪命题

> **P**：存在一种可观测的调度序列，使某 SM 上空闲 SMEM 总量 ≥ 某 block 的请求量，但该 block 在 ≥ T 内无法启动，且不能由 `floor(容量 / 尺寸)` 的上界解释。

- `T = 50 µs`（远大于 block 派发开销；E1 会实测噪声底，若噪声更大则按实测放大）
- 否证方式：整个时间线中找不到满足上述条件的窗口 → **P 被证伪**

## 4. 接口

### 4.1 探针 kernel（`probe.cu`）

```cuda
// 每个 block：启动写一条记录、自旋、退出写一条记录
__global__ void probe(Rec* rec, unsigned int* slot,
                      int kid,                 // 0=A(64KB) 1=B(32KB) 2=C(16KB)
                      unsigned long long spin_ns,     // 基础驻留时长
                      unsigned int stagger_ns);       // 按 blockIdx 错峰退出的步长
```

- `Rec { u64 t; u32 smid; u32 kid_phase; }`：`kid_phase` 低 16 位 = kid，bit16 = phase（0 启动 / 1 退出）
- 记录槽位由 `atomicAdd(slot, 1)` 分配，环形缓冲容量由 host 按 `grid × 2` 预留
- 动态 SMEM 尺寸由 launch 第三参数给出；kernel 内 touch 一个字节以确认分配生效

### 4.2 host 侧分析（同一文件 `main`）

| 函数 | 职责 |
|---|---|
| `occ_table()` | E0：对 64 / 32 / 16 KB 各求 `N_max` 与 `AvailSMem`，打印为 `VERIFY_JSON` |
| `run_e1()` | 单尺寸基线，返回每 SM 驻留数时间线 |
| `run_e2()` | 双 stream 交错（A 64 KB + B 32 KB），错峰退出 |
| E3（`main` 内联） | 决定性实验：A(64 KB, 600 µs) + C(16 KB, 1400 µs) 同时驻留 → A 先退出 → 700 µs 提交 B(32 KB)；B 在 C 仍驻留时进入即 `REUSE`，否则 `NO_REUSE` |
| `timeline()` | 把 `Rec[]` 转成每 SM 的 `(t, Δblocks, Δbytes)` 事件流，按 1 µs 采样出 `used_bytes(t)` |
| `verdict()` | Q1/Q2 判定，输出 CSV + 结论行 |

## 5. 验证标准（每项机器可判）

- **V1（E0）**：三个 `N_max` 打印且 `VERIFY_JSON` 可解析
- **V2（E1）**：每 SM 驻留数在非过渡帧中 100% 等于 `N_max(A)`；过渡帧数单独计数
- **V3（E2）**：导出 `timeline.csv`（`smid,t_us,used_bytes,free_bytes,pending`）
- **V4（Q2）**：`verdict()` 输出 `Q2=HIT|MISS`，`HIT` 时附窗口起止与当时 `free_bytes`
- **V5（结论）**：无论 HIT/MISS，结论段必须包含第 7 节的三条局限性
- **V6（E3）**：打印 `E3 verdict=REUSE|NO_REUSE`，并给出 `B_start_first`、`C_end_last` 作为判据；`NO_REUSE` 必须同时满足 `B_start_first ≥ C_end_first`

## 6. 运行方式（C5 · LV1）

```bash
# 宿主编排，容器内编译执行；镜像 tag 与 C4 base 同源（devel 变体提供 nvcc）
docker run --rm --gpus all \
  -v "$PWD":/w -w /w \
  nvidia/cuda:13.0.1-devel-ubuntu24.04 \
  bash -lc 'nvcc -O3 -arch=native probe.cu -o probe && ./probe'
```

- 不满足 C5 的替代路径：宿主直接 `nvcc` 只允许用于**语法自检**，结论数据必须来自上面的 `docker run`
  例外：本 Topic 为一次性实验，C5 偏离经用户裁定记录于 `impl-record/root/029_smem_block_hole.md`，结论数据采用宿主 `nvcc -arch=sm_86`
- 输出目录 `demos/smem_block_hole/out/` 已在 `.gitignore`（CSV 不入库，结论摘录进 impl-record）

## 7. 局限性（必须原样写进结论）

1. 时间戳只能观测**驻留数**，观测不到洞的**地址**；结论是行为层"能否复用"，不是实现层"用什么算法"。
2. 跨 kernel 是否真的同 SM 共存，靠 `%smid` + event 依赖显式确认，不能假设。
3. `%globaltimer` 分辨率与派发开销构成噪声底，`T` 必须大于 E1 实测的噪声底。

## 8. 源码映射（production mapping）

| 本实验概念 | 生产参照（公开上游） |
|---|---|
| 动态 SMEM 请求量即 launch 第三参数 | `sglang/python/sglang/kernels/aot/csrc/elementwise/deepseek_v4_topk.cu:287-294`（`cudaFuncSetAttribute` + `cudaFuncAttributeMaxDynamicSharedMemorySize`） |
| 单 block 可用 SMEM 上界 | `vllm/vllm/utils/mem_utils.py:39`（`get_max_shared_memory_per_block_device_attribute`） |
| 物理上限 `shared_memory_per_block_optin` | `vllm/vllm/v1/attention/backends/flex_attention.py:1461-1462` |
| 多尺寸 kernel 共卡 | T5 多引擎共部署（`nano-aibrix` 引擎池） |

- 宿主进程：全部映射对象都是 **Python 侧推理引擎进程**（vLLM / SGLang worker），由其在拉起 kernel 前设置动态 SMEM 上限。
- 语言选择：探针用 CUDA C++——被测对象是 hardware/runtime 行为，Python 侧无法观测 `%smid` / `%globaltimer`。
- 降级声明：本实验只观测"能否共存/能否复用"，**不对上游任何模块做修改**，也不声称上游存在 bug。

## 9. 交付物

- 本文件（DESIGN）
- `demos/smem_block_hole/probe.cu`（探针 + 分析）
- `demos/smem_block_hole/run.sh`（LV1 入口）
- 执行后：`impl-record/root/{n}_smem_block_hole.md`（只记决策与意外 + 原始数据摘录）
