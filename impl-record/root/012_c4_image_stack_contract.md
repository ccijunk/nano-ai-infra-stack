# 012 · C4 镜像契约：单 base `torch 2.9.1+cu130` + base 归属迁移

日期：2026-10-03
线：root（记录 012）｜线：train 的 t2b_delivery 交付标准 1 由本记录满足

## 背景

用户：「i think you should plan the dockerfile, base image, the python dependency, flash attention, you should consisder how to plan it」。

上一轮我给出的 FlashAttention 三选项措辞有误——把「避开 `flash-attn` 包编译」写成了「放弃 FA2」，被用户反问 "why, there should be FA2" 与 "what is sgl_kernel"。本记录先纠错（FA2 在 SM86 可用），再落契约。

## 事实探测（命令与结果，2026-10-03）

1. **flash-attn 预编译 wheel 覆盖**（Astral GPU index）：
   `curl -s https://wheels.astral.sh/simple/cu130/flash-attn/`
   → cu130 覆盖 **torch 2.9 / 2.12**；cu129、cu128 覆盖 torch 2.8 / 2.9。**torch 2.14 无任何预编译 wheel**。
2. **torch cu130 可用次版本**：2.9 / 2.10 / 2.11 / 2.12 / 2.13 / 2.14（cp312 x86_64），2.9.0 与 2.9.1 均在。
3. `sgl-kernel` 0.3.21 = 单个 `cp310-abi3-manylinux2014_x86_64` wheel（运行时按架构动态加载 .so，不再按 cuXXX 分）；`flashinfer-python` 0.7.0.post1 = `py3-none-any`（另有独立 `flashinfer-cubin` 0.6.13）。→ 旧的双 ABI pin 痛点大部分消失。
4. **本地镜像现状**：只有 `nano-stack/verify:gpu`（6.92 GB，cu126/py3.10 源）；`nano-stack/base:*` **尚未构建**——t2b_delivery.md 中那条是验证标准，不是既成事实。故此刻改 pin 零返工。
5. 组件依赖交集：T1 `torch>=2.5`、T3 `torch>=2.4`、T4 `torch<2.10.0`；transformers T3 `>=4.51` ∩ T4 `4.56–4.57.3`。

## 决策

| # | 决策 | 理由 |
|---|---|---|
| D1 | torch = **2.9.1（`download.pytorch.org/whl/cu130`）**，单 base 统一四组件 | 唯一同时满足 T1/T3/T4 三者 torch 约束**且**命中 FA2 预编译 wheel 的点。反例：2.14.1 违反 T4 pin 且无 wheel（须源码编译 96 个 `.cu`）；2.12 有 wheel 但同样违反 T4 pin |
| D2 | base 归属 `nano-deepspeed/Dockerfile.base` → **`docker/Dockerfile.base`** | 原位置让 engine 线的镜像构建依赖 train 线的私有文件（跨线耦合，违反一线一 agent 并行协议）。C4 确立 `docker/` 为 root 线写域、其余线只读 |
| D3 | FA 三层策略：① Astral cu130 预编译 wheel（默认，零编译，`--no-deps` 防跨源解析拉 sdist）② 多阶段 devel 源码编译兜底（`FLASH_ATTN_CUDA_ARCHS=80;86` 砍掉 90/100/110/120）③ **不采纳**改 nano-vllm 顶层 `from flash_attn import`——会丢分页 KV kernel | nano-vllm `attention.py:6` 是顶层硬 import，故 T3 必须装包；但不必编译 |
| D4 | SM86 可用性判据 | FA2 支持 CC≥8.0；默认 gencode `80;90;100;110;120` 虽无 `sm_86`，但**同 major 的 `sm_80` cubin 可直接在 `sm_86` 上运行**（minor-version binary compatibility） |
| D5 | T4 的 `sgl_kernel.flash_attn`（FA3 移植）在 SM86 未验证 → 主路径 `--attention-backend fi`（flashinfer 的 `fa2` 路径），`fa` 列实验分支 | 官方称 FA3 可自编译到 sm80/sm86/sm89/sm90a，但 release wheel 是否含 sm86 cubin 无证据 |

## 产物

- `docker/Dockerfile.base`（新，L1 共享基座）
- `doc/contracts/image_stack.md`（C4 初版：分层规则 R1–R7、版本裁决表、镜像清单、FA 策略、风险项、自检入口、变更流程）
- `deploy/cluster/verify-image/Dockerfile`（改 `FROM nano-stack/base:torch-cu13-py312`，消 cu126/py3.10 漂移；构建上下文同步改为 stack 根）
- `nano-deepspeed/Dockerfile`（改头注释指向新 base 路径；该 fork 内文件当前尚未提交，无 git 历史变更）
- 删除 `nano-deepspeed/Dockerfile.base`
- `PLAN.md`（状态行 / 串行边说明「C4 不构成串行边」/ 甘特图 C4 项 / 目录结构加 `docker/` / T1a bullet 注明 C4 归属）

## 意外

1. **首次构建失败**：`pip3 install --index-url …/whl/cu130 torch==2.9.1` 途中
   `ReadTimeoutError: HTTPSConnectionPool(host='pypi.nvidia.com', port=443): Read timed out.`
2. **哨兵被管道吞掉**（上一轮记录的教训需要修正）：`docker build … | tail -5 && echo BUILD_OK`
   里 `$?` 取的是 `tail` 的退出码，docker 失败仍打印 `BUILD_OK` —— 「尾部哨兵」防不住这件事。
   正解 = `set -o pipefail`。
3. **轮子源逐项测速（2026-10-03）**：宿主 curl 与 **容器内**差异巨大，而镜像构建全在容器内发生 → **选源必须按容器内实测**。

   | 源 | 宿主 curl | **容器内** | 结论 |
   |---|---|---|---|
   | `download-r2.pytorch.org/whl/cu130` | 0.2 MB/s | — | 612 MB 轮子 ≈ 50 min，弃 |
   | `pypi.nvidia.com`（nvidia-* 重定向目标） | ReadTimeout | — | 弃 |
   | `files.pythonhosted.org` | 0.5 MB/s | — | 弃 |
   | `mirrors.aliyun.com`（PyPI 与 pytorch-wheels） | 3.7–9.3 MB/s | **0.08 MB/s** | 容器内被限速 ~1/100，弃 |
   | `mirror.sjtu.edu.cn/pytorch-wheels/cu130` | — | **9.77 MB/s** | **采用**：torch 轮子（PEP 503 索引） |
   | `pypi.tuna.tsinghua.edu.cn/simple` | 12.4 MB/s | **8.94 MB/s** | **采用**：其余依赖（含 `nvidia-*-cu13`） |
   | TUNA / USTC / BFSU / NJU 的 `pytorch-wheels/cu130` | 404 | — | 未镜像 cu130 |
   | `mirror.sjtu.edu.cn/pytorch-wheels/cu130` 的 `nvidia-cublas-cu13` | 404 | — | SJTU 索引不全 → 需 `--extra-index-url` TUNA 兜底 |

   → 修：`--index-url SJTU cu130 --extra-index-url TUNA --retries 10 --timeout 180`，精确 pin `torch==2.9.1+cu130`。

4. **PyPI 的 torch 2.9.1 是 cu12.8 构建**（`requires_dist` 为 `nvidia-*-cu12==12.8.x`，实测查询）——
   故不能从通用 PyPI 装 torch 再配 cu130 的 flash-attn 轮子，必须显式取 `+cu130` 本地版本号轮子。这是 D1 的隐含前提，已写入 C4 §2.1。

## 验证

- [x] `nano-stack/base:torch-cu13-py312` 构建成功，自检输出 `2.9.1+cu130` / CUDA `13.0`（2026-10-04 实测；另证 pytest 9.1.1、`--gpus all` 下 cuda_available=true）
- [x] `nano-stack/verify:gpu` 重建到统一 base，minikube 复验 GPU 可用（2026-10-04，root/016：6.92→5.89 GB，双 pod `VERIFY_JSON` 全绿）

## 边界（非目标）

- 不改 T1/T3/T4 的代码与依赖清单；T4 是否需要 devel 变体（flashinfer JIT 需 nvcc）留待 T4 DESIGN 决定。
- 本记录不动其他线的未提交产物（train 线的 train/001 记录、`deploy/cluster/train/`、`.dockerignore` 等）。
