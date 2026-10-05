# C4 · 镜像契约（image stack）

状态：**root 线冻结（2026-10-03）**｜执行者：全部线（各写自己的 L2 组件镜像）｜载体：`docker/Dockerfile.base` + 各组件 Dockerfile
定位：C1/C2/C3 是**代码间**契约（权重文件 / HTTP 协议 / Python 接口），冻结即形成串行根；C4 是**构建与交付**契约（base、tag、上下文、依赖 pin），不联网任何代码，因此**不构成串行边**。任何线在自己 DESIGN 里读 C4、写自己的 L2 Dockerfile；只有改 C4 本身才走 root 线。

## 1. 分层与规则

| 层 | 内容 | 变更频率 | 载体 |
|---|---|---|---|
| L0 | NVIDIA CUDA 官方镜像（runtime / devel） | 月 | 上游（不落盘） |
| L1 | 共享 python 基座（`docker/Dockerfile.base`） | 季 | `docker/`（root 线） |
| L2 | 组件镜像（代码 COPY + 包安装） | 每次改动 | 各组件目录（各线） |

- **R1 按变更频率分层**：代码改动只重建 L2（~1 min）；L1 只在 pin 变更时重建（layer cache 兜住）。
- **R2 base 共享判据** = 三元组 **(CUDA runtime, torch, python) 全兼容** 才共享；不兼容才裂 base，裂 base 的成本 = 多一次 torch 下载（一次性）。
- **R3 需要 nvcc 的东西走多阶段**：`devel` 阶段构建 → 产出 wheel → 复制进 runtime 层；runtime 层不装编译器。
- **R4 构建上下文**：L2 组件镜像恒为 **stack 根**（path dependency 要求 `nano-model` 与组件同上下文；根 `.dockerignore` 统一裁剪）。**L1 基座例外**——上下文 = `docker/`（只吃 `wheels/`），避免 612 MB 轮子拖慢各线的 L2 构建。
- **R5 交付**：本地 `docker build` + `minikube -p nano-stack image load <tag>`，**无 registry**。
- **R6 镜像自证**：每个镜像带一条可执行的 import/前向自检（§6），CI/人工凭它判绿。
- **R7 归属**：共享基座不归任何组件线。`docker/` 是 root 线写域，其余线只读。

## 2. 版本裁决（pins）

| 项 | 值 | 依据 |
|---|---|---|
| CUDA base | `nvcr.io/nvidia/cuda:13.0.1-base-ubuntu24.04` | `-base` 已足够：pip 版 torch 自带 `nvidia-*` cu13 运行时库，L1 不需要 nvcc；宿主驱动 615.71.09 支持 CUDA 13.x |
| python | 3.12 | 四组件交集（T3 要求 <3.13） |
| **torch** | **`2.9.1+cu130`**（`--index-url` SJTU pytorch-wheels/cu130 + `--extra-index-url` TUNA） | 交集：T1 ≥2.5 / T3 ≥2.4 / **T4 <2.10**；且命中 flash-attn 预编译 wheel |
| flash-attn（T3） | `2.8.3.post1+cu.13.0.torch.2.9` | 预编译 wheel 存在（Astral cu130 index）→ **零编译** |
| transformers | `>=4.56.0,<=4.57.3` | T3 ≥4.51 ∩ T4 4.56–4.57.3 |
| triton | 随 torch | torch 依赖自动带入（T3 `triton>=3.0`） |
| 通用 pip 源 | `https://pypi.tuna.tsinghua.edu.cn/simple` | 容器内实测 8.94 MB/s（§2.1 选源记录） |
| torch 轮子源 | `https://mirror.sjtu.edu.cn/pytorch-wheels/cu130/`（PEP 503 索引） | 容器内 9.77 MB/s；含 `torch-2.9.1+cu130` |
| Go 工具链 | go 指令 `1.25.0`，构建镜像 `golang:1.27-bookworm`（决策，root/025：aibrix 的 `go 1.22.5` pin 只继承构建**形态**，不继承版本——1.22 已 EOL 且依赖修复被 go 指令墙挡死；1.27 在支持窗口内）；**不提交 vendor/**（aibrix 同样不提交——生产锚点反向，root/023）；依赖 pin = go.sum（模块缓存按 hash 对内容寻址）；构建期 `GOPROXY=https://goproxy.cn,direct` 兜底；**构建降噪**（root/024）：go.mod/go.sum 先拷、`go mod download` 单独成层——源码改动命中层缓存不重下（生产锚点 = aibrix `Dockerfile` L7-12 原注释）；BuildKit cache mount 可选（aibrix 未用） | 平台线转 Go（root/022/023）：静态二进制 + distroless 对齐 aibrix 构建形态；版本现代化（root/025） |

**反例记录（为什么不是 torch 2.14.1）**：① 违反 T4 的 `torch<2.10.0`；② **不存在** torch 2.14 的 flash-attn 预编译 wheel（cu130 index 只覆盖 torch 2.9 / 2.12；cu129/cu128 只覆盖 2.8 / 2.9）→ 只能源码编译 96 个 `.cu`，在笔记本上不可接受。torch 2.12 虽也有 wheel，但同样违反 T4 pin。故 **2.9.1 是唯一同时满足四组件且有 FA2 预编译 wheel 的点**。

### 2.1 选源记录（2026-10-03，随首次构建实测修正）

- PyPI 上的 `torch 2.9.1` 是 **cu12.8 构建**（`requires_dist` 为 `nvidia-*-cu12==12.8.x`）→ 与 Astral **cu130** 的 flash-attn 轮子不匹配，**必须显式取 `2.9.1+cu130`**（本地版本号）。
- **宿主 curl ≠ 容器内实际速度**：Aliyun PyPI / pytorch-wheels 在宿主上 3.7–9.3 MB/s，但**容器内只有 0.08 MB/s**（约 1/100）。镜像构建全在容器里发生，故**选源必须按容器内实测**。
- 官方源不可用：`download-r2.pytorch.org` 0.2 MB/s（612 MB 轮子 ≈ 50 min）；`pypi.nvidia.com` 直接 `ReadTimeout`（首次构建即因此失败）。
- 最终选源：**torch → SJTU `pytorch-wheels/cu130`**（9.77 MB/s，PEP 503 索引可直接作 `--index-url`）；**其余依赖 → TUNA PyPI**（8.94 MB/s，含全部 `nvidia-*-cu13`；SJTU 的 cu130 索引缺 `nvidia-cublas-cu13`，故需 `--extra-index-url` 兜底）。
- 其他镜像：TUNA / USTC / BFSU / NJU 均**未镜像** `pytorch-wheels/cu130`（404）；Aliyun 有但容器内被限速。

## 3. 镜像清单

| tag | FROM | 附加内容 | 线 |
|---|---|---|---|
| `nano-stack/base:torch-cu13-py312` | cuda 13.0.1-base | py3.12 · torch 2.9.1(cu130) · safetensors · numpy · hatchling · pytest（C5 裁决③） | root |
| `nano-stack/base:py312-slim` | `python:3.12-slim` | —（无 CUDA；已落盘 2026-10-04，root/018） | root |
| `nano-stack/train:t2` | torch base | `nano-model` + `nano-deepspeed`（`--no-deps --no-build-isolation` 装 path dep） | train |
| `nano-stack/engine:vllm` | torch base | flash-attn（§4）· transformers 4.56–4.57.3 · xxhash · nano-vllm | engine |
| `nano-stack/engine:sglang` | torch base（或 devel 变体，见 §5） | flashinfer-python · sgl-kernel · apache-tvm-ffi · quack-kernels · fastapi · uvicorn · pyzmq · modelscope · accelerate · msgpack · prompt_toolkit · openai | engine |
| `nano-stack/gateway:t5` | 多阶段：`golang:1.27-bookworm` 构建（root/025）→ `gcr.io/distroless/static:nonroot` | `CGO_ENABLED=0 go build`（对齐 aibrix `Dockerfile` L24/28）；`cmd/gateway` 静态二进制 | platform |
| `nano-stack/autoscaler:t5` | 同 gateway（同一 Go module，`cmd/autoscaler`） | 分期 3 落地：client-go informer daemon | platform |
| `nano-stack/mock-engine:t5` | py312-slim | `nano_aibrix.mock_engine`（Python，宿主锁定：vllm 进程替身） | platform |
| `nano-stack/loadgen:t6` | py312-slim | httpx | platform |
| `nano-stack/verify:gpu` | torch base | `deploy/cluster/verify-image/verify.py`（T0b 自检，已消除 cu126/py3.10 漂移） | root |

**既批例外废止（v1.3，root/022）**：mock engine 原复用 `gateway:t5` 镜像换 command——gateway 转 Go 静态二进制后该载体消失，mock-engine 获独立镜像行。C7 §5 的例外清单随之收敛为空。

## 4. FlashAttention 获取策略（三层）

1. **默认（零编译）**：预编译 wheel，Astral cu130 index + 精确 pin + `--no-deps`（依赖单独从 Aliyun 装，防跨源解析把 sdist 拉进来）：

   ```dockerfile
   ARG TORCH_INDEX=https://download.pytorch.org/whl/cu130
   ARG ASTRAL_CU130=https://wheels.astral.sh/simple/cu130/
   RUN pip3 install --break-system-packages --index-url ${PIP_INDEX} einops
   RUN pip3 install --break-system-packages --no-deps --index-url ${ASTRAL_CU130} flash-attn==2.8.3.post1
   ```

2. **兜底（源码编译）**：R3 多阶段 —— `devel` 阶段 `FLASH_ATTN_CUDA_ARCHS=80;86`（砍掉 90/100/110/120 缩短构建）+ `MAX_JOBS` 限内存，产出 wheel 复制进 runtime。仅当 ① 的 wheel 与实机不兼容时启用。

3. **不采纳**：把 nano-vllm [attention.py](file:///home/laeq/code/harness/training-ai-infra/nano-ai-infra-stack/nano-vllm/nanovllm/layers/attention.py#L6) 的顶层 `from flash_attn import ...` 改成 SDPA。会丢掉分页 KV kernel 且属无必要的 fork 偏离。SDPA 仅作为 T1e 自实现路径的对照存在。

**SM86 可用性锚点**：FA2 支持 compute capability ≥8.0；其默认 gencode 表 `80;90;100;110;120` 不含 `sm_86`，但**同 major 的 `sm_80` cubin 可直接在 `sm_86` 上运行**（minor-version binary compatibility）→ 预编译 wheel 开箱可用于 RTX 3050 Ti。

## 5. 已知风险与探测项

| # | 风险 | 处置 |
|---|---|---|
| 1 | `sgl_kernel.flash_attn` 是 **FA3 移植**（Hopper 为主）。官方称 sm80/sm86 可自编译，但 **release wheel 是否含 sm86 cubin 未验证** | T4 探测：优先 `--attention-backend fi`（flashinfer 的 `fa2` 路径，SM86 有支持）；`fa` 后端 = 实验分支，不阻塞 T4 主路径 |
| 2 | flashinfer 若走 JIT 需要运行期 nvcc | 二选一（T4 DESIGN 决定）：装 `flashinfer-cubin`（预编译，py3-none-any）免 JIT；或由 engine 线在 `docker/` 提 devel 变体（root 线落盘） |
| 3 | 4 GB 显存 | 镜像无关；T3/T4 以 T1a nano 维度（hidden 256 / 8 层量级）运行为准，不载入真实大模型 |
| 4 | L1 未构建前 L2 无法构建 | 依赖序：root 线先落 `nano-stack/base:*`，各线再建 L2 |

## 6. 自检入口（镜像自证）

| 镜像 | 自检 |
|---|---|
| `base:torch-cu13-py312` | `docker run --rm <tag> python3 -c "import torch;print(torch.__version__, torch.version.cuda)"` → `2.9.1+cu130 13.0` |
| `base:py312-slim` | `docker run --rm <tag> python3 -c "import sys; assert sys.version_info[:2]==(3,12); print('slim ok', sys.version.split()[0])"` → `slim ok 3.12.15`（root/018） |
| `verify:gpu` | pod 内输出 `VERIFY_JSON{...cuda_available:true...}`（T0b 既有判据） |
| `engine:vllm` | `python3 -c "import flash_attn; from nanovllm import LLM"` |
| `engine:sglang` | `python3 -c "import minisgl, flashinfer, sgl_kernel"` + 起 `--attention-backend fi` 做一次 1-token 生成 |
| `train:t2` | `torchrun --version` + 单进程 1 step 冒烟 |
| `gateway:t5` / `autoscaler:t5` | `docker run --rm <tag> --version`（main.go 实现 `-version` flag，打印版本退出） |
| `mock-engine:t5` | `docker run --rm <tag> python3 -c "import nano_aibrix.mock_engine; print('mock ok')"` |

## 7. 变更流程

改 C4（base pin / tag / 上下文 / 分层规则）= root 线 Topic：走四步（DESIGN→IMPLEMENT→VERIFY→RECORD），升版本号，通知全部线消费者。各线只能在**自己的 L2 Dockerfile** 内加层，不得改 L1。

| 版本 | 日期 | 变更 |
|---|---|---|
| 1 | 2026-10-03 | 初版：单 base torch 2.9.1+cu130 统一四组件；base 归属迁至 `docker/`；FA 三层策略 |
| 1.1 | 2026-10-04 | base 加 `pytest`（C5 裁决③：高频依赖进 base，挂载即测）；R4 澄清 L1 构建上下文 = `docker/`（L2 仍为 stack 根） |
| 1.2 | 2026-10-04 | slim base 落盘（root/018）：§3 状态更新 + §6 自检行；无 pin 变更 |
| 1.3 | 2026-10-05 | 平台线转 Go（root/022）：gateway/autoscaler = 静态多阶段 + distroless（§2 Go 工具链 pin）；mock-engine 独立镜像行，废止复用 gateway 例外；§6 Go 镜像自检行 |
| 1.4 | 2026-10-05 | §2 Go 行勘误（root/023）：撤销 vendor/ 入库——aibrix 不提交 vendor（生产锚点反向）；pin = go.sum + 模块缓存单例（`.cache/go-mod`，C5 v2.3） |
| 1.5 | 2026-10-05 | §2 Go 行追加构建降噪规则（root/024）：go.mod/go.sum 先拷 + `go mod download` 单独成层（层缓存）；BuildKit cache mount 标注可选 |
| 1.6 | 2026-10-05 | §2/§3 Go 版本现代化（root/025）：go 指令 1.22→1.25，构建镜像 golang:1.22→1.27-bookworm——aibrix 版本 pin 不属于形态保真继承范围（1.22 EOL + 依赖修复被 go 指令墙挡死）；govulncheck 全层级归零 |
