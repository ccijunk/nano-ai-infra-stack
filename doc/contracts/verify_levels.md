# C5 · 验证契约（verify levels）

状态：**v2.4 · root 线冻结（2026-10-05）**｜执行者：全部线｜载体：本文件 + 各组件 `tests/` + 各线 `deploy/<component>/`
定位：C1/C2/C3 管**代码间**对接，C4 管**镜像怎么建**，C5 管**"改完代码怎么证明它对"**。与 C4 同类——流程与工具约定，不联网任何代码，**不构成串行边**：各线读完本文件即可自行验证。
裁决史：v1 在 review 中删除；本版按裁决 ①③④ 重写，v2.1 补裁决 ⑥（LV2 dataset 定案）（记录：`doc/topics/c5_verify_contract.md` §7）。

## 0. 第一原则：大依赖单例共享（裁决 ④）

不是"宿主零依赖"——宿主环境是宿主的自由，本契约不关心宿主装了什么。
真正约束的是 GB 级 artifact（CUDA、torch、flash-attn、dataset）：**全栈一份拷贝，机制共享，禁止复制**。

| artifact | 单例存放点 | 共享机制 | 禁止的反模式 |
|---|---|---|---|
| NVIDIA driver | 宿主唯一一份 | CDI 运行时注入（T0b） | 镜像里装 driver |
| CUDA runtime + torch 2.9.1 | base 镜像 L1（C4 §3） | L2 `FROM base` 分层 | 组件镜像各自 `pip install torch` |
| flash-attn | T3 的 L2（唯一消费者） | wheel 缓存 `docker/wheels/` 复用于重建 | 进 base（T4 用 flashinfer，共享零收益） |
| dataset / HF assets | **LV1**：stack 根 `.cache/`（gitignore）；**LV2**：集群 PVC（loader Job 填充，裁决⑥） | LV1 `-v` 挂载进容器（§3）；LV2 loader Job 写 / 消费 pod 只读挂 | 各镜像 COPY 数据；每次测试/Job 重复下载；入 git |
| torch 轮子（构建期） | `docker/wheels/`（gitignore） | COPY 进 base | 各线自建轮子缓存 |

**反例教材**：`nano-stack/verify:gpu` 6.92 GB 自带 torch cu126——没走 base 的一次复制事故（已重建到 base，root/016，现 5.89 GB）。若五条线各自装 torch ≈ 5 × 6 GB；走 base 分层 = 5.87 GB × 1，L2 层只有 KB–MB 级。

## 1. R1 验证只发生在容器/集群

- **所有 VERIFY 命令必须以 `docker run` 或 `minikube` 开头**（机器可查：grep 各线 DESIGN 的 VERIFY 段落）。
- 宿主 python 只跑**纯标准库**辅助脚本：解析 `VERIFY_JSON`、拼命令、数学对照。
- 宿主环境**无关化而非禁止**：不要求宿主 `import torch` 失败，也不禁止——验证命令引用的是**镜像 tag + 挂载**，从不引用宿主解释器。

## 2. R2 两级验证（逐级加权）

| 级 | 做什么 | 镜像 | 耗时 | 何时跑 |
|---|---|---|---|---|
| **LV1-a** | 纯代码单元/功能测试 | `nano-stack/base:torch-cu13-py312`（**pytest 已内置**，裁决 ③——挂载即测零安装） | 秒 | 每次改动 |
| **LV1-b** | 需组件依赖的测试（T2 deepspeed pin、T3 flash-attn、T4 sgl_kernel、T5 fastapi） | 该组件 L2 镜像（C4 §3），**仍挂载工作树** | 秒 | 组件改动 |
| **LV2** | 集成/端到端 | build L2 → `minikube image load` → 集群内 Job 断言 | 分钟 | 交付形态、跨组件链路 |

- **禁止跳级**：不得跳过 LV1 直接跑 LV2；例外仅当问题只能在集群复现，且记录里写明理由。
- **Go 组件 LV1-a**（v2.3 勘误，root/023）：镜像 `golang:1.22-bookworm` + **模块缓存单例挂载** `.cache/go-mod → /go/pkg/mod`（HF `.cache/` 同款模式：宿主单例、gitignore、容器内预取一次、之后 `--network none` 可跑）；依赖 pin = go.sum（缓存按 hash 对内容寻址），**不提交 vendor/**（aibrix 不提交——生产锚点反向）。退出码 + `ok/FAIL` 行满足 R4。同一 Go module 的 Python 测试替身（mock engine）仍走 pytest 行。

## 3. R3 挂载运行的规范形式

挂载工作树 + `PYTHONPATH` 指向挂载树，使 **live 代码压过镜像里 build 时烘进去的那份**——否则测的是旧代码，验证无效。

```bash
# LV1-a：纯代码，断网 + 缓存单例挂载（裁决 ①）
docker run --rm --network none \
  -v "$PWD":/w -w /w -e PYTHONPATH=/w/src \
  -v "$PWD/.cache":/opt/cache -e HF_HOME=/opt/cache/hf \
  nano-stack/base:torch-cu13-py312 python3 -m pytest <组件>/tests -q

# LV1-a 预取（联网一次，同 HF .cache/ 预取形态；fresh clone / go.sum 变更后重跑）
docker run --rm -v "$PWD":/w -w /w/nano-aibrix \
  -v "$PWD/.cache/go-mod":/go/pkg/mod -e GOPROXY=https://goproxy.cn,direct \
  golang:1.27-bookworm go mod download

# LV1-a（Go 组件，v2.3 root/023）：模块缓存单例 + 挂载树 live 代码压过镜像内副本
docker run --rm --network none \
  -v "$PWD":/w -w /w/nano-aibrix \
  -v "$PWD/.cache/go-mod":/go/pkg/mod \
  golang:1.27-bookworm go test ./...

# LV1-b：组件依赖
docker run --rm --network none \
  -v "$PWD":/w -w /w -e PYTHONPATH=/w/src:/w \
  -v "$PWD/.cache":/opt/cache -e HF_HOME=/opt/cache/hf \
  <组件 L2 tag> python3 -m pytest tests -q

# LV1-b + GPU（仅当断言真的需要 GPU 时才加 --gpus all）
docker run --rm --gpus all \
  -v "$PWD":/w -w /w -e PYTHONPATH=/w/src:/w \
  -v "$PWD/.cache":/opt/cache -e HF_HOME=/opt/cache/hf \
  <组件 L2 tag> python3 -m pytest tests -q
```

- 挂载点统一 `/w`，工作目录 `-w /w`，不写死绝对路径 → 命令可复制到任何机器。
- **LV1 默认 `--network none`**（裁决 ① 保留）：测试自足 = ① 仓库内 tiny fixture（char tokenizer、nano 维度小权重）+ ② `.cache/` 单例。
- **缓存预取也在容器内做**（R1 不破），用跑测试的同一镜像、同一挂载；HF 资源必须带 `revision` pin 保确定性：

  ```bash
  docker run --rm \
    -v "$PWD/.cache":/opt/cache -e HF_HOME=/opt/cache/hf \
    <跑测试用的同一镜像> \
    python3 -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('<model>', revision='<pin>')"
  ```

- `.cache/` 不入库：fresh clone 后按组件 DESIGN 里的预取命令重建。
- 组件根必须有 `tests/`；upstream 已带 `tests/` 的（mini-sglang）沿用原布局，不搬迁。

## 4. R4 机器可读结论 + 退出码

每级验证必须同时满足：

1. **失败即非零退出**（pytest 默认行为；自写脚本必须 `sys.exit(1)`）。
2. **打印一行可解析结论**：pytest 用 `-q` 摘要；自写脚本输出 `VERIFY_JSON {...}`（T0b 判据格式）。
3. 人/agent 凭这一行判绿，**不接受叙述式结论**（"我看了下没问题"不算证据）。

## 5. R5 LV2（minikube）形态

| 规定 | 值 |
|---|---|
| 交付镜像 | 先 `docker build`，再 `minikube -p nano-stack image load <tag>`（无 registry，C4 R5） |
| 工作负载 | 一次性断言用 **Job**（非常驻）；服务类组件（T3/T4/T5）用 Deployment + 探针 |
| GPU 资源 | `resources.limits: nvidia.com/gpu: 1`；time-slicing 4 份（T0b），并发 GPU Job ≤4 |
| GPU 节点前置 | T0b 交付形态（CDI + device plugin 自管三件套）；集群重启按 `root/008` 预案处置 |
| manifest 位置 | 各线自己的 `deploy/<component>/`，只读方不得改他人目录 |
| 断言来源 | LV2 复用 LV1 **同一组断言**跑在集群里，不另写一套 |
| **dataset 进集群（裁决⑥，定案）** | **loader Job 写 PVC + 消费 pod 只读挂同一 PVC**。loader 幂等（文件存在且 checksum 匹配则跳过）→ 下载只发生在 PVC 首次填充；loader Job 联网合法（`--network none` 仅约束 LV1），URL pin + 校验和保确定性。`minikube mount`（9p 常驻依赖）与 `docker cp`（手动宿主动作）均不做主路径。实测：storageclass `standard`（provisioner `k8s.io/minikube-hostpath`，Delete 回收），数据物理上落节点容器 `/data/`。**域内单例**：宿主 `.cache/`（LV1 域）与 PVC（LV2 域）各一份，跨域仅一次传输；单例原则约束的是域内不复制 N 份（不进镜像、不随 Job 重下） |

## 6. R6 各组件映射

| 组件 | LV1 镜像 | LV2 形态 | 判据（LV2 与 LV1 同源） |
|---|---|---|---|
| nano-model（T1a–T1e） | `base:torch-cu13-py312` | 无（随 T2 覆盖） | pytest 全绿；C1 safetensors 往返 |
| nano-deepspeed（T2） | `base`（单进程）/ `train:t2`（分布式） | Job：`torchrun` 2 进程 + 1 step | loss 下降、ckpt 按 C1 写出 |
| nano-vllm（T3） | `engine:vllm` | Deployment + `/v1/completions` 请求 | C2 一致性 + `/metrics` schema |
| mini-sglang（T4） | `engine:sglang` | Deployment + 同 C2 断言集 | 与 T3 同权重同 seed 输出一致 |
| nano-aibrix（T5） | Go 代码：`golang:1.27-bookworm`（`.cache/go-mod` 挂载；root/025）；mock-engine（Python 替身）：`base:py312-slim` | gateway Deployment（Go 静态）+ mock-engine Deployment（C4 v1.3 起独立镜像） | 路由命中 + 指标上报 |
| loadgen（T6） | `loadgen:t6` | Job 压 T5 | p95 / 错误率阈值 |

## 7. R7 归属与变更

- C5 与 PLAN.md 同属 **root 线写域**；各线在自己的 DESIGN（`doc/topics/*.md`）里写"本 Topic 的 LV1/LV2 确切命令"，不改本文件。
- 改 C5（新增级别、改判据、改挂载约定）= root 线 Topic，走 DESIGN→IMPLEMENT→VERIFY→RECORD，升版本号并通知全部线。
- 各线**不得**为图省事复制大依赖（§0 是硬约束：不装第二份 torch、不 COPY 数据集、不把 `.cache/` 提交进 git）。

## 8. 变更记录

| 版本 | 日期 | 变更 |
|---|---|---|
| 1 | 2026-10-04 | 初稿（"宿主零依赖"纲）；review 中删除 |
| 2 | 2026-10-04 | 按裁决重写：**④ 大依赖单例共享为纲**（§0 共享机制表 + 反例教材）、R1 换命令形态判据、**③ pytest 进 base**、**① `.cache/` 挂载定型**（含容器内预取与 revision pin）；新增 LV2 dataset 开放点（T2 前收口） |
| 2.1 | 2026-10-04 | **⑥ LV2 dataset 定案**：loader Job 写 PVC（幂等 + checksum skip）+ 消费 pod 只读挂；§0 dataset 行同步；`minikube mount`/`docker cp` 弃为主路径 |
| 2.2 | 2026-10-05 | Go 组件 LV1 形态（root/022）：`golang:1.22-bookworm` + `-mod=vendor` 离线（§2/§3）；§6 nano-aibrix 行拆分（Go / Python 双载体） |
| 2.3 | 2026-10-05 | 勘误（root/023）：撤销 vendor 入库——aibrix 不提交 vendor（生产锚点反向）；Go LV1-a 改模块缓存单例挂载 `.cache/go-mod → /go/pkg/mod`（HF `.cache/` 同款模式，含容器内预取命令） |
| 2.4 | 2026-10-05 | Go 工具链镜像 golang:1.22→1.27-bookworm（root/025，与 C4 v1.6 同步）：1.22 EOL 且依赖修复被 go 指令墙挡死 |
