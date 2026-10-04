# C5 · 验证契约（verify levels）与宿主零依赖落地

状态：**已收口 — C5 v2.1 落地（root/014/015；含 2026-10-04 裁决 ①–⑥，见 §7）**｜归属线：root｜甘特 id：`c5`
前置阅读：`doc/contracts/image_stack.md`（C4）、`.pi/skills/project-loop/SKILL.md`（主循环）

## 1. what / why

**what**：新契约 C5（落 `doc/contracts/verify_levels.md`，**v1 已被 review 删除，按裁决重写**），规定"改完代码怎么证明它对"的两级验证流程：
- **LV1** 容器内验证：挂载工作树进镜像跑 pytest，不重建镜像，秒级，每次改动跑；
- **LV2** minikube 验证：build L2 镜像 → `minikube image load` → 集群内 Job 断言，分钟级，交付形态跑。

**why**（用户裁决 2026-10-04）：
1. **宿主零依赖**——项目依赖只许存在于镜像里。宿主装一套 CUDA torch 会与 C4 的镜像 pin 形成两套真值，"我本机跑通了"不再说明任何事；且 4 GB 显存笔记本不该被宿主环境占用。
2. 验证是五线 agent 都要执行的动作，必须契约化。C1/C2/C3 管代码间对接、C4 管镜像怎么建、C5 管**怎么证明对**——没有 C5，各线的"VERIFY 通过"没有统一判据。
3. 现行 project-loop 步骤 3 写"本机 `uv run`"（T1 各切片、T3/T4 迭代），与裁决 1 直接冲突，必须作废改写。

## 2. 变更清单（review 实况）

### Review 后现存（working tree，未提交）

| # | 文件 | 改动 | 状态 |
|---|---|---|---|
| A | `docker/Dockerfile.base` | apt 层换 TUNA 源（19.5 s 实测）；末层加回 `pytest`（裁决 ③） | 保留，已烘进现役 base 镜像 |
| B | `.gitignore` | 加 `docker/wheels/`（构建期轮子缓存）与 `/.cache/`（运行期缓存，裁决 ①） | 保留 |
| C | `.cache/` | **新建**：运行期缓存目录（HF tokenizer/模型等），gitignore，LV1 `docker run` 时挂载进容器 | 保留（裁决 ①） |
| D | `doc/topics/c5_verify_contract.md` | 本文档（review 载体） | 保留 |

### Review 中被删除 / 回退 → 收口状态

| 原项 | 收口 |
|---|---|
| `doc/contracts/verify_levels.md` v1（R1–R7） | 删除 → **按裁决重写 v2**（本文档 §3 为裁决快照） |
| `docker/fetch-wheels.sh`（断点续传+停滞轮换+校验） | 删除，**不再需要**：wheels 已下载完成进镜像（613 MB）；手动续传命令本就文档化于 Dockerfile.base 头注 |
| base 加 pytest | **按裁决 ③ 重套**（末层，pin 变更才重建） |
| C4 v1.1（base 行 pytest + R4 上下文澄清） | 待随 v2 重套 |

### 待做（review 收口后执行）

| # | 文件 | 改动 |
|---|---|---|
| 1 | `doc/contracts/verify_levels.md` | **重写** C5 本体（吸收 §7 裁决） |
| 2 | `.pi/skills/project-loop/SKILL.md` | 步骤 2/3：`本机 uv run` → **LV1 容器内命令（按 C5）**；修正"四契约"→"五契约" |
| 3 | `PLAN.md` | 契约清单与设计原则补 C5；甘特加条目 |
| 4 | `impl-record/root/014_c5_verify_contract.md` | RECORD（先于 commit） |
| 5 | git commit | building-loop 规则 7 |

### 明确不碰

- `nano-model/src/nano_model/config.py`、`swa_csa.py`（variants 线 T1c 在飞，归属另一 agent）。

## 3. C5 规则摘录（重写前的裁决快照）

- **R1（v2 纲，裁决 ④）大依赖单例共享**：cuda / torch / flash-attn / dataset 全栈一份拷贝——driver 宿主单份走 CDI、CUDA+torch 在 base 走分层、dataset 在 `.cache/` 走挂载；**验证只发生在容器/集群，所有 VERIFY 命令以 `docker run` / `minikube` 开头**（命令形态机器可查）；宿主 python 只跑纯标准库辅助脚本，宿主自身装什么与仓库验证无关。反例教材：`verify:gpu` 6.92 GB 自带 torch cu126（复制，已裁决重建）。
- **R2 两级**：LV1-a 纯代码 → 共享 base（**pytest 在 base，裁决 ③，挂载即测零安装**）；LV1-b 组件依赖 → 该组件 L2 镜像（仍挂载工作树）；**禁止跳级**直接跑 LV2。
- **R3 挂载规范**：`-v "$PWD":/w -w /w -e PYTHONPATH=/w/src`，live 代码压过镜像内 build 产物；**LV1 默认 `--network none`（裁决保留）**；缓存目录固定挂载（§7 裁决 ①）：

  ```bash
  docker run --rm --network none \
    -v "$PWD":/w -w /w -e PYTHONPATH=/w/src \
    -v "$PWD/.cache":/opt/cache -e HF_HOME=/opt/cache/hf \
    <镜像> python3 -m pytest tests -q
  ```

  fixture 两个来源，都不联网：① 仓库内 tiny fixture（char tokenizer、nano 维度小权重）；② `.cache/` 预取文件（HF tokenizer/config 等）。**预取同样在容器里做**（宿主零依赖不破）：

  ```bash
  docker run --rm \
    -v "$PWD/.cache":/opt/cache -e HF_HOME=/opt/cache/hf \
    <跑测试用的同一镜像> \
    python3 -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('<model>', revision='<pin>')"
  ```

  确定性：预取必须带 `revision` pin；`.cache/` 内容不入库，fresh clone 后按组件 DESIGN 里的预取命令重建。
- **R4 结论机器可读**：失败非零退出 + `VERIFY_JSON {...}`（T0b 格式）或 pytest `-q` 摘要；不接受叙述式结论。
- **R5 LV2**：Job 断言（非常驻）、`minikube image load` 无 registry、GPU ≤4 并发（time-slicing）、manifest 归各线 `deploy/<component>/`、断言与 LV1 同源。
- **R7 归属**：C5 = root 线写域，各线只在自己的 DESIGN 里写确切命令，不改契约。

## 4. 验证标准（本 Topic 自身的 VERIFY）

| # | 判据 | 状态 |
|---|---|---|
| V1 | 验证命令形态：全部 VERIFY 命令以 `docker run` / `minikube` 开头（原"宿主 import torch 失败"判据作废，裁决 ④） | 待 v2 落地后 grep 各线 DESIGN |
| V2 | `.cache/` 挂载：`ismount(/opt/cache)=True, writable=True, HF_HOME=/opt/cache/hf` | **已过**（2026-10-04） |
| V3 | LV1 实跑 pytest | 机制已通（base 含 `pytest 9.1.1`）；`nano-model/tests/` 尚不存在，实体判据待 T1 线补测试后跑 |
| V4 | `SKILL.md` 不再出现 `uv run` 作为 VERIFY 手段；契约数表述为"五契约" | 待待做 #2 |
| V5 | C4 §3 与 Dockerfile.base 包清单一致（pytest 双侧都在） | 待 C4 v1.1 重套后静态比对 |

## 5. 源码 / 资产映射

| 本 Topic 概念 | 对照真实资产 |
|---|---|
| `VERIFY_JSON` 判据格式 | `deploy/cluster/verify-image/verify.py`（T0b 既有先例，`impl-record/root/008`） |
| LV2 Job 断言 | `deploy/cluster/verify/verify-torch.yml`（T0b GPU/CPU 双 pod 判据） |
| 镜像分层（LV1 用 L1/L2 现成镜像） | C4 §1 分层表、§3 镜像清单 |
| 两类缓存对照 | 构建期 `docker/wheels/`（COPY 进镜像，C4）↔ 运行期 `.cache/`（挂载进容器，C5） |
| 作废的旧约定 | `SKILL.md` 步骤 3 "本机 uv run"（本 Topic 移除） |
| 选源/断流证据 | `impl-record/root/012`（C4 选源记录） |

## 6. 风险与开放问题

1. ~~V3 阻塞（wheels）~~ → **已解决**：wheels 下载完成，base 首建成功（5.87 GB，torch 自检过），按裁决 ③ 重建后 pytest 就位。
2. ~~pytest 归属~~ → **裁决 ③**：进 base。
3. ~~`--network none` 是否过严~~ → **已裁决**（§7 ①）。
4. ~~LV2 dataset 进集群~~ → **已裁决（§7 ⑥）**：PVC + loader Job（幂等填充），消费 pod 只读挂同一 PVC；`minikube mount` / hostPath（需先 `docker cp` 进节点）均不做主路径。契约侧定案见 `doc/contracts/verify_levels.md` §5。

## 7. Review 裁决记录（append-only）

| 日期 | 裁决 | 内容 |
|---|---|---|
| 2026-10-04 | ① 开放问题 3（用户） | `--network none` 保留；**新建 stack 根 `.cache/` 存缓存文件、gitignore、`docker run` 时挂载**（`-v "$PWD/.cache":/opt/cache` + `HF_HOME=/opt/cache/hf`）。fixture 不强制入库，预取在容器内做（宿主零依赖不破），带 revision pin 保确定性 |
| 2026-10-04 | ② review 删改（reviewer） | 删 `verify_levels.md`、`fetch-wheels.sh`；回退 base 加 pytest 与 C4 v1.1。C5 v1 将按裁决 ① 及后续收口结论重写 |
| 2026-10-04 | ③ pytest 归属（用户） | **进 base**——高频依赖装一次全栈 L2 继承，挂载即测；放 L2 = 五处重复配置（层序不当时还会随代码重装，层序当时才被 layer cache 兜住）。已重套进 Dockerfile.base 末层并重建验证：`torch 2.9.1+cu130 \| pytest 9.1.1` |
| 2026-10-04 | ④ 原则重述（用户） | "宿主零依赖"表述**作废** → **大依赖单例共享**：cuda / torch / flash-attn / dataset 全栈一份拷贝，经分层（base）/ 挂载（`.cache/`）/ CDI / wheel 缓存共享，禁止复制。判据换为命令形态（V1）。宿主环境无关化而非禁止 |
| 2026-10-04 | ⑤ 事实 | wheels 下载完成（613 MB 进镜像层），base 首建成功；`fetch-wheels.sh` 不再需要（续传命令已在 Dockerfile.base 头注文档化） |
| 2026-10-04 | ⑥ LV2 dataset 进集群（用户 "ok"） | **loader Job 写 PVC + 消费 pod 只读挂同一 PVC**。loader 幂等（文件存在且 checksum 匹配则跳过）→ 下载只发生在 PVC 首次填充；loader Job 联网合法（`--network none` 仅约束 LV1），URL pin + 校验和保确定性。`minikube mount`（9p 常驻依赖）/ hostPath（手动 `docker cp` 进节点）不做主路径。实测：storageclass `standard`（provisioner `k8s.io/minikube-hostpath`，Delete 回收），数据物理落节点容器 `/data/`。**域内单例**：宿主 `.cache/`（LV1 域）与 PVC（LV2 域）各一份，跨域仅一次传输；单例原则约束的是域内不复制 N 份（不进镜像、不随 Job 重下） |
