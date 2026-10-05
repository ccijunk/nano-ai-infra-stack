# AGENTS.md — nano-ai-infra-stack 工作区规则

> 本文件是 agent 在本仓库工作的导航与纪律入口。**唯一事实源 = [PLAN.md](PLAN.md)**（目标、甘特图、设计原则、关键决策、Topic 定义）——本文件只做触发与索引，不复制 PLAN 细节。
> 本仓库是**公开作品集**（GitHub: ccijunk/nano-ai-infra-stack）：不留指向外部私有资产的悬空引用。

## 仓库定位

Bottom-up 自建最小但概念完整的 AI Infra 栈，覆盖完整生命周期：

```
nano-deepspeed (训练) → nano_model (权重) → nano-vllm / mini-sglang (推理引擎)
                                                    ↑
                                          nano-aibrix (平台层: 网关/路由/扩缩容)
```

**train → export → serve → route → observe**。nano = 机制缩小规模，**形态保真**（C7）：组件以真实生产形态存在，可逐机制映射到生产源码。

## 会话开始（自动触发）

1. 先读 `PLAN.md` 状态行 + 甘特图，确认当前进度与所属线。
2. 涉及任何 Topic 级开发 → 按「Topic 主循环」（下文第 3 节）执行；改动前先读该 Topic 的设计文档（`doc/topics/{topic}.md`，已存在则必须先读）。
3. 操作 minikube 集群 → 读 [minikube/AGENTS.md](minikube/AGENTS.md)（集群事实 / resume 优先 / 事故预案）。

## 仓库布局与写域

| 路径 | 用途 | 写域 |
|------|------|------|
| `PLAN.md` | 唯一事实源：目标/甘特/原则/决策/Topic | root 线 |
| `doc/contracts/` | 冻结契约 C1–C7（见下表） | 对全部线**只读**；修订 = root 线 Topic |
| `doc/topics/` | 每 Topic 设计文档（DESIGN 产物） | 所属线 |
| `impl-record/{track}/` | 构建记录，按线分目录，线内编号递增，**只增不改** | 所属线 |
| `nano-model/` `nano-aibrix/` `nano-kvcache/` | folder 组件（src layout：`src/nano_model/` 等） | 所属线 |
| `nano-deepspeed/` `nano-vllm/` `mini-sglang/` | fork submodule（fork-and-modify，pin 特定 commit） | 所属线 |
| `docker/` | 共享镜像基座（L1 Dockerfile） | root 线（其余线只读消费） |
| `deploy/` | K8s YAML 声明式编排（T6） | platform 线 |
| `demos/` | 压测工具源码 + Dockerfile（压测镜像，供 deploy/ Job 引用） | platform 线 |
| `minikube/` | 集群操作手册 | root 线 |

目录名连字符、Python 包名下划线（import 硬约束）；fork 目录保持上游原名。

## 线（track）与并行协议

甘特图 section = 五条线，**一 agent 一线，线间可并行；线内一次只推进一个 Topic**：

| 线 | 记录目录 | Topic |
|----|----------|-------|
| root（串行根） | `impl-record/root/` | 环境与契约：T0、契约冻结与修订、PLAN 修订、docker/、minikube/ |
| train | `impl-record/train/` | T2 nano-deepspeed |
| variants | `impl-record/variants/` | T1b–T1e 模型变体 |
| engine | `impl-record/engine/` | T3 nano-vllm、T4 mini-sglang |
| platform | `impl-record/platform/` | T5 nano-aibrix、T5c nano-kvcache、T6 |

- 线 agent 只 commit 本线记录 + 本线组件代码，不动其他线文件。
- PLAN.md = root 写域；线 agent 在自家记录末尾声明「本 Topic 完成，待回写甘特图」，由集成方批量回写。
- 契约（下表）对线 agent 只读；修改契约 = root 线完整 Topic，产出新版本并通知全部线。

## 契约清单

| # | 名称 | 位置 |
|---|------|------|
| C1 | 权重格式（safetensors key/shape/dtype） | `doc/contracts/weight_format.md` |
| C2 | server 契约（OpenAI 兼容 API + /metrics schema） | `doc/contracts/server_api.md` |
| C3 | registry 接口（AttentionLayer/FFN + KV 组织声明） | **代码即规范**：`nano-model/src/nano_model/registry.py` |
| C4 | 镜像栈（L1 基座 + 分层规则） | `doc/contracts/image_stack.md` |
| C5 | 验证契约（两级验证 + 大依赖单例共享） | `doc/contracts/verify_levels.md` |
| C6 | KV 共享存储格式（T5c DESIGN 冻结，当前占位） | `doc/contracts/kv_share_format.md`（待落） |
| C7 | 形态保真（语言/宿主判据 + production mapping） | `doc/contracts/production_fidelity.md` |

## Topic 主循环（四步）

1. **DESIGN** — 写 `doc/topics/{topic}.md`：what/why、接口签名、可机器验证的验证标准（按 C5 标注 LV1/LV2）、源码映射表。**C7 要求必附 production mapping 节**（生产对标 file:line + 宿主进程 + 语言选择 + 降级声明）。
2. **IMPLEMENT** — 编码 + assert/pytest；每个 nano-* 独立可运行（scratch 纪律）。
3. **VERIFY** — 按 C5 两级，**禁止跳级**：LV1 容器内挂载跑 pytest（秒级，每次改动）→ LV2 minikube Job 断言（分钟级，交付形态）。设计文档验证标准全过才算完；失败回 IMPLEMENT，不许带病进 RECORD。
4. **RECORD + COMMIT** — 写 `impl-record/{track}/{n}_{topic}.md`（n = 该线目录最大编号 + 1；只记**决策与意外**，不复述代码）。**先写记录，后 git commit，顺序不可反**；commit 信息引用 topic 与验证结论。

## 验证纪律（C5 摘要）

- **所有 VERIFY 命令以 `docker run` / `minikube` 开头**——不在宿主装项目依赖。
- **大依赖单例共享**：cuda/torch/flash-attn/dataset 全栈一份拷贝（经 base 镜像分层、宿主 `.cache/` 挂载、集群 PVC 共享），禁止复制进 L2 镜像或随 Job 重下。
- `.cache/`（宿主 LV1 挂载点）与 `docker/wheels/`（预取轮子）不入库（见 `.gitignore`）。

## 镜像栈（C4 摘要）

| 层 | 镜像 | 用途 |
|----|------|------|
| L1 | `nano-stack/base:torch-cu13-py312`（5.89GB） | GPU 组件（torch 2.9.1+cu130 / py3.12 / pytest） |
| L1 | `nano-stack/base:py312-slim`（128MB） | 平台层 CPU 组件（gateway/loadgen，无 torch/CUDA） |
| L2 | `nano-stack/{train:t2, engine:vllm, gateway:t5, verify:gpu, ...}` | 各组件 FROM 对应基座，只加自身依赖 |

构建：L1 上下文 = `docker/`（`docker build -f docker/Dockerfile.base -t nano-stack/base:torch-cu13-py312 docker/`）；L2 上下文 = stack 根。交付 = 本地 build + `minikube image load`（无 registry）。

## 其他纪律

- **证据纪律**：核心机制映射生产源码（两级路径约定见 PLAN.md「仓库结构」节）；数值结论机器验证，不口头断言。
- **术语纪律**：标准 ML/系统术语；新术语首现中英对照；公式首现标注各符号含义与单位，并注明推导或引用来源。
- **公开仓库意识**：不留私有路径悬空引用；改进 commit 历史是作品集证据。
- **用户监督与质疑属于流程的一部分**：被纠正的案例沉淀回 PLAN.md 设计原则或记录文件。
