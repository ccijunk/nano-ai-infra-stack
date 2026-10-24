# nano-ai-infra-stack · 需求与功能分析

> 本文是对 [PLAN.md](../PLAN.md) 的二次分析：把计划文本拆成**需求（requirements）**——系统必须满足的约束与性质，和**功能（features）**——交付的能力单元。每条结论标注 PLAN 出处，不引入 PLAN 之外的新承诺。
> 定位：bottom-up 自建一个**最小但概念完整**的 AI Infra 栈，覆盖 `train → export → serve → route → observe` 全生命周期（PLAN §目标）。

---

## 1. 需求分析（Requirements）

### 1.1 产品需求（为什么存在）

| # | 需求 | 出处 |
|---|------|------|
| R1 | **全生命周期覆盖**：一套仓库串起训练 → 权重导出 → 推理服务 → 路由网关 → 观测，各层通过契约衔接而非代码耦合 | PLAN §目标 |
| R2 | **概念完整性优先于规模**：每层只保留核心机制，砍工程外围；但机制必须忠实于真实系统，可逐个映射到生产源码（vLLM / SGLang / AIBrix） | PLAN §目标、原则 3 |
| R3 | **单机可复现**：clone → build → `kubectl apply` 即还原整个栈，无手工步骤、无脚本胶水 | PLAN §T6、原则 9 |
| R4 | **作品集价值**：公开仓库（ccijunk），fork-and-modify 的改进 commit 历史 + 可复现 demo 即求职证据 | PLAN §仓库结构、§与求职项目的映射 |

### 1.2 硬约束（工程边界）

| # | 约束 | 具体指标 | 出处 |
|---|------|----------|------|
| C-a | **硬件天花板** | RTX 3050 Ti Laptop，4GB VRAM；全栈可跑，CPU 作 fallback | 原则 1 |
| C-b | **nano 尺度** | 模型 ≈ 2 层 decoder-only transformer，d_model=128，char-level tokenizer；KV ≈ 1KB/token（T5c） | 原则 1、T5c |
| C-c | **形态保真（C7）** | 砍复杂度不砍部署形态：平台层 K8s-native、训练作业多 pod（torchrun）、组件语言 = f(宿主进程, 嵌入接口, 生态母语)；每个 DESIGN 必附 production mapping + 降级声明 | 原则 6、C7 契约 |
| C-d | **交付单元 = 容器镜像** | 每组件带 Dockerfile；编排 = 声明式 K8s YAML；Python 仅作开发迭代与镜像源码，不做编排 | 原则 9 |
| C-e | **大依赖单例共享（C5）** | cuda / torch / flash-attn / dataset 等 GB 级 artifact 全栈一份拷贝（base 镜像分层 / `.cache/` 挂载 / 集群 PVC），禁止复制；验证命令以 `docker run` / `minikube` 开头 | 原则 11、C5 契约 |
| C-f | **两级验证（C5）** | LV1 容器内挂载 pytest（秒级，每次改动）→ LV2 minikube Job 断言（分钟级，交付形态），禁止跳级；验证标准必须可机器验证（assert / 数值阈值） | 原则 2、C5 契约 |
| C-g | **契约冻结驱动并行** | C1 权重 / C2 server / C3 registry / C4 镜像 / C5 验证 / C6 KV 格式 / C7 形态保真——契约对全部线只读，修订走 root 线 | §Topics-T1a、AGENTS.md 契约清单 |
| C-h | **有消费者原则** | 新增机制必须有下游消费者（T2–T6 链路中有人用它），防 dead code；学习价值与链路冲突时优先学习目标（边界已声明） | 原则 7 |

### 1.3 非目标（明确不做）

- ZeRO stage 3 / offload（T2）；真专家并行 EP（T2 只做阅读映射）
- 远程 KV 介质（redis/infinistore）、独立 cache 服务进程（T5c，root/017 裁决）
- production 性能对标：nano 只求机制正确 + 吞吐定性对比（并发 > 串行）
- 采样策略：greedy only（确定性验证优先；temperature/top-p 留 T6 后）
- 生产级参照源码（vllm/sglang/aibrix 本体）进本仓库——只读、留在 harness 侧

---

## 2. 功能分析（Features）

按数据流分层。**交付状态以 `impl-record/` 各线记录为准（主线全部交付，2026-10-13 快照）**——PLAN 状态行与甘特图已于同日集成回写（root/027），与本文一致。

### F1 · 模型层 — `nano-model/`（T1，folder 自写）
- **可插拔 attention registry**：统一 `AttentionLayer` 接口，变体即插件；每个变体声明自己的 **KV 组织**（下游 KVCacheManager 分池依据）——GQA（T1a 已完成）、MLA nope/pe 双通道 absorb+materialize 双路径（T1b）、SWA+CSA2 索引选块（T1c）、KDA 递归状态（T1d）
- **FFN registry**：dense 与 nano MoE-FFN（router top-2 + load balancing loss 占位）双实现
- **执行策略双实现**：每变体 naive（materialize N×N）与 flash 风格（分块 online softmax）双路径，数值一致——对应 vLLM attention backend 抽象
- **权重契约 C1**：safetensors key/shape/dtype 表，全栈统一加载格式
- 状态：**T1a–T1e 全部交付**（variants/001–004；GPU 数值验证 T1b 20/20、T1c 28/28，T1d 递归状态 32KB/层恒定，T1e fused_moe 四阶段）

### F2 · 训练层 — `nano-deepspeed/`（T2，fork-and-modify）
- **TP 列切/行切 + ZeRO stage 1/2**，同一份代码双形态：本地单进程模拟（开发迭代）+ minikube 双 pod 真分布式（torchrun + gloo，真 all-reduce）
- **checkpoint save/resume**：optimizer + RNG state 落 PV；resume 后 loss 曲线与不中断一致
- 语料 tiny-shakespeare（char-level，与 T1 tokenizer 对齐）
- 状态：**T2 + T2b 交付**（train/001–002：本机段 V1–V8+V10 全过；集群段 = 镜像化 + minikube 双 pod GPU 训练 Job）

### F3 · 推理层 — `nano-vllm/`（T3）与 `mini-sglang/`（T4），双引擎
- **同一契约对齐的双引擎**：都实现 C2 server 契约（OpenAI 兼容 `/v1/completions` + Prometheus `/metrics`）+ 按 C1 加载权重——无代码依赖，契约即对齐
- T3 基座：PagedAttention 式 block manager + continuous batching + prefix caching + CUDA graph（~1.2k 行上游）
- T4 基座：RadixCache + Chunked Prefill + Overlap Scheduling（~5k 行，与 SGLang 同构）
- **跨引擎一致性**：同权重同 seed 输出一致（VERIFY 阶段，需 T3 先完成）
- 状态：**T3（含 T3d SWA 多池 block manager）+ T4 全部交付**（engine/001–003：LV1 + LV2 断言全绿；SM86 JIT 风险已实测解除；T4 交付中顺带修复两个 fork 基座缺陷）

### F4 · 平台层 — `nano-aibrix/`（T5，folder 自写，**Go**）
- gateway（统一 OpenAI 入口）+ engine registry（vllm/sglang adapter）+ 路由策略（round-robin vs prefix-aware）
- **autoscaler daemon**：client-go informer/list-watch 模式 watch Prometheus 指标 → 扩缩容 → **scale-to-zero**
- mock engine（按 C2 的 stub，引擎未就绪即可联调）
- 状态：**chunk 1–3 全部交付**（platform/001–011：Go 重写 gateway + 决策核 → client-go informer autoscaler + LV2 V10–V13 → KPA 双轨扩缩）

### F5 · KV 传输 — `nano-kvcache/`（T5c，folder 自写）
- 实现 T3b 的 `KVOffloadTier` Protocol（结构化子类型，不 import 引擎）
- L1 进程内存储 + 驱逐（lru 必做 / s3fifo 选做）；L2 PVC 文件布局（文件名 = block hash，冻结为 **C6 契约**）
- 定位：PD 分离（T5b stretch）的 KV 传输介质（aibrix SHFS 同构——P/D 无直连）
- 状态：**T5c 交付 + C6 v1.0 冻结**（platform/015：LV1-a/b + LV2 全绿，bf16 uint16-container seam 验证）

### F6 · 编排与观测 — `deploy/` + `demos/`（T6）
- 声明式 manifests：namespace / 双引擎 Deployment+Service / gateway / 压测 Job（shared-prefix workload）/ ServiceMonitor + Grafana dashboard ConfigMap
- 观测面：QPS、TTFT、queue depth、cache hit、replicas 扩缩曲线
- 验证场景：prefix 路由粘滞、kill pod failover、压测驱动扩容 → 撤压 scale-to-zero、GPU pod vs CPU pod 吞吐对比
- 状态：**T6 E2E 交付**（platform/012：E1–E6 全绿——demand-wake、informer podIP 路由、loadgen 重试语义、dynamic-shape torch.compile 压 recompile 308→1.06）；`doc/overview.md` 已交付

### F7 · 工程基础设施（横切，root 线）
- 七契约体系 C1–C7（`doc/contracts/`，代码即规范的 C3 除外）
- 双 L1 镜像基座：`base:torch-cu13-py312`（GPU，5.89GB，torch 2.9.1+cu130 单例）+ `base:py312-slim`（CPU 平台组件，128MB）；L2 只加自身依赖
- 多 agent 线协议：五线（root/train/variants/engine/platform）分目录记录，线内一次一个 Topic，PLAN.md 仅 root 写域
- minikube 集群手册（`minikube/AGENTS.md`：resume 优先、GPU 透传、time-slicing replicas=4、事故预案）
- 状态：C4 v1.6 / C5 v2.4 / C6 v1.0 / C7 已冻结；随行进持续维护

---

## 3. 需求 ↔ 功能追溯矩阵

| 需求/约束 | 由哪些功能兑现 |
|-----------|----------------|
| R1 全生命周期 | F2(train) → F1(export) → F3(serve) → F4(route) → F6(observe) |
| R2 机制忠实 | F1–F5 的源码映射纪律（vLLM backend / Megatron TP / aibrix router…）+ C7 production mapping |
| R3 单机可复现 | F6 声明式 manifests + C4 镜像栈 + C5 验证阶梯 |
| R4 作品集价值 | fork commit 链（F2/F3）+ impl-record 决策链 + T6 端到端 demo |
| C-a/b 硬件与尺度 | 全部功能的 nano 维度（d_model=128、time-slicing 4 副本、CPU fallback） |
| C-c 形态保真 | F2 K8s Job 双 pod、F4 Go daemon + distroless、F6 K8s-native 编排 |
| C-d 镜像交付 | 每个 F 都有 Dockerfile；demos/ 压测镜像 |
| C-e 单例共享 | F7 双 L1 基座 + `.cache/` + 集群 PVC（loader Job 幂等填充） |
| C-f 两级验证 | 每个 Topic 的 LV1/LV2 判据；F7 验证阶梯 |
| C-g 契约并行 | F1 冻结 C1/C2/C3 → F2/F3/F4/F5 按契约并行开工 |

---

## 4. 现状与风险快照（2026-10-13）

**主线全部交付**：T0a/T0b、T1a–T1e（全变体）、T2+T2b、T3+T3d、T4、T5 chunk 1–3（Go + KPA）、T5c+C6 v1.0、T6 E2E（E1–E6 全绿）。里程碑 M1（train→serve 首通）与 M2（全栈闭环 observe）均由各线 VERIFY 记录支撑达成。~~PLAN 滞后~~ → 已于 2026-10-13 集成回写（root/027：十条任务条 + M1/M2 批量 `:done`，torch 决策表勘误 `2.13.0 → 2.9.1`，以 C4 冻结为准）。

**计划期风险 → 实况**：
1. ~~T4 SM86 JIT kernel 跑不通则退化 folder~~ → 已实测解除（engine/003 LV2 全绿，fork 保持 submodule 形态）；
2. minikube 单机 RAM 瓶颈 → 存续的运维事实（监控组件资源 request 需压低，见 PLAN T5 资源备忘）；
3. time-slicing 无隔离 → 已知边界（nano 显存小故可控；四种共享模式对照保留为学习点）；
4. T4→T3 跨引擎验证依赖 → 已按序完成（E 系断言全绿）。

**剩余工作 = stretch 清单**（均为有意延后，非欠账）：
- T2c：训练 MoE 配置 + load balancing loss 落地 + EP 阅读映射
- T3b：CUDA graph decode capture/replay（launch overhead 实测）
- T5b：PD 分离两阶段路由（T5c 已备好 KV 传输介质 + 前缀影子索引设计）
- Triton grouped GEMM 真内核（T1e 留的执行策略插槽）
- DRA（K8s 1.34 GA）对 device plugin 的两代 GPU 分配 API 对比（T0b stretch）

---

## 5. 一句话总结

**需求 = 在 4GB 单卡上，用七条契约把「训练→权重→双引擎推理→K8s 平台路由→观测」的最小忠实复刻约束成可并行的工程；功能 = 七层能力单元（F1–F7），每一层都是「nano 机制 × 生产形态」的组合，且每个机制都能指出生产源码的对应物。**
