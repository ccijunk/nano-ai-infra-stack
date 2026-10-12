# nano-ai-infra-stack · Nano AI Infra 全栈计划

> 状态：T0a/T0b/T1a 已完成（2026-10-02，root/001、008、009）；**C2 v1.2 冻结 sign-off（2026-10-03，root/011，含 Responses 演进预留钩子 H1–H4）——四线解锁并行**；2026-10-03 另立 **C4 镜像契约**（root/012）：单 base `torch 2.9.1+cu130` 统一四组件，base 归属迁至 `docker/`；2026-10-04 另立 **C5 验证契约**（root/014）：大依赖单例共享 + 两级验证（LV1 容器内挂载 / LV2 minikube），作废本机 `uv run`。2026-10-02 复审修订：T1 拆垂直切片（T1a–T1e）、补训练语料与 nano MLA 维度；依赖 DAG——T1a 契约冻结为唯一串行根（root/004）；impl-record 按线分目录支持多 agent 并行（root/005）。2026-10-04 立项 **T5c nano-kvcache**（KV cache 存储库，platform 线，root/017）：T3b 只定 `KVOffloadTier` 接口（引擎侧 offload 实现归 T3 stretch），T5c 实现 L1/L2（进程内库 + PVC 共享，非独立服务），**C6 KV 共享存储契约**占位（T5c DESIGN 冻结，落 `doc/contracts/kv_share_format.md`）；T5b PD 路由以 T5c 为传输介质。2026-10-05 另立 **C7 形态保真契约**（root/019，`doc/contracts/production_fidelity.md`）：组件语言 = f(宿主进程, 嵌入接口, 生态母语)（七行源码锚点表），每个 DESIGN 必附 production mapping 节（降级声明三问），通道类型保真（KV 事件推送 / informer list-watch 不许 HTTP/轮询伪装），进程拓扑对齐 aibrix `cmd/` 四入口；对全部线只读，修订走 root 线。2026-10-05 **平台线转 Go**（root/022，C7 判据首次落地）：平台侧 daemon（gateway/autoscaler）无宿主锁定 → 生态母语裁定 **Go**（静态二进制 + distroless，锚 aibrix go.mod 1.22.5）；引擎进程内代码/mock engine 留 **Python**（宿主锁定/声明性理由）；C4 →v1.3（gateway 静态多阶段、autoscaler/mock-engine 新行、废止 mock 复用例外）、C5 →v2.2（Go LV1：golang 容器 + vendor 离线）；分期 3 未决项①收敛为 **client-go informer**。同日勘误（root/023）：**撤销 vendor 入库**——aibrix 不提交 vendor（生产锚点反向），依赖 pin = go.sum + 模块缓存单例（`.cache/go-mod → /go/pkg/mod`，HF `.cache/` 同款模式）；C4 →v1.4、C5 →v2.3。同日版本现代化（root/025）：go 指令 1.25 + golang:1.27-bookworm（aibrix 版本 pin 不属形态保真继承范围；1.22 EOL + 依赖修复被 go 指令墙挡死），govulncheck 全层级归零；C4 →v1.6、C5 →v2.4。同日 **T5 分期 3 chunk 1 交付**（platform/006）：Go 重写 gateway + 决策核（strategy/pool/metrics/autoscaler/hpa）+ cmd/gateway，V1–V9 全绿（host + LV1-a 离线容器）；gateway:t5 / mock-engine:t5 两镜像构建 + R6 自检过；Python 超集删除，mock_engine 留守为 V5 载体；chunk 2 = autoscaler daemon（client-go）+ minikube LV2（V10–V13）。**2026-10-13 集成回写（root/027）：六线主线全部交付**——T1b–T1e（variants/001–004，GPU 数值验证 T1b 20/20、T1c 28/28）、T2/T2b（train/001–002，双 pod GPU 训练 Job）、T3+T3d（engine/001–002，T3d = SWA 多池 block manager 增补交付）、T4（engine/003，SM86 风险实测解除）、T5 chunk 1–3（platform/001–011，Go + client-go informer + KPA 双轨）、T5c + C6 v1.0（platform/011，bf16 uint16 seam）、T6 E2E（platform/012，E1–E6 全绿 + overview.md）——**里程碑 M1（train→serve 首通）/ M2（全栈闭环 observe）达成**；剩余 = stretch 清单（T2c / T3b / T5b / Triton grouped GEMM / DRA）。同日 torch 决策表勘误：`2.13.0 → 2.9.1`（以 C4 冻结为准）。全仓需求/功能分析见 `doc/requirements_features_analysis.md`（root/026）。

## 目标

Bottom-up 自建一个最小但概念完整的 AI Infra 栈，理解完整链路：

```
nano-deepspeed (训练) → nano_model (权重) → nano-vllm / mini-sglang (推理引擎)
                                                    ↑
                                          nano-aibrix (平台层: 网关/路由/扩缩容)
```

即 AI Infra 的生命周期：**train → export → serve → route → observe**。
每层只保留核心机制，砍掉工程外围，但机制必须忠实于真实系统（可映射到 harness `repos/` 生产参照与 fork 基座源码）。

## 进度甘特图（依赖 DAG）

> 天数 = 计划节奏跨度（跟踪用，非承诺）。**并行分支 = 技术就绪**（T1a 契约冻结后四线只依赖契约）——**线 = 甘特图 section，一 agent 一线，记录按线分目录**（root/005 协议）；执行纪律 = 线内一次一个 Topic。真串行边仅三条：T1a→全部（C1/C2/C3 契约冻结）、T0b→T2/T5/T6（minikube 交付形态）、全部镜像→T6。**C4 镜像契约与 C5 验证契约均不构成串行边**（构建期/流程对齐，非代码依赖）。GitHub 渲染 mermaid。

```mermaid
gantt
    title nano-ai-infra-stack 全栈进度（契约冻结后四线并行）
    dateFormat  YYYY-MM-DD
    axisFormat  %m-%d

    section 契约根（串行）
    仓库落地（fork+submodule+还原验证）  :done, t0a, 2026-10-02, 1d
    T1a 核心切片+冻结 C1/C3              :done, t1a, after t0a, 5d
    冻结 C2 server 契约（v1.2 sign-off）   :done, crit, c, after t1a, 1d
    C4 镜像契约+共享 base（docker/）      :done, c4, after c, 1d
    C5 验证契约（大依赖单例共享）          :done, c5, after c4, 1d

    section 训练线
    minikube+GPU透传+time-slicing        :done, t0b, after t0a, 1d
    T2 nano-deepspeed（C1+T0b）          :done, t2, after c, 7d

    section T1 变体线
    T1b MLA（C3）                        :done, t1b, after c, 3d
    T1c SWA+CSA2（C3）                   :done, t1c, after c, 3d
    T1d KDA（C3）                        :done, t1d, after c, 3d
    T1e MoE-FFN+执行策略收口（C3）       :done, t1e, after c, 4d

    section 引擎线
    T3 nano-vllm（C1+C2+C3）             :done, t3, after c, 7d
    T4 mini-sglang（C1+C2，VERIFY 需 T3）:done, t4, after c, 5d

    section 平台线
    T5 nano-aibrix（C2，mock engine 起步）:done, t5, after c, 7d
    T5c nano-kvcache（实现 T3b 接口，冻结 C6）:done, t5c, after t5, 4d
    T6 端到端编排（需全部镜像）          :done, t6, after t5c, 5d

    section 里程碑
    端到端 train→serve 首通             :done, milestone, m1, after t2, 0d
    全栈闭环 observe                     :done, milestone, m2, after t6, 0d
```

## 设计原则

1. **GPU-first, tiny scale**：nano model ≈ 2 层 decoder-only transformer, d_model=128, char-level tokenizer——RTX 3050 Ti Laptop（4GB VRAM）全栈可跑，CPU 作 fallback；device 用 `DEVICE = "cuda" if torch.cuda.is_available() else "cpu"` 一处定义。
2. **每个 nano-\* 独立可运行**：带 assert 验证（scratch 纪律）；执行按 C5 在容器里跑（`docker run ... pytest`），宿主不装项目依赖（2026-10-04 C5 修订，作废 `uv run`）。
3. **概念忠实 + 证据**：每个核心机制标注对应真实源码位置（repos/vllm、repos/sglang、repos/aibrix），讲解遵守 training-loop T6（证据优先）/ T7（术语纪律）/ R4（公式机器验证）。
4. **引擎以契约对齐**：nano-vllm 与 mini-sglang 各自 fork 开发，通过同一权重格式（T1 safetensors）+ 同一 server 契约（OpenAI API + /metrics）对齐——对比聚焦 scheduler / cache 层行为，不追求代码级共享。
5. **工作流**：project-loop 四步（DESIGN → IMPLEMENT → VERIFY → RECORD+COMMIT），以 `.pi/skills/project-loop/SKILL.md` 为准；每 Topic 实现前先写设计文档。
6. **形态保真（2026-10-01 事故沉淀）**：nano 砍的是复杂度，不是部署形态——组件必须以其真实运行形态存在（AIBrix = K8s-native，MindSpeed = 并行训练）。机制可以缩小规模，形态不能降级为 stub。2026-10-05 契约化为 **C7**（root/019）：语言/宿主判据、DESIGN 必附 production mapping、通道保真、进程拓扑对齐。
7. **有消费者原则（2026-10-02 MoE 讨论沉淀；来源：YAGNI 通用工程原则的转述，非仓库既有成文规则）**：新增机制必须有下游消费者（T2–T6 链路中有人用它），防 dead code。**适用边界**：它约束的是「没人消费的代码」，不是「值得学的新知识」——当学习价值与链路自洽冲突时，求职学习目标优先（同日 MoE 裁决案例：误用此原则拒绝 MoE，被纠正）。
8. **有上游则 fork，无上游则 folder（2026-10-02 仓库结构决策）**：有 nano 级上游仓库的组件 → fork 到 ccijunk（GitHub）→ submodule 进 stack → fork-and-modify（改进 commit 历史 = 作品集证据）；无上游的组件 → stack 内建 folder 从零写。生产级参照（harness `repos/`）永远只读、归属 harness，不进 stack。
9. **镜像交付 + 声明式编排（2026-10-02 决策）**：每个组件的交付单元是容器镜像（各带 Dockerfile）；Python 文件只承担开发迭代与仓库自测（自测按 C5 在容器内跑）。编排走声明式 K8s YAML（deploy/），测试脚本与压测工具源码在 demos/（构建压测镜像跑 Job），不用 python 胶水脚本串流程。
10. **目录连字符，包名下划线（2026-10-02 决策）**：folder 组件目录名统一连字符（nano-model/、nano-aibrix/），内部包名保留 Python import 硬约束的下划线（src layout：`src/nano_model/`）；fork 目录保持上游原名。
11. **大依赖单例共享（2026-10-04 C5 契约，用户裁决）**：cuda / torch / flash-attn / dataset 等 GB 级 artifact 全栈一份拷贝，经分层（base 镜像）、挂载（`.cache/`）、CDI、wheel 缓存共享，禁止复制；验证只发生在容器/集群（VERIFY 命令以 `docker run` / `minikube` 开头）。反例教材：`verify:gpu` 自带 torch（6.92 GB，复制事故，已裁决重建到 base）。

## 仓库结构（2026-10-02 重构）

**两条仓库线**：harness（training-ai-infra）= 技能/笔记/场景 + 生产级参照；**nano-ai-infra-stack** = 独立项目仓库（GitHub: ccijunk/nano-ai-infra-stack），以 submodule 挂进 harness，可公开作求职作品集。

```
training-ai-infra/                     # harness（本仓库）
├── repos/                             # 生产级参照：vllm / sglang / aibrix（只读，归属 harness）
├── notes/  scenarios/  .pi/skills/
└── nano-ai-infra-stack/               # 项目仓库 = harness 的 submodule
    ├── PLAN.md                        # 本文件（T0 从 demolearning/ 迁入）
    ├── doc/
    │   ├── overview.md                # 全景图：数据流 + 各层职责边界
    │   └── topics/                    # 每 Topic 设计文档（DESIGN 阶段产物）
    ├── impl-record/                   # 构建记录·按线分目录（root/train/variants/engine/platform，线内编号递增，只增不改；root/005）
    ├── nano-model/                    # T1 · folder（src layout：src/nano_model/，import 名硬约束下划线）
    ├── nano-deepspeed/                # T2 · submodule ← ccijunk/nano-deepspeed【默认 fork，可改 folder】
    ├── nano-vllm/                     # T3 · submodule ← ccijunk/nano-vllm
    ├── mini-sglang/                   # T4 · submodule ← ccijunk/mini-sglang【默认 fork；SM86 跑不通则退化 folder】
    ├── nano-aibrix/                   # T5 · folder（src layout：src/nano_aibrix/；aibrix 生产级无 nano 上游，harness repos/aibrix 作参照）
    ├── nano-kvcache/                  # T5c · folder（src layout：src/nano_kvcache/；KV cache 存储库，对标 aibrix_kvcache）
    ├── docker/                        # C4 · 共享镜像基座（Dockerfile.base；root 线写域，其余线只读）
    ├── deploy/                        # T6 · K8s YAML 编排（manifest 声明式串全链路）
    └── demos/                         # T6 · 测试脚本（压测工具源码 + Dockerfile → 压测镜像）
```

源码映射两级路径：生产级参照写 `repos/vllm/...`（相对 harness）；fork 基座写 `nano-vllm/...`（相对 stack）。

## Topics（按依赖顺序，每次一个）

### T0 · 环境准备 — 仓库落地 + minikube 工具链（T2/T5 共享前置）
- **仓库落地（✅ 已完成 2026-10-02，impl-record/root/001）**：GitHub fork 上游到 ccijunk（GeeeekExplorer/nano-vllm、zv1131860787/nano-deepspeed、sgl-project/mini-sglang）→ 创建 ccijunk/nano-ai-infra-stack → 本 PLAN 与目录骨架迁入 → harness `git submodule add` 接线 → 每个 fork：origin = 你的 fork，upstream = 原仓库。
- 验证：✅ `git clone --recurse-submodules` 全链路可还原（2026-10-02 实测）；fork 可推 commit 随 T2/T3/T4 首次改造提交验证（作品集 commit 链起点）。
- minikube（docker driver）+ kubectl + Helm 就绪；**GPU 透传（主线）**：宿主安装 nvidia-container-toolkit → `minikube start --gpus all` → 节点出现扩展资源 `nvidia.com/gpu: 4`（NVIDIA device plugin 机制——真实集群 GPU 调度的同一套模型，AI Infra 面试常客）；镜像构建流程（本地 build → `minikube image load`）；PersistentVolume 用于 checkpoint。
- 验证：① GPU 测试 pod 内 `torch.cuda.is_available() == True`；② CPU 测试 pod 跑通 torch CPU 容器。
- **GPU 共享（单卡 4GB 的关键配置）**：默认 device plugin 是整卡分配，单卡节点上第二个 GPU pod 会 Pending → device plugin ConfigMap 开 **time-slicing replicas=4**，物理 1 卡 advertise 成 `nvidia.com/gpu: 4`（分时共享、无隔离，nano 显存占用小故可控）。学习点对照四种共享模式：整卡 / time-slicing / MIG（硬件隔离，A100+ 专属，3050 Ti 不支持）/ MPS。
- **Stretch（T0b）**：DRA（Dynamic Resource Allocation，K8s 1.34 GA）复刻同一共享场景——Helm 装 `nvidia-dra-driver-gpu`（须停 device plugin 上报防重复分配），用 ResourceClaim 配 MPS（有限显存隔离）/ time-slicing，与 device plugin 模式对比两代 GPU 分配 API（扩展资源计数 vs 声明式 + CEL 选择器）。

### T1 · nano_model — nano 模型（垂直切片：T1a 先跑通端到端，变体逐个挂 registry）

- **T1a · 核心切片 + 契约冻结（全栈依赖根，唯一串行点）**：decoder-only transformer（RMSNorm、RoPE、SwiGLU、GQA）+ char-level tokenizer + safetensors 保存/加载 + `AttentionLayer` / FFN registry 接口（注册项先只有 GQA / dense）。**T1a 冻结三条契约**——其余 Topic 只依赖契约、不依赖彼此实现，技术并行：**C1** 权重契约（safetensors key/shape/dtype 表，落 `doc/contracts/weight_format.md`）；**C2** server 契约（OpenAI 兼容 API + /metrics schema，落 `doc/contracts/server_api.md`）；**C3** registry 接口（含每变体 KV 组织声明，代码即规范：`src/nano_model/registry.py`，签名表见 T1a 设计文档）。T1a 完成即链路最早端到端跑通；后续变体逐个挂 registry，顺带检验接口真可插拔。**另立 C4 镜像契约**（构建期对齐，非 T1a 产物、不阻塞代码）：`doc/contracts/image_stack.md`，root 线写域。
- **T1b · MLA**：nope/pe 双通道，absorb + materialize 双路径。
- **T1c · SWA + CSA2**：lightning indexer 对 cmp_kv 打分选 top-k；K̃ = [ori_kv ‖ cmp_kv top-k] 单次 softmax。
- **T1d · KDA / linear attention**：递归状态。
- **T1e · FFN 变体 + 执行策略收口**：MoE-FFN 与 naive/flash 双路径补全全部变体。
- **Pluggable attention registry（核心设计）**：统一 `AttentionLayer` 接口，变体即插件；每个变体声明自己的 KV 组织（这正是下游 KVCacheManager 分池的依据）：

| 变体 | KV 组织 | sub-topic | nano 维度（T1b/c/d DESIGN 定稿） | 已有资产（harness 内部，本公开仓库不可见） |
|------|---------|-----------|----------------------------------|-------------------------------------------|
| MHA / GQA / MQA | per-token K, V | T1a | head_dim=32 | notes/ai-ml/transformer/gqa_mha_mqa.md |
| MLA（nope/pe 双通道，absorb + materialize 双路径） | latent c_KV + k_pe | T1b | nope=32 / pe=16 / latent=64（原 512/64 为 DeepSeek 尺度，d_model=128 装不下） | scratch/mla_rope_decoupled_verify.py、mla_fx_graph.py；notes mla_mechanism.md |
| SWA（窗外块即回收）+ CSA2 | 滑窗块 ori_kv（可回收）+ 压缩共享 KV cmp_kv（只读）+ 索引 | T1c | W=32、compress_ratio=4、topk=16（序列短时 top-k 自然截断） | notes deepseek_v41_flash.md、deepseek_v4_kv_cache.md（Indexer 仅 C4A 层）、swa_csa_mechanism.md |
| KDA / linear attention（递归状态） | 状态矩阵 S_h（head_dim²/head） | T1d | head_dim=32 | scratch/deltanet_demo.py、linear_attention_demo.py；notes kda_attention.md |

- 验证（R4 纪律，逐变体）：① causal 前向 vs 朴素参考实现数值对齐；② append 式 KV cache decode 与 full forward 一致；③ MLA：RoPE 只旋转 pe 通道，nope 不动；④ absorb 与 materialize 路径 scale 一致；⑤ SWA+CSA2 双源合并 softmax 与分块参考实现一致，indexer top-k 选择正确。
- **FFN registry（MoE 进计划，2026-10-02 决策）**：FFN 层同 attention 一样做成变体注册——dense 与 **nano MoE-FFN**（Mixture of Experts；router 打分 + top-2 路由 + load balancing loss 占位）双实现；验证 = MoE 路由输出等价「全专家计算 + top-2 掩码加权」的稠密参考 + 路由分布检查（不塌缩）。grouped GEMM 主线用纯 PyTorch 实现（办法 A/B），**留执行策略插槽**：Triton grouped GEMM 真内核 = stretch side project（同一接口，验证 = 数值对齐参考实现 + launch 数/吞吐对比办法 A）；真 kernel 阅读映射在 T3。
- **执行策略双实现（主线）**：每个 attention 变体同时提供 naive（materialize N×N）与 flash 风格（分块 online softmax，不 materialize 矩阵，纯 PyTorch ~100 行）两种执行路径，数值一致验证——对应 vLLM attention backend 抽象的另一半；Triton FA2 真内核 = stretch（3050 Ti SM86 支持）。
- 训练默认用 GQA（T2 的被训对象）；其余变体用固定随机权重验证正确性，不参与训练。
- 源码映射：接口对照 `repos/vllm` 的 attention backend 抽象与 per-layer-type KV pool（SWA pool / persistent pool）设计。
- 交付：Dockerfile 自测镜像（GPU 环境一致性验证）；包本体以 uv path dependency / wheel 进入 T2/T3/T4 的镜像。

### T2 · nano-deepspeed（fork-and-modify）— 训练侧
- 基座：nano-deepspeed fork（上游自带 ZeRO stage 0/1/2，API 对齐官方 DeepSpeed）。
- 改造点：接 T1 nano_model 的 dataloader / loss / optimizer loop + training loop（gradient accumulation）；checkpoint save/resume（含 optimizer state 与 RNG state，落 PV）；TP（Megatron 列切/行切）与 minikube K8s Job 双 pod 形态。训练语料：**tiny-shakespeare**（~1MB 公开语料，char-level，与 T1 tokenizer 对齐；2026-10-02 复审补）。
- **TP / ZeRO（torch.distributed 双形态，主线）**：同一份代码两种运行形态——① 本地单进程模拟（开发迭代快，world_size=1 切分逻辑验证）；② minikube K8s Job 双 pod 真分布式（torchrun --nproc_per_node=2，gloo CPU backend，真 all-reduce）——TP 列切/行切与 ZeRO stage 1（优化器状态分区）/ stage 2（+梯度分区）在真分布式下运行；nano 模型足够小，CPU pod 可承受；stage 3 / offload 不做。
- 验证：loss 单调下降；resume 后 loss 曲线与不中断训练一致；TP 模拟前向与单卡前向数值一致；ZeRO stage1/2 分区训练与不分区 loss 曲线一致，内存账对得上理论分区收益；**双 pod 真分布式与本地单进程模拟输出一致**。
- 工作流：debug 迭代走 C5 LV1（容器内挂载跑 pytest，秒级）；交付 = trainer 镜像跑 minikube K8s Job（torchrun）——对应真实生产形态（MindSpeed 生产 = K8s + torchrun/Volcano 多 pod）。
- 源码映射：分布式 checkpoint 思想对照 MindSpeed/Megatron（异步非阻塞、分层持久化、掉电一致性——已往学过概念的落地）；TP 切分对照 Megatron 列并行/行并行 Linear。
- 上游基座：**zv1131860787/nano-deepspeed**（教学版 ZeRO：stage 0/1/2，附与官方 2/8 卡实测对比数据；无 ZeRO-3/offload）——fork 后在其上加 TP 与 K8s Job 形态；TP 参照为 Megatron 列/行并行；MindSpeed 本体（Megatron-on-NPU 适配层）无 nano 化，仅作概念映射（2026-10-02 更名：nano_mindspeed → nano-deepspeed，名实相符）。
- **Stretch（T2c）**：训练 MoE 配置（T1 的 nano MoE-FFN）——load balancing loss 落地，观察路由分布随训练变化；对照 MindSpeed/Megatron 专家并行（EP，expert parallelism）概念（阅读映射，不做真 EP）。

### T3 · nano-vllm（fork-and-modify）— 推理引擎 A
- 基座：nano-vllm fork（上游自带 PagedAttention 式 block manager + continuous batching scheduler + greedy sampling + xxhash prefix caching + TP + CUDA graph，~1.2k 行）——读懂基座是改造前提。
- 改造点：① 模型侧适配 T1 nano_model（按 C1 加载 safetensors + 按 C3 的 KV 组织声明接入 block manager 分池）；② 实现 **C2 server 契约**（`doc/contracts/server_api.md`，T1a 冻结；OpenAI 兼容 FastAPI /v1/completions——上游无 server，差异点）；③ /metrics 按 C2 schema 暴露（prometheus_client，T5 消费）；④ Dockerfile（cu130 torch 引擎镜像，T5/T6 部署用）。
- 关键点：block manager 按 T1 的 KV 组织声明分配——per-token（GQA）与 SWA 滑窗块走不同池（对齐 vLLM per-layer-type pool），MLA latent 与 KDA 状态矩阵作 stretch 观察。
- 验证：batch greedy decode 与朴素逐 token 参考实现输出一致；并发吞吐 > 串行。
- 源码映射：`repos/vllm` v1 scheduler / kv_cache_manager / block manager（生产对照）；基座 `nano-vllm/`（fork 本体）；FusedMoE / grouped GEMM（`repos/vllm` fused_moe 层，T1 MoE-FFN 的阅读映射——只读不实现）。
- 上游基座：**GeeeekExplorer/nano-vllm**（~1.2k 行，MIT；性能对标 vLLM；无 server——已列为改造点 ②）。
- **Stretch（T3b）**：CUDA graph decode（引擎执行层优化，非模型层）——torch.cuda.CUDAGraph 固定 shape decode capture + replay（nano-vllm 同款；vLLM v1 为 piecewise cudagraph），验证 = capture 前后 launch overhead 实测差。

### T4 · mini-sglang（fork-and-modify）— 推理引擎 B
- 基座：mini-sglang fork（上游自带 RadixCache + Chunked Prefill + Overlap Scheduling + TP，~5k 行，与 SGLang 架构同构）。
- 改造点：实现同一 **C2 server 契约**（与 T3 无代码依赖——契约即对齐，两引擎可并行开发）+ 按 C1 适配 T1 nano_model 权重 + Dockerfile（引擎镜像）。跨引擎一致性验证（同权重同 seed 与 nano-vllm 输出一致）在 VERIFY 阶段做，需 T3 已完成。
- 验证：shared-prefix 请求可观测地复用 radix 节点（打印命中）；同权重同 seed 下与 nano-vllm 输出一致。
- 源码映射：`repos/sglang` radix_cache.py / scheduler.py（生产对照）；基座 `mini-sglang/`（fork 本体）。
- 上游基座：**sgl-project/mini-sglang**（LMSYS 官方 nano 版；架构与 SGLang 同构；**风险**：其 JIT kernel 面向 Hopper，若 3050 Ti（SM86）不可运行，T4 退化为 folder 从零写——决策表已标）。

### T5 · nano-aibrix — 平台层（minikube K8s-native）
- 部署形态：整栈跑在 minikube（docker driver，`--gpus all`）——nano-vllm / mini-sglang 引擎 = Deployment（**默认 GPU pod**：resource request `nvidia.com/gpu: 1`（T0 time-slicing replica），镜像自建 cu130 torch；CPU-only 镜像保留为对比项），gateway = Deployment + Service；T3/T4 代码容器化。
- 内容：gateway（统一 OpenAI API 入口）+ engine registry（vllm/sglang 两种 adapter）+ routing 策略（round-robin vs prefix-aware）+ autoscaler（watch Prometheus 指标 → 调整 replicas，真实扩缩容 + scale-to-zero 演示）+ /metrics；gateway/autoscaler 自带 Dockerfile（镜像 = 交付单元）。T5 仅依赖 C2：引擎未就绪时可先对 **mock engine**（按 C2 的 stub，含假 /metrics）开发联调。
- autoscaler controller 用 informer/list-watch 模式实现——已学 K8s 组件知识（kube controller 的 list-watch client 模式）第一次落地。
- 监控：kube-prometheus-stack（Helm）——Prometheus 抓引擎/网关 /metrics，Grafana 看板（QPS、TTFT、queue depth、cache hit、replicas 曲线）。
- 资源备忘（2026-10-02 复审）：单机 minikube 瓶颈预计是 RAM 不是 VRAM——kube-prometheus-stack 安装时在 helm values 里压低 Prometheus/Grafana 的 resource request，避免挤占引擎 pod。
- 验证：shared-prefix 流量稳定路由到同一 engine；kill 一个 engine pod 后请求 failover；压测流量驱动 autoscaler 扩容 → 撤压后 scale-to-zero；GPU pod vs CPU pod 同负载吞吐对比（在 K8s 资源调度层面体会 device 差异）。
- 源码映射：`repos/aibrix` gateway / router / autoscaler（AIBrix 本身 K8s-native：CRD/Deployment/Service）。
- **T5c · nano-kvcache（2026-10-04 立项，root/017）**：KV cache 存储库（folder + 镜像，包名 `nano_kvcache`）——实现 T3b 的 `KVOffloadTier` Protocol（结构化子类型，不 import nano-vllm）：L1 = 进程内 dict + 驱逐（lru 必做，s3fifo 选做）；L2 = PVC 文件布局（文件名 = block hash，布局细节冻结为 **C6 契约**，落 `doc/contracts/kv_share_format.md`）。**引擎侧 offload 实现不在本 Topic**（归 T3 stretch）；对标：aibrix_kvcache（主，L1/L2/connector 分层）+ vllm `v1/kv_offload/`（最小公分母）+ LMCache（概念参照）。有意不做：远程介质（redis/infinistore）、独立 cache 服务进程、scheduler/worker 双侧状态机。nano 尺度：KV ~1KB/token（bf16），CPU RAM/PVC 可承载。LV1 独立可测（put/get/驱逐，无引擎无网关依赖）。
- **Stretch（T5b）**：PD 分离——nano-vllm 拆 P/D 两个 Deployment，gateway 两阶段路由（P prefill → 返回 KV transfer 参数 → D decode），对齐已学 disagg 概念（disagg_proxy_demo / PDController / XpYd）；KV 传输介质 = T5c 共享存储（aibrix SHFS 同构，P/D 无直连），gateway 侧另加前缀影子索引（prefix hash → pod，gateway 自 tokenize，引擎本地缓存为权威真相，影子过期优雅降级重算）。

### T6 · end-to-end demo — 声明式编排全链路
- deploy/ = K8s YAML manifests，无 python 胶水：namespace / 双引擎 Deployment+Service（nano-vllm、mini-sglang 镜像）/ gateway Deployment+Service（nano-aibrix 镜像）/ 压测 Job（引用 demos/ 构建的压测镜像，打 shared-prefix workload）/ ServiceMonitor + Grafana dashboard ConfigMap。
- demos/ = 测试脚本源码（压测工具 + Dockerfile → 压测镜像）；Python 在此仅作镜像源码，不做编排。
- 流程：构建全部镜像并 `minikube image load` → `kubectl apply -f deploy/`（或 `-k` kustomize）→ nano-deepspeed 训练 Job 产权重（或复用 T2 产出）→ 压测 Job 启动 → Grafana 实时观察路由决策、缓存命中、replicas 扩缩、吞吐指标。
- 产出：完整数据流图 + 每层边界说明（写回 doc/overview.md）+ 一套可复现的声明式部署（clone stack → apply 即复现）。

## 关键决策（默认值，可改）

| 决策点 | 默认 | 备选 |
|--------|------|------|
| 硬件 | GPU-first：RTX 3050 Ti Laptop 4GB，torch 2.9.1+cu130（2026-10-13 勘误，以 C4 冻结为准），bf16 可用（已实测） | CPU fallback，不改架构 |
| 部署形态 | T1/T3/T4 本机 in-process（开发迭代）；T2 训练作业与 T5 平台层跑 minikube（K8s-native，GPU 透传 + `nvidia.com/gpu` 扩展资源调度；选 minikube 非 kind：`--gpus all` 简单 + addons） | kind（更快，偏 CI，GPU 透传要额外 RuntimeClass 配置） |
| 监控 | kube-prometheus-stack（Helm）+ nano 组件自暴露 /metrics | OTel + Jaeger 请求级 trace（stretch） |
| T2 并行深度 | torch.distributed 双形态：本地单进程模拟 + minikube 双 pod 真分布式（gloo）；TP 列切/行切 + ZeRO stage 1/2；stage 3 / offload 不做 | 纯单卡 trainer（违反形态保真） |
| 引擎实现 | 双 fork 各自改造，以权重格式 + server 契约对齐，对比 scheduler/cache 层行为 | 全 folder 自写（放弃上游基座与作品集 commit 链） |
| 组件形态 | fork-and-modify：T2 nano-deepspeed / T3 nano-vllm / T4 mini-sglang；folder 自写：T1 nano-model / T5 nano-aibrix / T5c nano-kvcache / T6 deploy+demos | 全 folder；T4 若 SM86 跑不通 Hopper JIT kernel 则退化 folder |
| KV cache 形态（2026-10-04，root/017） | 进程内存储库（T5c 实现 T3b `KVOffloadTier` 接口）+ PVC 共享作 PD 传输介质（C6 格式契约）；gateway 只持影子索引与标记，不碰 KV 字节 | 独立 HTTP cache 服务（多一跳网络，nano 无需，违反 aibrix 实测形态） |
| 交付形态 | 全组件镜像化（各带 Dockerfile）；deploy/ = K8s YAML 声明式编排，压测 Job 引用 demos/ 构建的压测镜像；python 仅本地自测与镜像源码 | python 脚本编排（违反 cloud-native 目标） |
| 采样 | greedy only（验证确定性优先） | T6 后加 temperature/top-p |

## 与求职项目的映射

- nano-aibrix（gateway/routing/metrics/scale）↔ 项目② 模型 API 开发者平台
- nano-vllm / mini-sglang fork（scheduler/KV cache）↔ vllm-ascend 生态（项目③ 的 CI 被测物）
- fork-and-modify 的改进 commit 历史（ccijunk 名下公开可见）= 作品集证据
- 全栈视角 ↔ 项目① 在线学习 Notebook 平台背后的推理服务

## 流程纪律（project mode：复杂项目开发——新模式）

本仓库三种模式，定位互不相同：

| 模式 | 服务对象 | 产出 |
|------|---------|------|
| training-loop | 教学/教练对话 | 学习本身（诊断 → L1/L2/L3 → 验证） |
| building-loop | 训练系统本身（skills / scenarios / 教学素材） | 教学基础设施 |
| **project mode（本模式）** | **复杂工程项目开发（nano-ai-infra-stack）** | **nano 全栈代码本身，学习发生在开发过程中** |

project mode 纪律：**`.pi/skills/project-loop/SKILL.md` 为准**（已建 skill，AGENTS.md 规则 4 已接线）。摘要：

1. 每 Topic 四步（**线内一次一个 Topic，线间并行**——线 = 甘特图 section：root/train/variants/engine/platform，协议见 project-loop skill）：**设计**（`doc/topics/{topic}.md`：接口 + 验证标准 + 源码映射，先行）→ **实现**（代码 + assert/pytest，nano-* 独立可运行）→ **跑通**（按 C5 两级：LV1 容器内挂载 / LV2 minikube，禁止跳级；验证标准全过才算完）→ **记录+提交**（`impl-record/{track}/{n}_{topic}.md`，n = 该线目录最大编号 + 1，只记决策与意外；先记录后 commit，顺序不可反）。PLAN.md = root 线写域；线 agent 在自家记录声明完成，集成方批量回写甘特图。
2. 改动前先读该 Topic 设计文档。
3. 讲解属教学行为，按需触发 training-loop——支线工具，随时插拔，不占主循环。
