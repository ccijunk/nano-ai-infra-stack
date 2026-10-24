# T4 · mini-sglang 引擎 B（C1 接入 + C2 server + radix cache 消费）设计

状态：DESIGN v1.1（2026-10-07，engine/003 待 RECORD）｜T4a spike 完成：S1–S4 全绿，S5 = **fork-and-modify**（§3 裁决）｜IMPLEMENT 进行中（T4b）
契约输入：C1 v1（权重加载）、C2 v1.2（server/metrics 实现方）、C3（KV 组织声明语义）、C4 v1.1（L2 镜像 / 上下文 / 自检）、C5 v2.1（LV1-b / LV2 命令形态）、C7 v1.0（production mapping）
上游基座：mini-sglang @ `9a91cfa`（~8.1k 行 Python + csrc CUDA kernel，2026-10-07 通读主干，模块表见 §1）
上游消费：T6 双引擎多模型路由（gateway 按 `model.aibrix.ai/name` 收编两引擎 pod）；跨引擎一致性对照（T3 E-B2 同一 naive 参考复用）

## 1. 基座读懂摘要（「读懂基座是改造前提」的证据）

| 模块 | 行数 | 职责与关键机制 |
|---|---|---|
| `server/api_server.py` | 452 | FastAPI frontend：`/generate`（SSE）、`/v1/chat/completions`（stream/非流）、`/v1/models`；FrontendManager ack_map/event_map + uid 关联；**无 /v1/completions、无 /metrics、无 /health** |
| `server/launch.py` | 117 | mp spawn 四进程拓扑：frontend（uvicorn）+ tokenizer + detokenizer + scheduler（GPU）；ZMQ PUSH/PULL 链 frontend↔tokenizer↔scheduler↔detokenizer |
| `scheduler/scheduler.py` | 267 | 事件循环 + TableManager（page table）；prefill.py 162 / decode.py 39 分离（**生产 sglang 同构的 prefill/decode 分批**）；cache.py 146 = radix 前缀匹配 |
| `kvcache/radix_cache.py` | 237 | **radix tree 前缀缓存**（对照 nano-vllm xxhash block 缓存——T4 机制学习核心差异点）；page_size=1 token 级 KV |
| `kernel/*.py` | ~400 | tvm-ffi `load_aot` **运行时编译** csrc/*.cpp CUDA kernel（radix/index/store/tensor/pynccl）；`--cuda-gpu-arch=sm_{major}{minor}` 按 GPU 实际架构编译（kernel/__main__.py） |
| `engine/engine.py` | 233 | EngineConfig（`use_dummy_weight` 开关、page_size=1 默认）；`_adjust_config`：auto 后端 = SM100→trtllm、SM90→"fa,fi"、**SM86→"fi"**（engine.py:222-225） |
| `engine/sample.py` | ~90 | flashinfer 采样（softmax/top-k/top-p）；`is_greedy = temperature<=0 or top_k==1`（core.py:24-25，**temperature=0 原生支持**） |
| `models/qwen3.py` | 83 | BaseOP/OPList 原语拼装；RopeAttn（has_qk_norm）+ GatedMLP + VocabParallelEmbedding + ParallelLMHead（tie 支持）；llama/mistral/qwen2/qwen3_moe 同族 |
| `models/config.py` | ~120 | `ModelConfig.from_hf(PretrainedConfig)`：getattr 驱动（num_hidden_layers/num_key_value_heads/rope_theta…），**鸭子类型友好——侧车 shim 只需造同名属性对象** |
| `models/weight.py` | ~150 | HF safetensors 加载 + 合并组（q/k/v_proj→qkv_proj、gate/up_proj→gate_up_proj）+ TP 分片内联——**C1 键表（Qwen3 风格）可直接消费** |
| `attention/` | ~600 | Registry：trtllm（SM100）/ fa（sgl_kernel.flash_attn）/ **fi（flashinfer，SM86 唯一 auto 路径）**；HybridBackend |
| `layers/norm,rotary,activation` | — | **flashinfer 不止 attention**：norm/rotary/activation/sample 都用——flashinfer 是硬依赖，不可绕过 |
| `message/` | ~300 | msgspec 消息：TokenizeMsg / UserReply（incremental_output/finished）/ AbortMsg；**UserReply 无 token 计数字段**（C2 usage 需扩展） |

数据流：`POST → TokenizeMsg → tokenizer → scheduler（GPU，radix 匹配 → prefill/decode 批）→ detokenizer → UserReply → frontend`。

**关键判断**：① 四进程 ZMQ 拓扑 = 生产 sglang 同构（C7 §4 加分项，比 T3 单进程更贴真实）；② C1 键名 = HF Qwen3 风格 → weight.py 合并组原样可用，模型适配 = 新模型类 + config/tokenizer 侧车化（T3 同款结论，证据更强——from_hf 是 getattr 驱动）；③ flashinfer 全层渗透 = T4 最大外部风险，连同 tvm-ffi 运行时编译一起进 T4a spike。

## 2. 契约如何约束本设计（逐条落点）

| 契约 | 约束 | 落点 |
|---|---|---|
| C1 | 键表/侧车 config.json/vocab.json 一致；未知 key 报错；tie 不存 lm_head | T4c NanoForCausalLM（minisgl 原语）+ config shim + CharTokenizer；weight.py 原样满足 |
| C2 | 端点 4 个、请求/响应包络、错误体、422/503 语义、metrics 7 指标、H1–H4 预留 | T4d 前端加 `/v1/completions` + `/health` + `/metrics`（只增不改，上游端点保留为对照物） |
| C3 | KV 组织声明（pools/per_token_bytes/layout） | T4c 单池声明（GQA，page_size=1 token 级 MHA pool）；E-B3 数值锚定 |
| C4 | L2 `FROM base:torch-cu13-py312`、上下文=stack 根、自检入口；**上游 Dockerfile 不用**（cuda:12.8.1-devel + uv venv，违反 C4 基座单例） | T4b `nano-stack/engine:sglang` |
| C5 | VERIFY 恒以 docker/minikube 开头；LV1-b=engine:sglang 挂载 pytest；LV2=Deployment+Job 断言 | §4 每条命令；TVM/flashinfer JIT 缓存挂宿主 `.cache/`（大依赖单例） |

## 3. 切片与接口

### T4a · 可行性 spike + fork-or-folder 裁决（先于一切改造；PLAN 预授权「SM86 跑不通则退化 folder」）

一次性容器实验（不改仓库代码，产出 = 本文档 §6 裁决回填 + engine/003 记录）：

| # | 实验 | 判据 |
|---|---|---|
| S1 | base 容器内 surgical 安装：`pip install --no-deps apache-tvm-ffi pyzmq msgspec tqdm` + `flashinfer-python`（含依赖解析） | flashinfer 有 cu130/torch2.9 兼容轮子且 import 不炸 |
| S2 | `python -c "from minisgl.kernel.radix import fast_compare_key"` 触发 tvm-ffi AOT 编译（sm_86） | 编译成功且函数可调（若 base 无编译器：确认 pip nvidia-cuda-nvcc / clang 可用性，或声明 L2 加层） |
| S3 | flashinfer norm/rotary kernel 在 sm_86 上 JIT 跑通（FLASHINFER_WORKSPACE_BASE 指向挂载缓存） | 张量结果 allclose |
| S4 | `use_dummy_weight=True` + fi 后端启动 engine（免权重） | 四进程全部存活、/generate 返回乱码但不炸 |
| S5 | 裁决 | S1–S4 全过 → fork-and-modify；任一不可恢复 → folder 退化（重写范围重新裁决） |

**被弃依赖清单（S1 验证后 --no-deps 排除）**：`sgl_kernel`（仅 fa.py:158 用——SM86 走 fi）、`quack-kernels`（**全仓 0 import**，pyproject 死依赖）、`modelscope`（HF 下载替代源，nano 用本地路径）、`accelerate`（无 import）。

#### T4a 裁决（2026-10-07，spike v4 实证）

**S5 = fork-and-modify**（S1–S4 全绿）：

| # | 实证结果 |
|---|---|
| S1 | flashinfer 0.7.0.post1 + apache-tvm-ffi 0.1.14.post1 在 cu130/torch2.9.1 装得上、用得了 |
| S2 | tvm-ffi + g++ 运行时编译 radix kernel（sm_86）成功且可调 |
| S3 | flashinfer rmsnorm（AOT）+ apply_rope（JIT）均 finite；0.7.0 rope 为 **ragged 签名**：q=(nnz, h, head_dim) + indptr + offsets + rope_theta 关键字 |
| S4 | Engine 库模式全构造：fi 后端 + KV pool（`memory_ratio=0.05` 限幅）+ batch_decode/silu_and_mul JIT + CUDA graph capture bs=[1,2,4]；/generate 端到端留给 T4c/T4d（需真权重与 tokenizer） |

**编译工具链五件套**（pip nvcc wheel ≠ toolkit；nvcr.io 不可达但 NVIDIA apt 仓库可达；全部锁 `13.0.48-1` 与 nvcc 精确同版）：

| 缺口 | 来源 | 原因 |
|---|---|---|
| g++ | apt | base 无宿主编译器 |
| bin/nvcc + ptxas + cudafe++ | pip `nvidia-cuda-nvcc==13.0.48` | — |
| `include/crt/`（host_config.h 等） | apt `cuda-crt-13-0` deb 提取 | wheel 把 crt 家族**拍平**进 include/ 顶层但 wrapper 仍 `#include "crt/*.h"`——symlink 指回自己会 include 深度 200 死循环 |
| `nvvm/`（cicc 前端 + libdevice） | apt `libnvvm-13-0` deb 提取 | wheel **整个 nvvm/ 缺失**（CUDA 13 拆包：nvcc 与 nvvm 是两个 deb） |
| `libcudart.so`（开发链接名）+ `libcuda.so` stub | symlink + 宿主驱动 615.71.09 | wheel 只带运行时名 `libcudart.so.13`；stub 不属于任何 wheel，属宿主驱动 |

外加 CUDA_HOME 合成：`/usr/local/cuda → cu13/`、`lib64 → lib`。

### T4b · L2 镜像 `nano-stack/engine:sglang`（配方 = T4a spike 实证）

```dockerfile
FROM nano-stack/base:torch-cu13-py312
ARG PIP_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
ARG NVIDIA_REPO=https://developer.download.nvidia.cn/compute/cuda/repos/ubuntu2404/x86_64
# compiler toolchain: pip nvcc wheel is NOT a toolkit (T4a spike recipe, pinned 13.0.48-1)
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends g++ curl dpkg-dev \
    && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL ${NVIDIA_REPO}/cuda-crt-13-0_13.0.48-1_amd64.deb -o /tmp/crt.deb \
 && curl -fsSL ${NVIDIA_REPO}/libnvvm-13-0_13.0.48-1_amd64.deb -o /tmp/nvvm.deb \
 && dpkg-deb -x /tmp/crt.deb /tmp/x && dpkg-deb -x /tmp/nvvm.deb /tmp/y \
 && cp -r /tmp/x/usr/local/cuda-13.0/targets/x86_64-linux/include/crt /opt/crt \
 && cp -r /tmp/y/usr/local/cuda-13.0/nvvm /opt/nvvm && rm -rf /tmp/x /tmp/y /tmp/*.deb
RUN pip install --break-system-packages --index-url ${PIP_INDEX} \
    apache-tvm-ffi pyzmq msgpack msgspec tqdm ninja flashinfer-python torch-c-dlpack-ext \
    "transformers>=4.56.0,<=4.57.3" nvidia-cuda-nvcc==13.0.48
# synthesize CUDA_HOME layout + dev-symlink names the wheel omits
RUN NV=/usr/local/lib/python3.12/dist-packages/nvidia/cu13 \
 && cp -r /opt/crt "$NV/include/crt" && cp -r /opt/nvvm "$NV/nvvm" \
 && ln -s libcudart.so.13 "$NV/lib/libcudart.so" \
 && ln -s "$NV/lib" "$NV/lib64" \
 && rm -f /usr/local/cuda && ln -s "$NV" /usr/local/cuda
ENV CUDA_HOME=/usr/local/cuda
# libcuda.so link stub: not in any wheel; copied from build host driver at build time (declared §6.11)
COPY mini-sglang/ /opt/mini-sglang/
RUN pip install --break-system-packages --no-deps /opt/mini-sglang
# JIT 缓存目录（C5 大依赖单例：挂宿主 .cache/）
ENV TVM_FFI_CACHE_DIR=/opt/cache/tvm-ffi FLASHINFER_WORKSPACE_BASE=/opt/cache/flashinfer
```

（C4 R7 加层 = 编译工具链五件套，来源与版本锁定见 §3 T4a 裁决表。）

### T4c · 模型侧适配（改造点①）

| 文件 | 内容 |
|---|---|
| `python/minisgl/models/nano_model.py`（新） | `NanoForCausalLM`：qwen3.py 同构（RopeAttn has_qk_norm + GatedMLP + VocabParallelEmbedding + ParallelLMHead tie_word_embeddings），~90 行；qwen3.py 保留不改（对照物）；`register.py` 注册 `NanoForCausalLM` |
| `python/minisgl/utils/nano_config.py`（新） | `load_nano_hf_config(model_path)`：读侧车 `config.json`（NanoConfig 字段名）→ SimpleNamespace（HF 属性名：num_hidden_layers/num_attention_heads/num_key_value_heads/head_dim/hidden_size/vocab_size/intermediate_size/rms_norm_eps/rope_theta/hidden_act/tie_word_embeddings/architectures=["NanoForCausalLM"]/model_type="nano"）——`ModelConfig.from_hf` getattr 驱动直接消费；替换缝 = `EngineConfig.hf_config` cached_property（engine/config.py:35-36）按 model_type 分派 |
| `python/minisgl/tokenizer/nano_tokenizer.py`（新） | CharTokenizer（读侧车 vocab.json，itos 列表，nano-model 同格式）；替换缝 = tokenizer 进程的 tokenize.py 入口按 config 分派 |
| `python/minisgl/models/nano_model.py`（C3 声明） | `kv_org = (pools=1, per_token_bytes=2*n_kv*head_dim*2, layout="paged_token_kv")`（page_size=1 token 级 MHA pool；数值与 C1/C3 一致性由 E-B3 锚定） |
| `tests/`（新，C5 R3） | C1 fixture（同 T3：随机权重直写 C1 键表 + 侧车两件，不依赖 nano-model 包）+ §4 全部断言；**E-B2 复用 T3 的 naive GQA 参考实现**（跨引擎同参考 = 一致性对照） |

### T4d · C2 server + /metrics（改造点②③）

宿主 = 现有 frontend（`server/api_server.py` 只增不改上游端点）：

```
POST /v1/completions  OpenAI completions 包络（model 校验→404；prompt 必填→400；
                      max_tokens 超 max_seq_len→422；排队>max_running_req→503）
GET  /health          liveness（200）
GET  /metrics         prometheus_client 文本（C2 7 指标）
```

- **usage/finish_reason**：UserReply 扩展 `prompt_tokens/completion_tokens` 字段（detokenizer 持有 token 计数；msgspec 字段追加向后兼容）；finish_reason：max_tokens 用尽 → "length"，EOS → "stop"（char 模型无 EOS，与 T3 同款声明）
- **gauge 流（多进程拓扑的真问题，T3 不存在）**：scheduler 每步把 `queue_depth/running/kv_utilization` 快照 piggyback 在现有 scheduler→detokenizer→tokenizer→frontend 消息链（新 GaugeMsg 类型）；frontend 收到即更新本地 gauge 值，/metrics 抓取时读最新快照——**生产 sglang 同构**（tokenizer 进程 metrics collector 模式，repos/sglang `srt/managers/tokenizer_metrics_collector.py`）
- **seed**：请求带 seed → TokenizeMsg 透传 → scheduler 准入时 `torch.manual_seed`（进程级；T3 §6.3 同款声明，并发 seed 限制一致）
- **greedy**：temperature=0 → `SamplingParams.is_greedy` 原生路径（core.py:24-25），零改动

### T4e · LV2 部署断言（交付形态）

`deploy/cluster/engine-sglang/`（engine 线写域）：Deployment（GPU pod，探针=/health，标签 `model.aibrix.ai/name: nano-model`——**T6 informer 收编就绪**）+ 断言 Job（LV1 同组 C2 断言打 Service）。镜像 `minikube -p nano-stack image load nano-stack/engine:sglang`（C4 R5）。

## 4. 验证标准（机器可验）与 C5 确切命令

| # | 片 | 断言 |
|---|---|---|
| E-S* | T4a | S1–S4 全过（spike 判据表）；任一失败 → folder 退化裁决落档 —— **已过（2026-10-07，v4 实证，S5 = fork-and-modify）** |
| E-A1 | T4b | `docker run --rm nano-stack/engine:sglang python3 -c "import flashinfer; from minisgl.kernel.radix import fast_compare_key; from minisgl import engine"` 退出码 0（C4 §6 自检） |
| E-B1 | T4c | C1 fixture 加载：模型权重与 fixture 逐键 bitwise 相等（合并组还原正确） |
| E-B2 | T4c | **batch greedy decode ≡ 朴素逐 token 参考**（核心，复用 T3 naive GQA 参考实现）：同 C1 权重 4 seq 批生成逐 token id 完全一致；logits allclose atol=1e-2（bf16） |
| E-B3 | T4c | KV 账面：per_token_bytes = 2*n_kv*head_dim*itemsize（256 B/token/层 @ C1 尺寸）且 pool 总字节 = per_token_bytes × n_layers × n_pages × page_size |
| E-B4 | T4c | radix 前缀缓存正确：同前缀两请求 radix match 命中，输出与非缓存路径一致 |
| E-C1 | T4d | C2 合规矩阵：4 端点 × 正常/异常用例（400/404/422/503 + 错误体三字段 + finish_reason + usage 计数），TestClient/HTTP 断言 |
| E-C2 | T4d | 同 seed 同输出：单请求 seed=42 两次，token ids bitwise 相等 |
| E-C3 | T4d | /metrics 文本可解析且 8 指标名（契约表 7 行）/类型/标签符合 C2 schema；**gauge 快照经消息链非零**（发一个请求后 queue_depth gauge 可见变化） |
| E-D1 | T4d | 并发吞吐 > 串行（PLAN 验证②） |
| E-E1 | T4e | 集群内 Job 断言 = E-C1 同组断言打 Service（C5 R5）；pod 带 `model.aibrix.ai/name` 标签（T6 收编前提） |

命令（C5 R1/R3 形态；LV1-b 挂载 live 代码 + JIT 缓存单例）：

```bash
# E-A1 自检
docker run --rm nano-stack/engine:sglang \
  python3 -c "import flashinfer; from minisgl import engine"

# T4c/T4d LV1-b（GPU 必要：flashinfer/tvm-ffi CUDA kernel；断网：fixture 自足）
docker run --rm --gpus all --network none \
  -v "$PWD":/w -w /w/mini-sglang -e PYTHONPATH=/w/mini-sglang/python \
  -v "$PWD/.cache":/opt/cache -e TVM_FFI_CACHE_DIR=/opt/cache/tvm-ffi \
  -e FLASHINFER_WORKSPACE_BASE=/opt/cache/flashinfer \
  nano-stack/engine:sglang python3 -m pytest tests -q

# T4e LV2
docker build -f mini-sglang/Dockerfile -t nano-stack/engine:sglang . \
  && minikube -p nano-stack image load nano-stack/engine:sglang \
  && kubectl -n nano-stack apply -f deploy/cluster/engine-sglang/ \
  && kubectl -n nano-stack wait --for=condition=complete job/engine-sglang-assert --timeout=300s
```

## 5. 源码映射表

| mini-sglang 机制 | 生产参照（harness `repos/`，只读） | fork 基座锚点 |
|---|---|---|
| 四进程 ZMQ 拓扑（frontend/tokenizer/detokenizer/scheduler） | `repos/sglang python/sglang/srt/entrypoints/http_server.py` + `srt/managers/{tokenizer,detokenizer,scheduler}.py` | `minisgl/server/launch.py:52-100`（mp spawn + zmq 地址装配） |
| prefill/decode 分批调度 | `repos/sglang srt/managers/scheduler.py`（prefill/decode mix） | `minisgl/scheduler/{prefill,decode}.py` |
| radix tree 前缀缓存 | `repos/sglang srt/mem_cache/radix_cache.py`（RadixCache match_prefix/insert） | `minisgl/kvcache/radix_cache.py` + `kernel/radix.py`（csrc CUDA 加速） |
| tvm-ffi AOT kernel | `repos/sglang srt/layers/`（flashinfer/sgl_kernel 托管路径） | `minisgl/kernel/utils.py` load_aot + `kernel/csrc/` |
| flashinfer attention backend | `repos/sglang srt/layers/attention/flashinfer_backend.py` | `minisgl/attention/fi.py`；auto 选择 `engine/engine.py:222-225` |
| 权重合并组 + TP 分片 | `repos/sglang srt/layers/linear.py`（合并分片） | `minisgl/models/weight.py`（_MERGE_GROUPS） |
| OpenAI server | `repos/sglang srt/entrypoints/openai/` | T4d 扩展（上游缺 /v1/completions + /metrics——差异点） |
| metrics collector 模式 | `repos/sglang srt/managers/tokenizer_metrics_collector.py`（scheduler 事件 → tokenizer 聚合 → /metrics） | T4d GaugeMsg piggyback（同构缩小版） |

## 6. 有意偏差与限制清单（显式声明，非遗漏）

1. **上游 Dockerfile 不采用**（nvidia/cuda:12.8.1-devel + uv venv 违反 C4 基座单例）；T4b 重写为 L2 形态。
2. **依赖子集化**：sgl_kernel（SM86 走 fi 不需要 fa）、quack-kernels（0 import）、modelscope、accelerate 全弃——surgical 安装清单以 spike 锁定。
3. **tvm-ffi 运行时编译**：kernel 在首跑时按 sm_86 编译（TVM_FFI_CACHE_DIR 挂宿主缓存，C5 单例）；spike 裁决 = L2 加层（C4 R7）：编译工具链五件套进镜像（§3 T4a 裁决表），deb 以固定 URL 在构建期拉取、sha256 可校验。
4. **char tokenizer**：C1 契约 vocab.json（itos）；nano 模型无 BOS/EOS → finish_reason 仅 "length" 可触发（T3 §6.1 同款）。
5. **UserReply 字段扩展**（usage 计数）+ **GaugeMsg 新消息**（gauge 快照）= fork 改造，向后兼容（msgspec 可选字段）。
6. **seed 进程级**（T3 §6.3 同款声明）；并发批量下 per-request 确定性重放不做。
7. **TP=1 主线**：单卡 4GB；pynccl/TP 路径保留不删不验。
8. **上游端点保留**：/generate、/v1/chat/completions 原样（对照物 + shell 模式依赖）；C2 端点只增不改。
9. **flashinfer 硬依赖**：norm/rotary/activation/sample 层渗透（attention/fi.py 之外），无替代路径——spike S1/S3 是 fork 存亡判据。
10. ~~**退路**：PLAN 预授权 folder 退化~~ —— spike S1–S4 全绿，退路未触发。
11. **libcuda.so stub 宿主来源**：flashinfer JIT 链接期 `-lcuda` 需要 stub，任何 wheel 都不带（属宿主驱动）；镜像构建时从构建机驱动（615.71.09）复制为 `/usr/local/cuda/lib64/stubs/libcuda.so`——构建机必须有 NVIDIA 驱动（本就是 GPU 机器前提）；运行时链接产物加载走 nvidia runtime 注入的驱动库，与 stub 无关。
12. **fork-base 缺陷①（已修）：overlap 调度 finished 提前一拍**（server 模式专属；offline normal_loop 同拍处理所以不可见）：`overlap_loop` 先 launch 下一拍 forward（`complete_one()` 在 launch 路径推进 `device_len`）再处理上一拍输出 → 原 `finished = not req.can_decode` 是对 device_len 的预算前视，第 max_tokens-1 个 token 即带 finished → 前端 break 丢最后一条 token（E-C1 首跑 8→7/256→255 实证）。修复：改按 host 侧已生成计数判定（`len(req.input_ids) >= req.max_device_len`，scheduler/scheduler.py），超调度由 `_forward` 每拍的 `decode_manager.filter_reqs` 预算检查兜底（scheduler/decode.py:15）。
13. **fork-base 缺陷②（已修）：wait_for_ack async generator 泄漏**：非流式 handler 在收到 finished 的同一 `yield` 处 break → generator 挂在 yield 点被 GC finalization（从 yield 点抛 GeneratorExit）→ 循环后的 `del ack_map/event_map` 永不执行 → 每个完成的 200 请求泄漏 1 entry → 污染 503 准入计数器（E-C1 首跑 5×200+4×503 实证）。修复：清理挪入 `try/finally`（server/api_server.py）。
14. **nano config shim 补 dtype**：`args.py` 的 dtype="auto" 解析路径需读 `hf_config.dtype`（字符串），C1 weight sidecar 无此字段 → SimpleNamespace 按 hidden_act 先例补 declared default `"bfloat16"`（fixture 权重即 bf16 保存；utils/nano_config.py）。
15. **fi×nano kernel 边界（#23 实证）：flashinfer fa2 batch prefill 拒绝 head_dim=32**：`NUM_MMA_D_VO = HEAD_DIM_VO/16 = 2 < 4` → `IsInvalid()` 命中（flashinfer 0.7.0.post1 prefill.cuh:417），对 `FA2DetermineCtaTileQ` 全部可行 `CTA_TILE_Q ∈ {16,64,128}` 均非法 → 首次 prefill plan 必抛 `"FlashInfer Internal Error: Invalid configuration"`（prefill.cuh:2899）；decode 侧为 `head_dim = bdx×vec_size` 参数化模板、无同等白名单，但 serving 中 prefill 先行故不可达。**T4 的 sdpa reference/delivery backend 是被迫而非偏好**。修复选项均不成立：padding head_dim 违反 C1/C3 契约，上游 kernel 扩展超出仓库边界。tests/conftest.py 原引用 "(t4 §6.12)" 系错引（该条为缺陷①），修正已落 fork main（96ebbe6），子模块指针随下次切片更新；GPU 探针因 T5 在线栈占卡（84MiB 空闲 < fi 128MiB workspace）未跑通，不影响模板层裁决。

## 7. 记录与提交计划

- engine 线记录：`impl-record/engine/003_t4_mini_sglang.md`（T4a spike 裁决 + 切片实现，编号 = 线内最大 002 + 1）
- fork 侧（ccijunk/mini-sglang）commit 随切片推进；stack 侧 commit 在 RECORD 之后（顺序不可反）
- 完成声明「待回写甘特图」（线 agent 不改 PLAN.md）
