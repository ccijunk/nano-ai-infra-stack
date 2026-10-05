# engine/001 · T3 nano-vllm 开线——T3a 镜像 / T3b 模型适配 / T3c C2 server / T3e LV2 部署

- 日期：2026-10-04 ~ 2026-10-05
- 线：engine（T3），四个切片一份记录（T3d · SWA 多池独立成 record）
- 触发：用户指令 "i want you to start the engine part"；DESIGN `doc/topics/t3_nano_vllm.md` v1.1 sign-off 后按切片实施
- 前置：C1/C2 契约（root 线冻结）、C4 镜像契约 v1.1（L1 base 已建）、C5 验证契约 v2.1、L1 base 镜像 `nano-stack/base:torch-cu13-py312`

## 变更（按切片）

### T3a · L2 镜像（`nano-vllm/Dockerfile`）
- `FROM nano-stack/base:torch-cu13-py312`；pip 层装 transformers(4.56–4.57.3)/xxhash/einops/fastapi/uvicorn/prometheus_client（TUNA 镜像 + `--retries 10 --timeout 180`）
- flash-attn 层：Astral cu130 索引 + **local version 全串 pin** `flash-attn==2.8.3.post1+cu.13.0.torch.2.9` + `--no-deps`（见教训 1）
- `COPY nano-vllm/ /opt/nano-vllm/` + `pip install --no-deps /opt/nano-vllm`；运行期工具链层 `gcc + python3.12-dev`（见教训 2，**不需要 g++**）
- `.dockerignore` 增加性排除 `!nano-vllm/README.md`（pyproject `readme` 声明缺文件会让 pip 本地安装失败）

### T3b · 模型侧适配（引擎核心 scheduler/block_manager/loader 零改动）
- `config.py`：`SidecarConfig` dataclass（HF 风格字段 + `from_json` 读侧车 config.json，短名→HF 映射）；`Config.hf_config` 属性名保留，删除 transformers AutoConfig 依赖
- `char_tokenizer.py`：`CharTokenizer`（vocab.json `{"itos":[...]}`；`eos_token_id=None` → char 模型无 EOS，finish_reason 仅 "length"，C2 偏差①）
- `models/nano_model.py`：`NanoForCausalLM` 全家（Attention=QKVParallelLinear+q/k_norm+get_rope；MLP=MergedColumnParallelLinear+SiluAndMul+RowParallelLinear）；`packed_modules_mapping` 与 qwen3 完全一致（C1 键名即 HF Qwen3 风格 → weight_loader 原样复用）；`kv_org` 声明（pools=1，256 B/token/层）
- `sampling_params.py`：`temperature >= 0`（原 `> 1e-10` 断言拒绝 0，违反 C2 greedy 语义）
- `sampler.py`：greedy 分支（temperature=0 → `logits.argmax`，不进 Gumbel 采样路径）+ nucleus 截断（top_p，C2 收字段基座未实现；`top_p=0` 等效贪心）+ 去 `@torch.compile`（数据依赖分支）
- `kv_offload.py`：`KVOffloadTier` Protocol（`put/get/capacity_bytes`）+ `BlockManager` 构造期 `tier=None` 参数位——用户裁决 "define the interface first, left it to T3b"；接缝语义：preput 时 tier 存在则 put、重调度 get 命中恢复/未命中 recompute；主线零行为变化（seam 测试锚定）
- `llm_engine.py`/`model_runner.py`：CharTokenizer 接线（`config.eos = -1` 兜底）、`NanoForCausalLM` 挂载、`LLMEngine.exit()` 幂等化
- `tests/`：`reference_model.py`（fp32 朴素 GQA 参考，chunk 对半 RoPE 同引擎约定）、`c1_fixture.py`（C1 fixture 生成器单一事实源）、`conftest.py`、`test_t3b.py`（E-B1 bitwise 加载 / E-B2 batch≡serial≡参考（decisive 步 gap≥5e-2 前置）/ E-B3 KV 账面 / E-B4 前缀缓存 num_cached_tokens==256 / seam）

### T3c · C2 server（`nanovllm/server.py`，~200 行包装层）
- 执行模型：FastAPI handler 入队（`threading.Lock` + `Event` 回填）→ 引擎线程 step 循环 continuous batching
- 错误语义：400 字段子集校验（pydantic `extra="forbid"`）/ 404 `model_not_found` / 422 `context_length_exceeded` / 503 `engine_overloaded`（`max_waiting_seqs` 上限）
- metrics：7 个 `nano_*` 指标（counter/histogram 服务层记账；gauge 抓取时从 scheduler/block_manager 现读）；engine+model 双标签
- `tests/test_t3c.py`：E-C1 合规矩阵 / E-C2 同 seed 同输出 / E-C3 metrics schema / E-D1 并发吞吐>串行

### T3e · LV2 部署断言（`deploy/cluster/engine/`，engine 线写域）
- `01-model-pvc-loader.yml`：PVC + loader Job 跑 `tests/c1_fixture.py /data/model`（裁决⑥ loader 写 PVC，幂等 skip-if-exists）
- `02-deployment.yml`：engine pod（GPU limit 1，PVC 只读挂 /data），`python3 -m nanovllm.server`（`__main__` 入口新增），/health 探针
- `03-svc-assert-job.yml`：Service 8000 + 断言 Job——**无 GPU**（纯 HTTP，不占 time-slice 名额），`NANO_BASE_URL=http://engine-svc:8000` 复用 LV1 同组断言（C5 R5）
- `test_t3c.py` fixture 重构：`NANO_BASE_URL` 已设时不建本地 engine，直接打远程 Service；503 测试在集群模式 skip（见决策⑤）

## 决策

| # | 决策 | 依据 |
|---|---|---|
| ① | 模型适配 = 新模型类 + 侧车化，不动 loader/scheduler/block_manager | C1 键名 = HF Qwen3 风格（T1a 有意设计）→ `packed_modules_mapping` 原样可用 |
| ② | flash-attn 全串 pin；`--no-deps` 防 pip 解析依赖时顶掉 base 的 torch pin | E-A1 实测：短串 → pip 选 torch.2.14 变体 → `undefined symbol`（PEP 440 local version 排序 2.14>2.9 陷阱） |
| ③ | 保留 `@torch.compile` 基座语义，镜像补 `gcc + python3.12-dev` 而非禁 compile | triton C launcher 首调即编；改后端会改引擎出货语义；g++ 仅 inductor CPU codegen 需要（engine 全 CUDA 张量不触发） |
| ④ | `KVOffloadTier` 仅 Protocol + 参数位，实现不排期 | 用户裁决 "define the interface first, left it to T3b"；生产锚点 vLLM `KVConnectorBase_V1` / SGLang HiCache |
| ⑤ | 503 触发测试 LV1-only，集群模式 skip 并在此记录 | 503 需内省本地 service 注入 `max_waiting_seqs=0`；集群泛洪触发是时序竞态，不做 flaky 测试 |
| ⑥ | LV2 模型供给 = loader Job → PVC，消费端只读挂 | C5 裁决⑥；不 COPY 数据进镜像（§0 反例） |
| ⑦ | top_p nucleus 截断补进 Sampler；`top_p=0` 等效贪心 | C2 收字段但基座未实现；默认 1.0 走原路径，E-B2 确定性不受影响 |

## 验证

- **E-A1**（镜像自检）：`import flash_attn` + torch/FA CUDA 互通 + engine 自 import——绿（修正 pin 后）
- **LV1-b**（C5 标准命令，`--network none` + 挂载 live 代码）：**22 passed**（E-B1..B4 + seam + E-C1..C3 + E-D1）
- **E-E1**（LV2）：loader Job Complete → Deployment ready 14s → 断言 Job `Complete`，pytest **16 passed, 1 skipped**（决策⑤）
- 集群内 metrics 抓取佐证：7 指标全数活跃（22 请求 TTFT p50≈5ms / TPOT≈5ms，gauge 归零态）

## 教训

1. **flash-attn 预编译 wheel 必须全串 pin local version**：cu13 索引同版本挂 6 个 torch 变体；pip 对 `==2.8.3.post1` 匹配时忽略 `+` 后缀（PEP 440），再按 local version 段数值排序挑"最大"（torch.2.14）→ 该 `.so` 的 57 个 c10 未解析符号对着 2.14 头文件生成，在 torch 2.9.1 的 libtorch 上动态链接失败。写全串 = PEP 440 逐字全等语义
2. **engine 线运行期依赖 C 工具链，train 线不需要**：手写 `@triton.jit` store_kvcache + 4 处 `@torch.compile` 首调即编 C launcher（需 gcc + Python.h）；train 线纯 eager、kernel 全在 wheel 内。镜像依赖不对称的根源
3. **`.dockerignore` 能弄坏 pip 本地安装**：`*.md` 全排除会抽走 pyproject `readme` 声明的文件；加性排除 `!路径` 修复
4. **pip 镜像源超时要显式 `--retries/--timeout`**：层缓存失效后 pip 重跑即超时（root/012 教训在 L2 层重演）
5. **R3 在 LV2 不适用要显式重建**：LV2 无挂载、用镜像内代码——改 `server.py`/`tests/` 后必须重建 + `minikube image load`，否则集群跑的是旧代码（本次重建后 E-E1 才绿）
