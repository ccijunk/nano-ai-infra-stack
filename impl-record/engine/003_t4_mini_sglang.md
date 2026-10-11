# engine/003 · T4 mini-sglang 引擎 B（C1 接入 + C2 server + LV2 部署）

- 日期：2026-10-12（T4a spike 起 2026-10-07）
- 线：engine（T4），单 topic 单记录
- 触发：用户指令 "go ahead the task"；DESIGN `doc/topics/t4_mini_sglang.md` v1.1 sign-off 后实施
- 前置：C1 weight contract（T2 sign-off）、C2 server contract v1.2（server_api.md sign-off）、C4 image contract v1.6、C5 verify contract v2.1、T3 主线交付态（engine/001/002）

## 变更（按切片）

### T4a · 可行性 spike（E-S*）
- S1–S4 全过（2026-10-07，v4 实证）：flashinfer 0.7.0.post1 在 SM86（4090）可跑通 norm/rotary/activation/sample 全渗透路径；裁决 **fork-and-modify**，PLAN 预授权的 folder 退路未触发（design §6.10 划线存档）

### T4b · L2 镜像 `nano-stack/engine:sglang`（E-A1）
- 上游 Dockerfile 不采用（nvidia/cuda:12.8.1-devel + uv venv 违反 C4 基座单例）→ L2 形态重写：surgical 依赖子集（sgl_kernel/quack-kernels/modelscope/accelerate 全弃）、`goproxy.cn`、go.mod 式层序不适用（Python 侧等价：重依赖层在前、源码最后 COPY）
- CUDA 布局合成：pip nvcc wheel 不是 toolkit → 编译五件套进镜像（固定 URL + sha256）；dev-symlink 名合成（wheel 省略的名字）；**cicc 修复**；libcuda.so stub 从构建机驱动（615.71.09）复制（design §6.11 声明）
- E-A1：`import flashinfer; from minisgl import engine` 退出码 0（镜像 `ddd2ac47026a` 重建后复验通过）

### T4c · 模型侧适配（E-B1~B4，4 passed 3.04s）
- `NanoForCausalLM`：合并权重组 → C1 safetensors key/shape/dtype 逐键 bitwise（E-B1）；batch greedy decode ≡ 朴素 GQA 参考实现（E-B2，logits allclose atol=1e-2 bf16）
- sdpa attention backend：`cuda_graph_max_bs < 1` → `_determine_cuda_graph_bs` 返回空 → `max_graph_bs=0` 纯 eager（sdpa 的 tolist()/int() CPU 读取不 capture-safe；graph.py:64-65）
- KV 账面 E-B3（per_token_bytes=256 B/token/层 @ C1 尺寸）、radix 前缀缓存 E-B4
- config shim：C1 sidecar 缺的字段按 declared default 补（hidden_act="silu"、dtype="bfloat16"——后者 IMPLEMENT 期发现，见偏差 14）

### T4d · C2 server（E-C1/C2/C3 + E-D1，7 passed）
- 四端点 C2 合规：200 包络 / 400×3（extra=forbid、max_tokens ge=1、词表外）/ 404 model_not_found / 422 context_length_exceeded（1024 边界）/ 503 九并发精确 8+1（engine_overloaded）
- GaugeMsg piggyback 链（scheduler→tokenizer，msgspec 可选字段向后兼容）→ /metrics 8 指标名（契约表 7 行）/ 类型 / `engine="mini-sglang",model="nano-model"` 标签逐字对齐 server_api.md:80-86；gauge 快照经消息链非零
- seed 进程级（scheduler admission 处 `torch.manual_seed`，design §6.6 声明）；**E-C2 实证裁决**：flashinfer `sampling_from_probs` top_p=1.0 走 None 分支，纯受 `torch.manual_seed` 控制 → seed=42 temperature=1.0 两次 bitwise 成立，无需偏差声明
- E-D1 并发吞吐 > 串行：8×64 tokens 并发（一个 decode batch 64 步）vs 串行 512 步
- 两个 fork-base 缺陷（完整定位链与修复见 design §6.12/13）：overlap finished 提前一拍（探针脚本实证 `completion = max_tokens-1` 恒成立 → overlap_loop 时序读透 → host 侧计数修复）；wait_for_ack async generator 泄漏（server.log 计数 3 个已完成 200 各漏 1 entry → GeneratorExit finalization 语义 → try/finally 修复）
- 首跑假绿排障：`| tail` 吞 pytest 退出码（root/012 教训二次重演）+ pyproject addopts `--cov` 而镜像无 pytest-cov → `set -o pipefail` + `-o addopts=""` 标准命令固化
- server 启动即崩排障：fixture 补 `T4D_LOG_DIR` 宿主机日志挂载 + teardown 按 `proc.poll()` 分支吐日志 → 定位 args.py dtype AttributeError → shim 修复（偏差 14）

### T4e · LV2 部署（E-E1，7 passed 52.88s）
- 三件套 `deploy/cluster/engine-sglang/`：① PVC `engine-model` + loader Job（镜像内跑 `tests/c1_fixture.py`，幂等，单一事实源）；② Deployment（GPU pod，探针 /health failureThreshold 60，**pod 标签 `model.aibrix.ai/name: nano-model`——T6 informer 收编就绪**，subPath 挂载凑 basename=model_name）；③ Service + assert Job（backoffLimit 0，无 GPU，`NANO_BASE_URL=http://engine-sglang-svc:8000`，pytest 原样复用 = C5 R5 同组断言）
- 实现期修正：fixture LV2 分支增 /health 轮询等待（决策①）——修复 assert Job 与 Deployment 同时 apply 的竞态
- 实际执行序：`kubectl create namespace nano-stack`（T3e 清理时删除）→ apply 三件套 → 新镜像 rmi/load（教训 3）→ `wait --for=condition=complete job/engine-sglang-assert` → E-E1 绿

## 决策（IMPLEMENT 期新增，均回写 design）

| # | 决策 | 依据 |
|---|---|---|
| ① | assert Job 竞态修在测试侧（LV2 分支轮询 /health），不用 manifest initContainer | 同组断言自足（C5 R5 精神）：测试自身对 apply 顺序鲁棒；manifest 侧修会引入第二套等待逻辑 |
| ② | finished 判定改 host 侧已生成计数（`len(req.input_ids) >= req.max_device_len`） | device_len 是 launch 路径 `complete_one()` 推进的前视值；host 计数在 normal/overlap 两模式下语义一致；超调度由 `_forward` 每拍 `filter_reqs` 预算检查兜底（decode.py:15），无需双守卫 |
| ③ | fork 侧 commit 合并为 2 个（T4b/c、T4d）而非逐切片 | 切片实现跨会话，事后按文件归属切两个（core.py/message/scheduler/server/tokenizer=T4d，其余=T4b/c）归属干净；逐切片重演会引入人为中间态 |
| ④ | T4e 模型供给复用 c1_fixture.py（loader Job 直跑测试 fixture） | 单一事实源：权重生成逻辑零复制；幂等写使 loader 可重跑（T3e 同款裁决⑥） |

## 验证（汇总，全绿）

| 判据 | 结果 |
|---|---|
| E-S*（T4a） | S1–S4 全过，裁决 fork-and-modify |
| E-A1（T4b） | import 自检退出码 0（镜像 ddd2ac47026a） |
| E-B1~B4（T4c） | 4 passed 3.04s（LV1-b 断网） |
| E-C1/C2/C3 + E-D1（T4d） | 7 passed（LV1-b；fixture 加固后复跑 8.94s） |
| T4c 回归 | 4 passed 10.49s |
| E-E1（T4e） | 集群 assert Job complete，7 passed 52.88s（打 Service，日志见 `kubectl logs job/engine-sglang-assert`） |

标准命令（LV1-b）：`docker run --rm --gpus all --network none` + live 代码挂载 + `.cache` 单例 + `-o addopts=""`（design §4）；LV2：design §4 命令 + 命名空间需存在（`--create-namespace` 或先 create）。

## 教训

1. **offline 绿 ≠ server 绿（调度器双模式分歧）**：overlap_loop 的 launch 先于上拍输出处理，normal_loop 同拍处理——同一 finished 判定两模式行为不同。TestClient 级测试抓不住，HTTP 级 E-C1（真实起服）抓住了。fork 基座改造的验证矩阵必须含真实起服路径
2. **async generator 的循环后清理不可达**：消费者在 yield 点 break → GC finalization 从 yield 抛 GeneratorExit → 循环后的 del 永不执行。资源清理一律 `try/finally`，不依赖自然流出
3. **同 tag `minikube image load` 静默跳过二次重演**：load 后必须核 node 侧 image ID，不一致先 `minikube ssh -- docker rmi -f` 再 load（本次 rmi 后首个 `$(docker images)` 查询还返回空——瞬时抖动，复查即好）
4. **`$PWD` 漂移 + docker 补建宿主路径**：cwd 不对时 `-v "$PWD/x:..."` 让 docker daemon 静默创建空目录（root 属主），pytest 在里面跑出 0 collected 还带出 root 垃圾目录。长会话中挂载路径用绝对路径或显式 cwd
5. **backoffLimit 0 的 Job 与被测 Deployment 同批 apply 必竞态**：要么测试自带就绪等待（本次采纳），要么拆两步 apply。三件套整目录 apply 是常态操作，测试侧修才是鲁棒修

## 记录后事项

- 待回写甘特图：T4 完成（engine 线）
- T6 收编前提已就绪：engine pod 带 `model.aibrix.ai/name: nano-model` 标签，informer 自动收编，网关/autoscaler 零代码改动（t5 §5 声明）
- LV2 集群现状：engine-sglang Deployment/Service 常驻（T5 联调可直接用）；T1c 生产消费者接入时再裁决其生命周期
