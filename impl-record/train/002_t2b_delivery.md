# 002 · T2b 交付段：镜像化 + minikube GPU 交付 + selftest 并行化

> 主题：T2 的交付形态（C4 镜像契约落地、V9/V10 集群段、selftest 提速）。
> 前序：[001](001_t2_nano_deepspeed.md)（引擎与 V1–V10 host 段）。
> 上游契约：[C4 image_stack](../../doc/contracts/image_stack.md)（root/012 立约）。

## 改造清单

| 文件 | 改动 | 为什么 |
|---|---|---|
| `docker/Dockerfile.base`（C4/base 所有） | torch 2.9.1+cu130 + TUNA + SJTU host 预取 wheels | C4 §3：base 归根仓，L1 只建一次 |
| `nano-deepspeed/Dockerfile` | `FROM nano-stack/base:torch-cu13-py312`，COPY 双包，`--no-deps --no-build-isolation` 装本地包 | C4 §4：组件镜像只含自身代码层，~1 min 重建 |
| `.dockerignore` | 排除 `**/.venv`（host 5.3GB×2）/runs/impl-record 等 | 无它则 build context 吞 10GB+ |
| `train_nano_model.py` | `--device` 参数（model/inputs `.to(device)`；checkpoint 保存前强制 `.cpu()`） | GPU 训练 + PV 产物跨设备可读（C1 消费方不关心训练设备） |
| `train_nano_model.py` | 统一显式 `init_distributed("gloo")` | 见下文坑 2 |
| `selftest_t2.py` | `--jobs=4` 波次并行 + 单进程钉 `OMP_NUM_THREADS=3` | 串行全量 ~80 min 且 14 核 90°C；并行 ~40 min，温度 ≤78°C |
| `deploy/cluster/train/train-job.yaml` | GPU 变体：`nvidia.com/gpu: 1`（2 pod）+ `--device cuda` | 用户要求：验证与并行都在 GPU 上 |
| `deploy/cluster/train/v10-generate.yaml` | 新增：单 pod 挂 PV 跑 smoke_generate | V10 minikube 段可复现交付物 |

## VERIFY 实测数字

### 本机段（全量 selftest，--jobs=4，GPU host）

| 验证 | 结果 |
|---|---|
| V2 收敛 | tail=2.40 < 0.7×ln(65)=2.78 |
| V3 ZeRO 0/1/2 | 两段式：prefix 2.38e-07（<1e-5）/ final 1.96e-04（<5e-3） |
| V5 resume | 曲线 Δ=0；fp32 master 3,033,856 元素逐位；C1 46 keys 逐位 |
| V7 TP 前向 | 9.5e-07 |
| V8a 梯度探针 | 2.21e-06（<1e-3） |
| V8b 曲线 | prefix 4.77e-07 / final 0.00e+00 |
| 容器单进程冒烟（C4 §6） | 1 step val_loss=3.8497，与 host GPU 同配置逐位一致 |

### 集群段（minikube，GPU）

- **V9**：Indexed Job 2 pod × `nvidia.com/gpu:1`（time-slicing）、gloo、`--device cuda`。
  判定链：Job Completed → Gloo 双 pod 互联 → 20 steps → `val_loss=3.1340`。
  GPU 生效的代码级保证：脚本 guard（`--device cuda` 而 cuda 不可用直接 SystemExit），跑完即证明。
  PV 产物（`/mnt/nano-stack/train/v9/ckpt/step000020/`）：
  `model/{config.json,model.safetensors}`（C1 导出，serve 侧唯一消费物）+ `optim_rank{0,1}.pt` + `rng_rank{0,1}.pt` + `vocab.json` + `meta.json`（step=20, epoch=0, micro_in_epoch=80, world_size=2, zero_stage=0）。
- **V10**：单 pod 挂同一 PV，`smoke_generate.py --ckpt .../step000020` → 成功加载 C1 导出并 greedy 生成 200 字符。
  输出与 host 段同款退化重复（"o o o…"，详见 001 已知事项）——**跨环境一致复现恰好证明交接链路（checkpoint 格式→tokenizer→加载→生成）正确，退化源在训练侧权重质量，非交付侧**。文本质量单独立项排查，不阻塞 T2b。

## 过程坑（排障记录）

1. **`minikube image load` 按 tag 判重静默跳过**：rebuild 后同 tag 重载 → 节点内仍是旧镜像，pod 复现旧 bug。
   正确循环：`minikube image rm <ref>` → `image load` → **按 sha 验证**（`docker images --format '{{.ID}}'`），不信 tag。
2. **GPU pod 上 engine 懒初始化默认选 NCCL**：torch 默认 backend = nccl-if-cuda，而 loss 日志 AR 是 CPU tensor →
   `RuntimeError: No backend type associated with device type cpu`。host 上因 `CUDA_VISIBLE_DEVICES=""` 落到 gloo 未暴露。
   修复 = 消费侧（train 脚本）显式 `init_distributed("gloo")` 预初始化；engine 默认保持 DeepSpeed 兼容，NCCL 留给 T5 显式选。
3. **`minikube ssh -- sh -c '...'` 丢引号**：minikube 把 `--` 后参数逐个传远端重拼，本地单引号不跟随 →
   `sh -c 'docker rmi -f x'` 实际执行 `sh -c docker`（裸 docker 打 usage 页），rmi 从未发生，各种 "No matches found" 幽灵输出皆源于此。
   规则：**远端命令用单字符串** `minikube ssh -- "docker rmi -f x"`；删除/验证用 `minikube image rm/ls`，不 ssh 手工操作。
4. **节点侧验证渠道要选对**：节点内 `docker images`（dockerd）与 `crictl images`（CRI）都能看到镜像，但视角不同；
   `minikube image ls` 是跨后端的权威视图。早先误用 docker 视角判断"load 失败"，实际已成功（追着幻影排障一轮）。

## 非目标 / 后续

- 文本退化（V10）根因排查 → 独立 topic
- NCCL/多节点 GPU 通信 → T5
- base 镜像层契约维护（torch 版本升级等）→ C4/base 所有方（根仓 docker/）
