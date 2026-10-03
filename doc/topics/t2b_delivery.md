# T2b · 交付形态：镜像管线 + GPU 训练 + 验证加速

## What / Why

T2（`t2_nano_deepspeed.md`）VERIFY 阶段暴露交付链路三类摩擦，从 T2 拆出独立 Topic（T2 收敛为引擎实现 + V1–V8 本机验证，记录 train/001；本 Topic 承接交付形态，记录 train/002）：

1. **镜像构建慢且脆弱**——pypi.org 直连 330 kB/s；无 .dockerignore 时构建上下文吸入
   .venv×2（5.3GB×2）与 runs/；torch 层（~1.5GB 下载）在代码改动时被无辜重建。
2. **V9 交付形态升级为 GPU**——原设计 gloo CPU 形态；实际集群已具备 GPU
   （T0b：time-slicing ×4，root/008），用户指令 V9 在 GPU 上跑且 2-pod 并行也在 GPU。
3. **selftest 串行 ~80min 且过热**——单进程段 14 核持续，CPU 90°C；验证回路加速
   是回归纪律的前提（跑得慢的测试不会被跑）。

## 接口签名

```python
# train_nano_model.py 新增
--device {cpu,cuda}   # 默认 cpu（本机 selftest 行为不变）
                      # cuda：torch.cuda.is_available() 为假时 fail-fast 报错退出，
                      #       不静默回退（静默回退 = V9 假绿）
```

device 接线（train 侧四处）：

- 模型：构造后 `model.to(device)`
- 数据：主循环 / evaluate 中 `x, y = x.to(device), y.to(device)`
- positions：`positions_for(...)` 结果 `.to(x.device)`（micro_loss 内统一，调用方零改动）
- loss 日志：`loss.detach().float().cpu()` 后再跨 rank all_reduce（gloo 对 CPU tensor 无歧义）

**fork 引擎（nano_deepspeed/）零改动**，device 无关性已内建：

| 机制 | 位置（nano_deepspeed/zero_optimizer.py） |
|---|---|
| flat buffer 跟随参数 device | `device = params[0].device`（L62），pad/grad 缓冲同 device |
| state_dict 落盘 cpu 化 | fp32_master/exp_avg/exp_avg_sq `.detach().cpu()`（L438–444）→ checkpoint 可移植，GPU 训练产物不绑卡 |
| load 回填跨 device | `dst.copy_(src.to(device=dst.device, ...))`（L504），cpu ckpt → cuda 参数 |

cuda RNG state：不存。前提 = 模型无 dropout、forward 无随机消费（nano-model 无 dropout
参数），RNG 只被数据侧（CPU DataLoader/seed）消费；若未来引入 dropout 需补
`torch.cuda.get_rng_state_all()`，此约束记入 checkpoint.py 语义。

## K8s 交付形态（deploy/cluster/train/train-job.yaml）

V9 定义更新：Indexed Job 2-pod（`--nnodes=2`），每 pod 申请 `nvidia.com/gpu: 1`
（time-slicing 4 切片资源池，2 pod 各占 1 slice），`--device cuda`，gloo 后端保持
（stage0 无梯度 AR；NCCL 是 T5 课题）。集群前提（root/008 已交付）：自有
device-plugin 三件套 `deploy/cluster/{device-plugin-rbac,gpu-slicing-configmap,device-plugin-ds}.yml`。

## 镜像管线（L1 共享基座 + L2 组件镜像，C4 契约）

镜像分层归属 **C4 契约（doc/contracts/image_stack.md，root 线）**，本 Topic 为消费方：

- **L1** = `docker/Dockerfile.base`（root 线写域）：cuda 13.0.1-base + py3.12 +
  torch 2.9.1+cu130（四组件版本交集 + flash-attn 预编译 wheel 唯一解，否决 2.14.1）；
  torch 轮子宿主预取 `docker/wheels/` 绕容器内源不稳（root/012 §意外）
- **L2** = `nano-deepspeed/Dockerfile`：FROM base + 代码 COPY +
  `--no-deps --no-build-isolation`，代码改动 ~1min（C4 R4 构建上下文恒为 stack 根；
  R5 本地 build + `minikube image load`，无 registry）
- **.dockerignore**（stack 根，本 Topic 交付）：排除 .venv×2 / __pycache__ / runs/ /
  repos/ / 文档——无它时构建上下文吸入 5.3GB×2
- 勘误：本 Topic 早期的临时 base（nano-deepspeed/Dockerfile.base，torch 2.14.1 +
  Aliyun 宿主测速 1.78 MB/s）已被 C4 取代删除——教训：**宿主测速 ≠ 容器内实际速度**
  （Aliyun 容器内 0.08 MB/s，C4 §2.1）

## selftest 并行（selftest_t2.py `--jobs=N`）

- 默认 `--jobs=4`（热约束：串行单进程段 14 核已 90°C；4 并行 ≈ 8–10 核持续 < 现有峰值）
- 波次编排：wave1 = v2 / v3×3 / v5a / v8_tp / v8_sp；wave2 = v5b / v10（v5b 依赖 v5a 断点语义独立，v10 依赖 v2 产物）
- 单进程钉 `OMP_NUM_THREADS=3`，2-proc 钉 `OMP_NUM_THREADS=2`（限核不过订阅）
- 判据不变：全量跑齐才记录数字（--quick 冒烟与 --only 分段照旧）

## 验证标准（机器可验）

| # | 标准 | 判定 |
|---|---|---|
| 1 | base 镜像构建成功 | `docker images` 有 `nano-stack/base:torch-cu13-py312`；torch 层 Aliyun 源可达 |
| 2 | train 镜像秒级重建 | 代码改动后 `docker build` < 2min（base 层全缓存命中） |
| 3 | V9 GPU 交付 | Job Completed；hostPath PV 上 `model/ + optim_rank{0,1}.pt + meta.json` 完整；pod 日志含 `device=cuda` 且 `torch.cuda.is_available()` 为真 |
| 4 | V10 GPU 产物 smoke | PV ckpt → 本机 load → 生成文本字符全在词表内（退化重复问题独立追踪，不阻塞交付） |
| 5 | selftest --jobs=4 全绿 | V1–V8 全 PASS（与串行结果数字一致）且 host 温度 <90°C |

## 边界（非目标）

- NCCL 后端 / 真梯度同步 DP（stage1/2 on GPU）→ T5
- checkpoint 异步落盘 / 分层持久化 → T5 深化（本 Topic 保持同步 save）
- V10 文本退化（"o o o oro"）根因 → 独立排查，不并入本 Topic
