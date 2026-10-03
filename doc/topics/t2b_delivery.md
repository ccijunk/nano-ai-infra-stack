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

## 镜像管线（nano-deepspeed/Dockerfile{,.base} + .dockerignore）

- **测速选源**（1MB 采样，2026-10-03）：Aliyun 1.78 MB/s > TUNA 1.15 > Tencent 1.07 > pypi.org 0.33
- **分层**：`Dockerfile.base`（apt + torch 全家桶，构建一次后 layer 永久缓存）
  / `Dockerfile`（FROM base + 代码 COPY + `--no-deps --no-build-isolation` 安装，代码改动 ~1min）
- **.dockerignore**（stack 根）：排除 .venv×2 / __pycache__ / runs/ / repos/ / 文档
- **pip cache mount（buildx `--mount=type=cache`）降级**：本机 docker 29.8.1 无 buildx
  插件；layer cache 已覆盖主诉求（多次构建），依赖变更时的全量重下接受为一次性
  成本——装 `docker-buildx` 后恢复 cache mount（Dockerfile.base 内注释声明）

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
