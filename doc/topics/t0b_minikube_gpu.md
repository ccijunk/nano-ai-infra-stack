# T0b · minikube + GPU 透传 + time-slicing

> 线：root ｜ 依赖：T0a ✅ ｜ 契约：无（环境 Topic）｜ PLAN：T0 节 minikube 段

## What

单机（RTX 3050 Ti Laptop 4GB）上拉起 K8s 学习环境，三种形态逐级验证：

1. **minikube 集群**（docker driver）+ kubectl + Helm 可用
2. **GPU 透传**：宿主 nvidia-container-toolkit（1.20.0 已装）→ minikube 内安装 NVIDIA device plugin → 节点 advertise 扩展资源 `nvidia.com/gpu`
3. **time-slicing 共享**：device plugin ConfigMap 配 replicas=4，物理 1 卡 advertise 成 `nvidia.com/gpu: 4`（分时共享、无隔离）

Stretch（不阻塞本 Topic 验收）：DRA（K8s 1.34 GA）复刻同一共享场景，对比两代 GPU 分配 API。

## Why

- T2 训练（K8s Job 双 pod torchrun）、T5/T6 平台层（引擎 pod GPU 请求）都跑在这个集群上——**环境是四线中三条的硬前置**
- 整卡分配下单卡节点第二个 GPU pod 会 Pending；time-slicing 是单卡 4GB 上让「引擎多副本」成立的关键配置（AI Infra 面试常客：整卡 / time-slicing / MIG / MPS 四种共享模式对照）
- device plugin 与 DRA 是 K8s GPU 调度的两代 API（扩展资源计数 vs 声明式 ResourceClaim + CEL）

## 现状盘点（2026-10-02 实查）

| 组件 | 状态 |
|---|---|
| minikube v1.37.0 / kubectl v1.34.1 / helm v3.19.0 | ✅ 已装 |
| NVIDIA driver 615.71.09（RTX 3050 Ti 4096MiB） | ✅ 运行 |
| nvidia-container-toolkit 1.20.0 | ✅ 已装，`/etc/docker/daemon.json` 已配 nvidia runtime |
| docker 29.8.1 | ⚠️ 服务 inactive + disabled，需 `sudo systemctl enable --now docker` |
| minikube profile | 无（全新） |

## 接口（交付物）

- minikube profile `nano-stack`：`--driver=docker --gpus=all --cpus=4 --memory=6g`（宿主 RAM 有限，kube-prometheus-stack 是 T5 瓶颈——PLAN 备忘；6g 为宽容值，起不来降 4g）
- `deploy/cluster/device-plugin-rbac.yml` + `device-plugin-ds.yml`（NVIDIA device plugin 官方 YAML，落仓库而非 ad-hoc apply——交付可复现）
- `deploy/cluster/gpu-slicing-configmap.yml`：time-slicing replicas=4
- 验证 pod YAML ×2：GPU 测试（`nvidia/cuda` 基础镜像跑 `nvidia-smi`）+ torch 测试（`torch.cuda.is_available()`，pytorch cu130 slim 或复用后续引擎镜像前先 cuda 基镜像）+ CPU 测试（torch CPU）
- 镜像流程验证：本地 build 一个 trivial 镜像 → `minikube image load` → pod 引用成功
- PersistentVolume：minikube 默认 storageclass（standard, hostPath provisioner）检查即可，checkpoint 用——不额外建

## 验证标准（全部机器可验证）

1. `kubectl get nodes` → 1 node Ready；`kubectl -n kube-system get pods` 全 Running
2. `kubectl get node -o json | jq '.items[0].status.capacity["nvidia.com/gpu"]'` → `"4"`（time-slicing 生效）
3. GPU 测试 pod：`nvidia-smi` 输出含 RTX 3050 Ti
4. torch GPU pod：`torch.cuda.is_available() == True` 且 device 名 3050 Ti
5. torch CPU pod：CPU 张量运算正常
6. 第二个 GPU pod 能同时 Running（time-slicing 的存在意义——整卡分配下会 Pending）
7. `minikube image load` 后 pod 能拉起本地镜像

## 源码映射

| 机制 | 生产参照 |
|---|---|
| device plugin 上报扩展资源 | `repos/aibrix` 不涉；K8s 官方概念，脚本 `nvidia/k8s-device-plugin`（upstream README，ConfigMap time-slicing 字段 `replicas`） |
| GPU pod 调度（extended resource filter） | kube-scheduler predicates（vllm 部署到 K8s 的同一机制，T3/T5 复用） |
| DRA stretch | K8s 1.34 GA + `nvidia/dra-driver-gpu`（Helm chart；与 AIBrix v0.7.0 依赖的 K8s 版本对齐） |

## 步骤

1. [用户] `sudo systemctl enable --now docker`
2. `minikube start --profile nano-stack --driver docker --gpus all --cpus 4 --memory 6g`
3. 落 device plugin YAML（先整卡）→ apply → 节点出现 `nvidia.com/gpu: 1`
4. GPU/torch 验证 pod 跑通（标准 1/3/4/5）
5. 落 slicing ConfigMap → apply + 重启 plugin DS → `nvidia.com/gpu: 4`（标准 2）→ 双 GPU pod 并行（标准 6）
6. `minikube image load` 流程验证（标准 7）
7. RECORD（root 线）→ 甘特图待回写声明
