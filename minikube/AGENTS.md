# AGENTS.md · minikube 集群操作手册（profile：nano-stack）

> 任何 agent 要操作 minikube，先读完本文件再动手。
> **本集群已建成（T0b，root/007）——默认动作是 resume（恢复既有集群），不是 create；任何情况下不得执行 `minikube delete`。**

## 1. 集群事实

| 项 | 值 |
|---|---|
| profile | `nano-stack` |
| driver | docker（节点 = 宿主上的 docker 容器，容器名 `nano-stack`） |
| kubernetes | v1.34.0 |
| 资源 | 4 CPU · 6 GB RAM · `--gpus all`（GPU 透传） |
| GPU 共享 | time-slicing，replicas=4——**自管 device plugin 三件套**（RBAC + ConfigMap + DS，见 `deploy/cluster/`），不是 minikube addon |
| kubectl context | profile 同名 `nano-stack`（以 `kubectl config get-contexts` 实际输出为准） |
| CDI 规格 | 宿主 `/etc/cdi/nvidia.yaml`（GPU 透传链的一环） |

## 2. 日常操作

### 2.1 恢复 resume（默认动作）

集群 stop 后容器与集群状态都保留，每次要用集群只做恢复：

```bash
minikube -p nano-stack start
kubectl config get-contexts && kubectl config use-context nano-stack
```

**启动后必检（三条全过才算 up）：**

```bash
kubectl get nodes                                   # STATUS = Ready
kubectl get nodes -o jsonpath='{.items[0].status.allocatable.nvidia\.com\/gpu}'   # = 4
kubectl -n kube-system get pods -l name=nvidia-device-plugin   # Running
```

> **实战教训（2026-10-04）**：resume 后 GPU=0 是**常态**——plugin pod 是上次运行的旧 pod（重启 1 次以上的旧 pod 几乎必中竞态）。必检第二条不过就按 §3.2 删 pod 重建，然后重查。

### 2.2 状态 / 停止 / 重启

```bash
minikube -p nano-stack status     # 看 host / kubelet / apiserver 状态
minikube -p nano-stack stop       # 容器停、状态保留，下次 start 恢复
# 重启 = stop + start（走 2.1 恢复流程 + 必检）
```

### 2.3 create（仅当集群真丢了；需用户确认后才执行）

原始创建命令（参考，不要随手跑）：

```bash
minikube -p nano-stack start --driver docker --kubernetes-version v1.34.0 \
  --cpus 4 --memory 6g --gpus all
```

重建后必须重放自管 device plugin 三件套（顺序敏感：RBAC → ConfigMap → DS）：

```bash
kubectl apply -f deploy/cluster/device-plugin-rbac.yml
kubectl apply -f deploy/cluster/gpu-slicing-configmap.yml
kubectl apply -f deploy/cluster/device-plugin-ds.yml
```

> 与 minikube addon 的区别：`minikube addons enable nvidia-device-plugin` 装的是**无 config 挂载的默认版**，做不了 time-slicing——这正是 T0b 自管三件套的由来（root/007）。

## 3. 事故预案（两次实历，见 impl-record/root/008）

### 3.1 CDI 规格过期（宿主 NVIDIA 驱动升级后）

- **症状**：`minikube start` 失败，日志含 `open /usr/lib/libnvidia-egl-wayland.so.1.1.2x: no such file or directory`（版本号与当前已装 egl-wayland 对不上）。
- **根因**：Arch 的 `nvidia-ctk-cdi` pacman hook 用 `sed` 只替换 CDI 规格里的驱动版本号，不重扫 egl-wayland 等库文件名（root/008 5-Why，证据链在 pacman 日志）。
- **修复**（需 sudo，**由用户在终端执行**）：

  ```bash
  sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
  ```

  然后重试 `minikube -p nano-stack start`。

### 3.2 device plugin pod 竞态（集群 Ready 但 GPU = 0）

- **症状**：节点 Ready、allocatable 里 `nvidia.com/gpu: 0`；旧 plugin pod 可能**卡在 `Completed` 而非 `Running`**（2026-10-04 复现实例），也可能 Running 但日志报缺 `/dev/nvidia-modeset`、`/dev/nvidia-caps`。
- **根因**：plugin pod 比节点设备就绪更早创建（时序竞态；`/dev/nvidia-caps` 缺失被证明非必要条件，是瞬态）。
- **修复**（DS 会自动拉起新 pod）：

  ```bash
  kubectl -n kube-system delete pod -l name=nvidia-device-plugin
  ```

  然后重查 allocatable == 4。

### 3.3 sudo 边界

- docker / minikube / kubectl：agent 直接跑。
- `nvidia-ctk cdi generate`、宿主 systemd 等需 sudo 的动作：**给出命令请用户执行**，不要反复重试。

## 4. 验证工具（C5 LV2 判据素材）

| 用途 | 载体 |
|---|---|
| GPU 冒烟（nvidia-smi） | `deploy/cluster/verify/verify-gpu-smi.yml` |
| torch GPU/CPU 双 pod（`VERIFY_JSON` 判据） | `deploy/cluster/verify/verify-torch.yml` |
| 双 pod 并行占卡（time-slicing 证据） | `deploy/cluster/verify/verify-gpu-parallel.yml` |
| LV2 dataset（loader Job 写 PVC / 消费 pod 只读挂，裁决⑥） | `doc/contracts/verify_levels.md` §5；storageclass `standard`，数据物理落节点容器 `/data/` |
| 镜像自检 | `doc/contracts/image_stack.md` §6 |

## 5. 关联

- 设计与记录：`doc/topics/t0b_minikube_gpu.md`、`impl-record/root/007`（T0b 交付）、`root/008`（集群重启 CDI 事故 + 复发预案）
- 契约：`doc/contracts/verify_levels.md` §5（LV2 形态与 GPU 资源约束）
- manifest：`deploy/cluster/`
