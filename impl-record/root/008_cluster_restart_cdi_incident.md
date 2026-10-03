# 008 · 集群重启事故——CDI 规格陈旧 + 插件 pod 早于设备就绪

- **日期**: 2026-10-03
- **类型**: FIX
- **触发**: 用户指令 "can you start the minikube" → `minikube start` 失败
- **相关设计文档**: doc/topics/t0b_minikube_gpu.md（T0b 环境 Topic 的运行期事故）

## 交付（做了什么）

环境修复，无代码改动。两步：

1. 重新生成宿主 CDI 规格：`sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`
2. 重建 device plugin pod：`kubectl -n kube-system delete pod -l name=nvidia-device-plugin`

## 根因分析（5-Why）

### 现象 1：容器起不来
```
docker start nano-stack → runc: failed to fulfil mount request:
open /usr/lib/libnvidia-egl-wayland.so.1.1.21: no such file or directory
```

- Why 挂载失败 → `/etc/cdi/nvidia.yaml` 里有两处指向不存在文件的条目
  （`libnvidia-egl-wayland.so.1.1.21`、`libnvidia-egl-wayland2.so.1.0.1`）
- Why 条目陈旧 → 09-26 一笔 pacman 事务同时升级 `egl-wayland 1.1.21→1.1.22`、
  `egl-wayland2 1.0.1→1.0.2`、`nvidia-utils 610.57.04→615.71.09`
- Why 没被更新 → Arch 打包脚本 `/usr/share/libalpm/scripts/nvidia-ctk-cdi`
  （hook：`/usr/share/libalpm/hooks/nvidia-ctk-cdi.hook`）
  走了**近路分支**：文件已存在且驱动版本变化时，只对「驱动版本号字符串」做
  `sed s|610.57.04|615.71.09|g`，**不重新扫描**——于是同一事务里升级的
  egl-wayland 文件名无人更新
- **根因**：上游 Arch 打包的优化分支与「同事务多包升级」场景不兼容（该脚本
  自己也知道不可靠，会打印 WARNING + 修复命令）

### 现象 2：集群起来了但 GPU 容量 = 0
- Why → device plugin pod 内 `/dev/nvidia*` 缺 caps/modeset，NVML 枚举到 0 卡
- Why → 该 pod 于 08:50:50 创建，而节点容器 08:50 才启动，设备注入尚未完成
- **根因**：插件 pod 早于设备就绪创建，NVML 初始化失败后一直保持 0；
  重建 pod 即恢复（已核实：新 pod 仍缺 caps/modeset，但容量正确 = 4，
  证明 caps 并非必要条件，瞬态时序才是）

### 为什么 10-02 能跑、10-03 才炸
宿主 docker 日志（10-02 13:40:18）：
```
warning "Ignoring previous errors updating spec"
error="CDI device injection failed: failed to stat CDI host device /dev/nvidia-modeset"
```
10-02 时 CDI 注入在**更早一步**（stat 设备节点）就失败，Docker 警告后**忽略并继续**
（退回 legacy 路径，该路径只挂真实存在的文件）→ 坏条目被掩盖。今日重启后
`/dev/nvidia*` 齐全，注入越过设备检查、抵达库文件挂载 → 陈旧路径首次致命。

## 验收证据（机器可验证）

| 项 | 证据 |
|---|---|
| CDI 规格 | `grep egl-wayland /etc/cdi/nvidia.yaml` → `.1.1.22` / `.1.0.2`；全路径 0 MISSING |
| 集群 | node `nano-stack` Ready |
| GPU 容量 | `.capacity.nvidia.com/gpu` = `4`（time-slicing 仍生效） |
| torch GPU | `VERIFY_JSON {cuda_available:true, device_name:"...3050 Ti...", matmul_ok:true}` |
| torch CPU | `VERIFY_JSON {cuda_available:false, matmul_ok:true}` |
| nvidia-smi | `GPU 0: NVIDIA GeForce RTX 3050 Ti Laptop GPU` |

## 与设计的偏差

无（T0b 交付物未变，本记录为运行期事故处置）。

## 副产物

- 复发预案：宿主重启后若 `nvidia.com/gpu` 为 0 → 先 `kubectl -n kube-system
  delete pod -l name=nvidia-device-plugin`；若 `docker start` 报缺 lib → 重跑
  `nvidia-ctk cdi generate`
- 根治建议（未实施，需 sudo）：加用户级 pacman hook 在 nvidia 相关包升级后
  强制完整重生成 CDI 规格，绕开上游的 sed 近路分支

## 教训

1. 分层 GPU 注入（宿主 docker → 节点容器 → 内部 docker → pod）每层都可能丢件，
   排障要从「手动 `docker run --runtime=nvidia` 能否看到卡」这层开始二分
2. Docker 的 CDI 注入错误在某些阶段是 **non-fatal**（"Ignoring previous errors"），
   会把坏状态静默带过——日志里的 warning 必须当线索而非噪音
3. 设备插件 pod 的**创建时序**敏感：节点容器刚起时创建的插件可能永久 0 卡，
   重建 pod 是低成本的 first-aid
