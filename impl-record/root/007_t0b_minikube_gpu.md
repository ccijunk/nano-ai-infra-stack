# 007 · T0b minikube + GPU 透传 + time-slicing

- **日期**: 2026-10-02
- **类型**: IMPLEMENT
- **触发**: 用户指令 "do this"（PLAN 甘特图 t0b 任务条）
- **相关设计文档**: doc/topics/t0b_minikube_gpu.md

## 交付（做了什么）

1. 集群：`minikube start --profile nano-stack --driver docker --gpus all --cpus 4 --memory 6g`
   （k8s v1.34.0；`--gpus all` 自动启用内置 nvidia-device-plugin addon——整卡模式先验证）
2. **声明式接管 device plugin**（addon 版 DS 无 `--config-file`、无 config 挂载，做不了
   time-slicing）：`addons disable` 后 apply 自有三件套
   `deploy/cluster/{device-plugin-rbac,gpu-slicing-configmap,device-plugin-ds}.yml`
   （upstream v0.17.3 + slicing ConfigMap replicas=4）
3. 验证镜像：`deploy/cluster/verify-image/`（Dockerfile: cuda 12.4.1-base + torch
   2.14.1+cu126 + verify.py 输出 VERIFY_JSON）；`minikube image load` 推入集群
4. 验证 pod 三份：`deploy/cluster/verify/{verify-gpu-smi,verify-gpu-parallel,verify-torch}.yml`

## 验收证据（7/7 机器可验证）

| 标准 | 证据 |
|---|---|
| ① 节点 Ready + kube-system 健康 | node nano-stack Ready；8 pod 全 Running |
| ② gpu=4（slicing 生效） | `.status.capacity.nvidia.com/gpu` = `"4"` |
| ③ pod 内 nvidia-smi | `GPU 0: NVIDIA GeForce RTX 3050 Ti Laptop GPU (UUID: GPU-76104665…)` |
| ④ torch GPU | VERIFY_JSON `cuda_available:true, device_count:1, matmul_ok:true`（torch 2.14.1+cu126） |
| ⑤ torch CPU | `cuda_available:false, matmul_ok:true, device_used:cpu` |
| ⑥ 双 GPU pod 并行 | verify-gpu-slice-a/b 同时 Running（整卡分配下 b 必 Pending） |
| ⑦ image load 流程 | BUILD_OK → LOAD_OK → verify-torch pod 以 IfNotPresent 拉起本地镜像 |
| PV（补充） | storageclass `standard`（minikube-hostpath）默认可用，checkpoint 就绪 |

## 根因分析（5-Why；类型=FIX 不适用，事故沉淀两条）

- **首次 build 失败**：`--break-system-packages` 是 pip 23+/Debian 12+ 的 flag，cuda
  22.04 镜像的 pip 22.0.2 报 "no such option" → 移除 flag 重装成功
- **后台任务假成功**：`docker build … | tail -5` 管道吞退出码，build 失败仍报 exit 0
  → 后续 build 用 `&& echo OK` 尾部哨兵判断，不依赖管道退出码

## 与设计的偏差

1. 设计原列「device-plugin-rbac/ds.yml 落仓库」意图是 ad-hoc apply upstream YAML；
   实际改为**自有完整三件套替换 addon**——更符合原则 9（声明式可复现），RBAC/DS
   内容仍基于 upstream v0.17.3
2. 设计原列「torch CPU 容器」为独立 CPU 镜像；实际单镜像 + `CUDA_VISIBLE_DEVICES=""`
   区分（省 ~2GB 镜像与构建时间，CPU 路径验证等价）
3. 设计预计 `nvidia.com/gpu: 4` 需手动装 plugin；实际 `--gpus all` 自带 addon 先出
   `gpu:1`（整卡），再声明式接管切 4——顺序比设计多一步但路径更顺

## 副产物

- 集群即 T2/T5/T6 硬前置就绪（DAG 边 T0b→train/platform 线解锁）
- Stretch（DRA 对比）未做——不阻塞验收，另立后续 Topic
- 甘特图 t0b 标 done（root 写域，本记录同 commit）

## 教训

- minikube `--gpus all` 已含 device plugin addon：装 plugin 前先看 addon 生态，
  但 time-slicing 等自定义配置必须自管 DS（addon 是黑盒）
- nvcr.io / pypi.nvidia.com 直连速度尚可（20MB/s），镜像国内源（docker.xuanyuan.me）
  只覆盖 Docker Hub
