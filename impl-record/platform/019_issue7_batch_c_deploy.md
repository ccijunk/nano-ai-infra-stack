# platform/019 · issue #7 Batch C：部署/文档卫生（prometheus 卷+探针 / 资源声明回填 / pip pin 纪律）

日期：2026-10-24｜线：platform｜来源：GitHub issue #7（Minor backlog 部署/文档组，Batch C 收尾；
Batch A = variants/006 nano-model，Batch B = platform/018）｜设计：无独立设计文档（逐项修法随 issue 定稿）

## WHAT

### t6 prometheus：TSDB 数据卷 + 探针（deploy/t6/03-prometheus.yml）

issue：`t6/03-prometheus.yml:57-76 无 TSDB 数据卷（pod 重启丢序列）也无探针`。修（Deployment 段三处）：

1. **TSDB 数据卷**：新增 `data` emptyDir 挂 `/prometheus`，并显式 `--storage.tsdb.path=/prometheus`
   （官方镜像默认即此，显式化让挂载点与参数可对照）。此前 TSDB 落在容器可写层——容器重启丢序列，
   且无界增长挤占 ephemeral storage。
2. **readinessProbe** `/-/ready`（initialDelay 5s / period 5s）：WAL replay 完成前不接流量。
3. **livenessProbe** `/-/healthy`（initialDelay 10s / period 10s）：进程僵死即重启。
   两个端点是 Prometheus 官方约定的健康/就绪语义（v3 不变）。

### 资源声明回填 ×3（issue：t6 套件标准未回填旧清单）

t6 套件标准（参照声明）：engine GPU pod = req `cpu 250m / mem 512Mi / gpu 1`、lim `cpu 2 / mem 2Gi / gpu 1`。

1. **deploy/cluster/engine/02-deployment.yml**：原来仅 `limits: nvidia.com/gpu: 1` → 回填
   requests/limits 完整五元组（数值 = t6/02-engine.yml 标准原文；GPU 依 time-slicing 惯例双侧声明）。
2. **deploy/cluster/engine/03-svc-assert-job.yml**：断言 Job 原来零 cpu/mem →
   req `250m/512Mi`、lim `2/2Gi`（无 GPU；数值取 engine 同类，理由见决策②）。
3. **deploy/cluster/verify/verify-torch.yml**：GPU pod 原来仅 `limits: nvidia.com/gpu: 1` → 回填
   t6 标准 requests/limits；CPU pod 原来只有 limits（`1/2Gi`）→ 补 requests `250m/512Mi`，limits 沿用不动。

### pip pin 纪律 ×3（issue：pip 依赖未锁版本；mock-engine 未用声明的 TUNA 源）

pin 值全部取自**本仓现有镜像的 pip freeze 现状**（防漂移，非升级，重建结果与现状逐位一致）：

1. **docker/Dockerfile.base**（pytest 层）：`safetensors==0.8.0 numpy==2.5.3 hatchling==1.32.4 pytest==9.1.1`
   （freeze 来源：nano-stack/base:torch-cu13-py312）。
2. **nano-aibrix/Dockerfile.mock-engine**（issue 写 `Dockerfile.mock-engine:11`，文件已迁至 nano-aibrix/）：
   `hatchling==1.32.4 pytest==9.1.1` + 补 `-i https://pypi.tuna.tsinghua.edu.cn/simple`
   （C4 §2.1 通用 pip 源声明；freeze 来源：nano-stack/mock-engine:t5）。
3. **nano-kvcache/Dockerfile**：`numpy==2.5.3 pytest==9.1.1`（TUNA 源本来就有；freeze 来源：
   nano-stack/kvcache:t5c）。

## 决策

- **TSDB 卷选 emptyDir 而非 hostPath/PVC**：官方 prometheus 镜像以 nobody（uid 65534）运行，
  hostPath + `DirectoryOrCreate` 产生 root:root 0755 目录，uid 65534 写不进去（且 hostPath 不支持
  fsGroup 属主改写），最小修会引入第二个坑；PVC 依赖 StorageClass、扩大 t6 清单面。教学单机栈 +
  2h retention 下 emptyDir 覆盖主要痛点（专用可写卷、容器重启保序列、不污染容器可写层）；
  跨 pod 重建持久化声明为残留（见下）。
- **assert Job 内存按 engine 同类（2Gi）而非 t6 轻量 Job 档（256Mi）**：test_t3c.py 进程内
  `from nanovllm.server import EngineService`（import torch），"只发 HTTP、不占 time-slice 名额"
  指不占 GPU，不代表进程轻——256Mi 会在 torch import 处 OOMKill。
- **pin = 现状 freeze 等值回填**：pin 的目的防漂移，升级属另一决策面；三个镜像逐个 `pip freeze`
  取证，保证重建出的环境与现存镜像一致，其他线（train/engine/variants 消费 base）零感知。
- **verify-torch CPU pod 补 requests**：issue 原文 "完全无 cpu/mem" 精确指 GPU pod；CPU pod 有
  limits 无 requests。按 "t6 标准 = requests+limits 成对" 的回填口径一并补齐（limits 数值不动），
  记录在此声明这是口径外的顺手一致化。
- **issue 行号/路径漂移**：行号基于旧 revision 全部失效，按语义定位；`verify-torch.yml` 实际在
  `deploy/cluster/verify/`（issue 写 `cluster/torch/`），`Dockerfile.mock-engine` 实际在
  `nano-aibrix/`（issue 写 `docker/`）。

## VERIFY（语法级，如实声明）

1. **yaml**：`docker run` base 镜像 + TUNA 装 pyyaml（不在宿主装依赖，C5 纪律），
   `yaml.safe_load_all` 逐文件解析 → 4/4 OK（03-prometheus 3 docs / 02-deployment 1 /
   03-svc-assert 2 / verify-torch 2，文档数与预期一致）。
2. **Dockerfile**：容器内指令级解析检查（续行拼接完整、指令名合法、`pkg==ver` 格式合法）→
   3/3 errors=none；pin 计数 base=5（torch 既有 + 新增 4）/ mock-engine=2 / kvcache=2。
3. **minikube Stopped** → 不做 `--dry-run=server`（按约定不为验证启动集群）。

## 残留声明

- **镜像未重建复验**：pin 为现镜像 freeze 等值，重建预期逐位复现现状；代价大（base 层 ~2GB 下载），
  下次镜像构建自然复验。
- **emptyDir 跨 pod 重建不保 TSDB**（容器重启保）：跨重建持久化需 PVC（或 hostPath+权限预处理），
  属教学栈延后项。
- **C4 §3 loadgen httpx 漂移**（`doc/contracts/image_stack.md:58` 仍写 httpx，实际 demos/loadgen.py
  stdlib-only）：契约文档修改 = root 线 Topic（project-loop 线协议），不在本批、另行处理。
