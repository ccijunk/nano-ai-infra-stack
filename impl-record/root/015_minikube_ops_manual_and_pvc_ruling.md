# root/015 · minikube 操作手册 + LV2 dataset PVC 定案（C5 裁决⑥）

日期：2026-10-04｜线：root｜前置：root/014（C5 v2）｜契约侧落点：`doc/contracts/verify_levels.md` v2.1 §0/§5

## 交付物

| 文件 | 内容 |
|---|---|
| `minikube/AGENTS.md`（新） | 集群操作手册：集群事实 / resume 默认动作 / create 封存 / 事故预案 / 验证工具表 |
| `doc/contracts/verify_levels.md` v2.1 | 裁决⑥入约：§0 dataset 行、§5 定案行、§8 变更记录 |
| `doc/topics/c5_verify_contract.md` | §6 开放点 4 关闭、§7 追加裁决⑥ |

## 决策

1. **minikube 操作手册独立成 `minikube/AGENTS.md`**（用户指令："save here, create a AGENTS.md here…everytime you should resume the cluster, because you have already build it"）：
   - **默认动作 = resume**（`minikube -p nano-stack start`），create 只在集群真丢且用户确认后执行，任何情况不得 `minikube delete`——集群状态（image load 过的镜像、PVC、自管三件套）是有价值资产，重建成本高。
   - **启动后必检三条**（nodes Ready / GPU allocatable=4 / plugin pod Running），把"看起来起来了"变成机器可查判据（同 C5 R4 精神）。
2. **LV2 dataset 进集群 = loader Job 写 PVC + 消费 pod 只读挂同一 PVC**（用户 "ok" 定案，C5 裁决⑥）：
   - 弃 `minikube mount`：宿主需常驻 9p 进程，T2 双 pod 训练期间多一个故障面。
   - 弃 hostPath：需先手动 `docker cp` 进节点容器，宿主动作不可声明式重现，且 hostPath 绕过 PV 生命周期管理。
   - loader **幂等**（文件存在且 checksum 匹配则跳过）→ 下载只发生在 PVC 首次填充；loader Job 联网合法——`--network none` 仅约束 LV1（LV2 本就是集群内真实网络形态）。
   - **域内单例**（对裁决④单例原则的边界澄清）：宿主 `.cache/`（LV1 域）与 PVC（LV2 域）各一份，跨域仅一次传输；单例原则约束的是**域内不复制 N 份**（dataset 不进镜像、不随每个 Job 重下），不要求跨域也强制一份。
3. **手册含 sudo 边界**（§3.3）：docker/minikube/kubectl agent 直跑；`nvidia-ctk cdi generate` 等 sudo 动作给命令请用户执行，agent 不反复重试。

## 意外与坑

1. **"pod ↔ pod 共享"误解澄清**：用户问 "where is the data" 时暴露的事实链——宿主硬盘 → minikube 节点容器目录（docker driver，数据物理落节点容器 `/data/`）→ PV → PVC → pod 挂载。pod 不能直接挂宿主路径（minikube 节点 FS ≠ 宿主 FS），这正是三选一问题的根源；storageclass `standard`（provisioner `k8s.io/minikube-hostpath`，Delete 回收）为集群既有事实，实测确认。
2. **resume 后 GPU=0 是常态，非事故**（本次会话实战复现并修复）：resume 成功但 allocatable GPU=0——plugin pod 是上次运行的旧 pod，比节点设备就绪更早创建（时序竞态）。按手册 §3.2 `kubectl -n kube-system delete pod -l name=nvidia-device-plugin` 删 pod 重建后 GPU=4。教训固化进手册 §2.1（必检第二条不过就走 §3.2），避免后续 agent 把它当 CDI/驱动事故误诊。
3. 手册 §1 集群事实表以实测为准（profile `nano-stack`、k8s v1.34.0、4C/6G、time-slicing replicas=4 自管三件套而非 addon）——写手册时逐项核对，不凭记忆。

## VERIFY

| 判据 | 结果 |
|---|---|
| 集群 resume + 三条必检全过 | ✅（GPU=0 → §3.2 修复 → 4） |
| storageclass/PVC 落点实测（`kubectl get sc` → `standard`） | ✅ |
| C5 契约 v2.1：§0 dataset 行 / §5 定案行 / §8 v2.1 行三处一致 | ✅ |
| topic §6 开放点 4 关闭、§7 裁决⑥入档、§7 与契约 §5 表述一致 | ✅ |

## 状态

本 Topic（C5 收口 + minikube 手册）完成，待回写甘特图（无新增条目，c5 已 done）。
