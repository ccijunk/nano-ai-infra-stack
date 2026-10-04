# 016 · verify:gpu 重建到统一 base + 集群 GPU 复验（C4 清单收口）

日期：2026-10-04｜线：root｜前置：root/012（C4 契约）｜动作 = 012 验证清单第 2 条

## 决策

1. **无新决策**——本 Topic 是执行 root/012 已裁决事项：verify:gpu 从自带 torch cu126/py3.10 的旧栈（6.92 GB 复制反例）重建到 `FROM nano-stack/base:torch-cu13-py312`，并在集群里重拿 GPU 证据。
2. **证据必须重拿的原因**：旧镜像的 `cuda_available:true` 是 cu126/py3.10 组合下的证据；全栈换代 cu130/py3.12 后，集群内 GPU 透传在新组合下未被证明过——base 的 `--gpus all` 自检只覆盖宿主 docker（LV1 域），不覆盖集群（LV2 域）。
3. **手册沉淀**：本次竞态症状与 root/008 记录的不同——旧 plugin pod 呈 `Completed`（非 Running、无设备缺失日志），同一 §3.2 处置有效。症状行已补进 `minikube/AGENTS.md` §3.2。

## 意外与坑

1. **resume 后必检第二条再次命中**（GPU allocatable=0）：旧 plugin pod `nvidia-device-plugin-x5n5q`（23 分钟前）状态 `0/1 Completed`。删 pod → DS 拉起新 pod（9s Running）→ allocatable=4。印证手册 §2.1 "GPU=0 是常态" 的判断，且症状谱系 +1（Completed 变体）。
2. **旧镜像变 dangling**：同 tag 重建后，旧 6.92 GB 镜像转为 `<none>`（`b8f7cf962b97`，5.87 GB 层）——正是"第二份 torch"的尸体，`docker image prune` 可回收（连同早期失败构建的 468 MB 中间层）。

## 验证（C4 §6 自检 + C5 R4 机器可读判据）

| 判据 | 结果 |
|---|---|
| 镜像体积：复制 torch 消除 | 6.92 GB → **5.89 GB**（= base 5.89 GB + verify.py 薄层） |
| GPU pod `VERIFY_JSON` | `{"torch":"2.9.1+cu130","cuda_available":true,"device_name":"NVIDIA GeForce RTX 3050 Ti Laptop GPU","matmul_ok":true,"device_used":"cuda"}` |
| CPU pod `VERIFY_JSON` | `{"torch":"2.9.1+cu130","cuda_available":false,"matmul_ok":true,"device_used":"cpu"}`（fallback 路径同栈验证） |
| 必检三条（重建后） | Ready / GPU=4 / plugin Running ✅ |
| 012 清单第 1 条（当日早些时候实测） | base 自检 `2.9.1+cu130 / 13.0`、pytest 9.1.1、`--gpus all` cuda_available=true ✅ |

## 状态

C4 验证清单两条全勾（已回填 root/012）。本 Topic 完成，待回写甘特图（无新增条目，c4 已 done）。
