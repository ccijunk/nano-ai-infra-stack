# 015 · T5c nano-kvcache —— C6 冻结 + 两层 KV 库三关全绿

> 编号注：原 011_t5c 与 011_kpa 撞号（后者先提交，违反「编号 = 该线目录最大编号 + 1」）。
> 因 012（T6）、013（issue #1）、014（issue #2）已被占用，按 main 当前最大编号 + 1 renumber 015。
> 交叉引用已改：t6 设计文档 / 需求分析 / 012 记录前序；PLAN.md 内旧号属 root 写域，留待集成回写（declared）。

日期：2026-10-07 ｜ 线：platform ｜ 前序：010（LV2 验收）

## 用户裁决（入场路径）

"can you skip T4, T5c nano-kvcache T6 first?"——T4（mini-sglang fork）推迟，platform 线先 T5c 再 T6（单引擎 demo 先行，T4 后补增量）。gantt 的 T6 after t5c 满足；T4 缺位 = T6 双引擎卖点降级为 declared。

## 产出

- `nano-kvcache/`：src layout 库（LRUL1 / FileSystemL2 / TwoTierCache + C6 format）+ 16+2 测试 + Dockerfile（L2 FROM slim，numpy only）+ manifests/lv2_pvc_share.yml
- **C6 v1.0 冻结**：`doc/contracts/kv_share_format.md`（root/017 预授权 T5c DESIGN 时定稿）——路径 `<root>/<model_id>/<hash:016x>.bin`、8+4n 自描述头、tmp+replace 原子性、PD sidecar 预留
- DESIGN：`doc/topics/t5c_nano_kvcache.md`（production mapping：aibrix cache_manager / lru.py / shfs.py / tensor_serializer 四锚 + vllm kv_offload 最小公分母）

## 验证（C5 三级）

- **LV1-a**（py312-slim）：16 passed + 1 skipped（torch 测试自动跳）
- **LV1-b**（engine:vllm 真 bf16）：18 passed——bf16 块位精确往返（uint16 容器还原）
- **LV2**（minikube 单 pod 双容器共享 PVC）：writer put 3 块 → reader（空 L1、无共享内存）全命中 + 未知 hash miss

## 决策与意外

1. **bf16 `.numpy()` 抛 TypeError**（numpy 无 bf16）——接缝修复：`t.view(torch.int16).numpy().view(np.uint16)` 位模式容器。C6 §3 的 uint16 容器约定由本发现坐实（写契约时是设计意图，跑通时才发现是唯一可行路）。
2. **bytes 入边砍掉**：C6 §3 dtype 表无裸字节码；真实引擎缝只传张量（kv_offload.py `blocks: list[Any]` 的 Any = 块张量视图）。设计初稿"bytes 原样存"是 YAGNI 违例，测试先红、边界收窄。
3. **LV1 双模式验证纪律（新沉淀）**：镜像内安装包 ≠ 挂载工作树。`PYTHONPATH=/app/src` 测工作树（开发回路）；不带它测镜像安装包（交付物回归）——本次抓出"15 只过的是旧代码"假绿。镜像重建后两模式各自全绿。
4. **minikube hostPath 指向 VM 内部**（非宿主）——LV2 干脆测交付物镜像，工作树验证留给 LV1，分层更干净。
5. C6 冻结后零修订：decode 的 bad-magic/version/truncated → miss 语义在 V4 中一次跑绿。
