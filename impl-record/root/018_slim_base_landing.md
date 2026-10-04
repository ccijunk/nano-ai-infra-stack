# 018 · 落盘 `base:py312-slim`（C4 §3「T5 前落盘」兑现）

日期：2026-10-04｜线：root｜触发：用户「go ahead T5」授权——platform 分期 2 唯一阻塞点是本镜像（root/017 记录了阻塞状态），C4 §3 自身排程即「T5 前落盘」。

## 决策

1. `docker/Dockerfile.slim`：`FROM python:3.12-slim`，**附加内容 = 无**（C4 §3 表格既有裁决——L2 依赖归 L2 自装，本层只钉解释器）。无 torch/CUDA：平台层组件（gateway/loadgen）不需要 GPU 运行时，FROM torch base 会白拖 5.89GB。
2. 构建按 C4 R4：`docker build -f docker/Dockerfile.slim -t nano-stack/base:py312-slim docker/`（上下文 = `docker/`）。
3. 自检（§6 新增行）：`docker run --rm --network none nano-stack/base:py312-slim python3 -c "import sys; assert sys.version_info[:2]==(3,12); ..."` → `slim ok 3.12.15`。

## 意外与观察

- legacy builder 把 `docker/wheels/`（612MB torch 轮子）也送进了 build context——Dockerfile.slim 不 COPY 它，纯传输浪费。根因：legacy builder 不支持 per-Dockerfile ignore，而 wheels 是 Dockerfile.base 的必需品。接受（本地 daemon 传输，秒级）；未来处置选项：BuildKit + named context，或 torch 改容器内直取后 wheels 退役再瘦身。

## 消费方

- `nano-stack/gateway:t5`（platform 分期 2，本次随即构建）
- `nano-stack/loadgen:t6`（T6）
