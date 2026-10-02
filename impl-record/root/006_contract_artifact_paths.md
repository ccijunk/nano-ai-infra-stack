# 006 · 三契约补齐定义物路径

日期：2026-10-02

## 决策

用户问 "what is C1 C2 C3 where do you define?"——暴露 C1/C3 没有指定定义物路径
（只有 C2 有 `doc/contracts/server_api.md`）。修订 PLAN T1a bullet：

- C1 → `doc/contracts/weight_format.md`（safetensors key/shape/dtype 表）
- C2 → `doc/contracts/server_api.md`（不变）
- C3 → 代码即规范：`src/nano_model/registry.py` + 签名表见 T1a 设计文档

均为 T1a 交付物，本修订只是把「在哪定义」写死，无内容变更。

## 意外

无。

## 验证

- [x] PLAN T1a bullet 三契约均含定义物路径
