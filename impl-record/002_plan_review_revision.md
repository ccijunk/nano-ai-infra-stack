# 002 · PLAN 复审修订（T1 垂直切片 + 语料/维度补全）

日期：2026-10-02

## 决策（复审结论 → 修订项）

1. **T1 拆垂直切片 T1a–T1e**：T1 原为单 Topic 但塞了 4 族 attention × 2 执行策略 + FFN registry + tokenizer + safetensors，违反「一次一个 Topic」纪律。改为 T1a（GQA 核心 + tokenizer + safetensors + registry 接口，T2 的启动条件）→ T1b MLA → T1c SWA+CSA2 → T1d KDA → T1e MoE-FFN + 执行策略收口。收益：链路最早端到端跑通，变体逐个挂 registry 顺带检验接口可插拔性。
2. **nano MLA 维度定界**：原 512/64 为 DeepSeek 尺度，d_model=128 装不下；PLAN 给出建议值 nope=32 / pe=16 / latent=64（T1b DESIGN 定稿）；KDA/GQA head_dim=32。
3. **T2 训练语料**：tiny-shakespeare（~1MB，char-level，与 T1 tokenizer 对齐）——原文只有「loss 单调下降」无数据来源。
4. **文档一致性**：状态行更新（T0 仓库落地已完成）；目标图与求职映射的 `nano_aibrix` → `nano-aibrix`（原则 10）；T1 资产表加注「harness 内部，本公开仓库不可见」（stack 已是公开作品集仓库，避免外部读者引用悬空）。
5. **T5 资源备忘**：单机 minikube 瓶颈预计是 RAM 不是 VRAM——kube-prometheus-stack 安装时压低 Prometheus/Grafana resource request。

## 意外

无（复审由用户要求发起，5 项修订全部来自复审发现，无实现层踩坑）。

## 验证

- [x] 全文 grep `nano_aibrix` 仅命中 1 处 = `src/nano_aibrix/`（原则 10 的包名，有意保留，非残留）；目录名与正文引用均已为 nano-aibrix
- [x] T1 表格 4 行均含 sub-topic 列与 nano 维度列
- [x] 状态行与 T0 标记与 impl-record/001 事实一致
