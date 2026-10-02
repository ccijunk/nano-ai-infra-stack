# 007 · T1a DESIGN——设计文档 + C1/C2 契约冻结稿

日期：2026-10-02

## 决策

1. **C1 = HF Qwen3 命名约定**（模型侧车 config.json 同 NanoConfig 字段）：基座证据
   nano-vllm `loader.py:12-28` 直接加载该命名 → T3 适配退化为 config 构造，无权重改名层。
   `lm_head` 不存（tied）；bf16 存储。
2. **模型尺度**：hidden=256 / 4层 / GQA 8:2 heads / head_dim=32 / SwiGLU 768 / vocab=语料char /
   ctx=1024 → ≈3.0M 参数，KV 1KB/token（1024 上下文 1MB——time-slicing 演示友好）。
3. **C3 形态**：registry.py 代码即规范；变体以类属性 `kv_org: KVOrganization`
   （pools / per_token_bytes / layout）声明 KV 组织 = T3 block manager 分池依据；
   执行策略是 forward 参数 `attn_impl`（T1a 仅 naive，flash 归 T1e）——不预建策略类。
4. **C2 范围**：completions + /v1/models + /health + /metrics 四端点；错误体 OpenAI 风格同构；
   指标 7 项 `nano_*`（ttft/tpot/queue/kv_utilization 是 T5 autoscaler 信号）；
   chat/SSE/logprobs 显式非目标；`seed` 字段入契约（跨引擎一致性验证依据）。
5. **训练态自包含**：nano_model 无 context/thread-local、无 paged cache、无 TP——
   引擎概念不倒灌训练模型，T3 以适配器桥接。
6. 新增验证 V1–V11（selftest 机器可验证），含 C1 符合性（V7）与训练冒烟（V10，单进程非 T2）。

## 意外

- 用户问 C1/C2/C3 定义物在哪 → 发现 C1/C3 缺路径（root/006 已修）；本次 DESIGN 落地三份
  定义物中的两份（C1/C2 md），C3 = IMPLEMENT 阶段的 registry.py。

## 验证

- [x] 设计文档 doc/topics/t1a_core_slice.md（what/why + 签名 + V1–V11 + 源码映射）
- [x] doc/contracts/weight_format.md v1（key/shape/dtype 表 + 侧车 + 兼容性规则）
- [x] doc/contracts/server_api.md v1（端点 + 请求/响应 + 错误 + metrics schema）
- [ ] V1–V11（IMPLEMENT 后）
