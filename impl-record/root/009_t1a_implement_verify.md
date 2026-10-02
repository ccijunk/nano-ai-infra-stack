# 009 · T1a IMPLEMENT + VERIFY——核心切片全过 V1–V11

日期：2026-10-02

## 决策

1. **C1 键前缀实现修正**：save 用 `NanoModel.state_dict()` 全量过滤 `lm_head.*`
   （tied 同源不落盘），键天然带 `model.` 前缀；load 剥前缀后对 backbone
   `load_state_dict(strict=True)`——缺 key/多余 key 都报错，符合契约"未知 key 不跳过"。
   初版用 `self.model.state_dict()` 键无前缀，被 V7 抓住。
2. **注册副作用入 `__init__.py`**：`from . import attention, ffn`——否则
   `from nano_model import NanoModel` 不触发注册，默认构造 KeyError。
   selftest 曾因自身直接 import 两模块而侥幸通过；调试脚本复现后修复。
3. **V5 测试逻辑修正（实现无错）**：不变性验证必须固定内容对 (q0,k0) 只变绝对位置；
   初版 s_shift 用了 k_{p+r}（另一条随机向量），性质前提不成立。定位路径：
   正交性检查（rot(q,p)·rot(k,p)=q·k ✓）+ forward vs 手工 rot 逐位对照 → 收敛到测试自身。
4. **依赖补 numpy**：safetensors 存 bf16 走 numpy 转换路径（torch 2.14 + safetensors 0.7）。
5. 执行策略参数走 `attn_impl="naive"` 非法值 raise NotImplementedError（T1e 扩展点已埋）。

## 意外

- 沙箱阻止 CUDA 设备探测（/dev/nvidiactl），GPU 验证需绕过沙箱执行；
  device=cpu 回退逻辑本身工作正常（沙箱内曾全绿到 V5）。

## 验证（机器输出）

```
$ uv run python -m nano_model.selftest   # RTX 3050 Ti, device=cuda
PASS V1 shapes (2, 16, 65)
PASS V2 causality
PASS V3 gqa semantics max|d|=2.09e-07
PASS V4 rmsnorm
PASS V5 rope invariance
PASS V6 registry listing ['gqa']/['dense']
PASS V6 registry rules per_token/layer=256B
PASS V7 C1 conformance 46 keys, bf16
PASS V8 roundtrip load==load bitwise; max|d| vs fp32=6.95e-03
PASS V9 tokenizer vocab=53
PASS V10 train smoke loss 4.231 -> 2.601 (ln(V)=4.17)
PASS V11 generate len=39
all 12 checks passed (V1-V11)
```

- V10 loss 4.231→2.601：50 步降 38%，可训练性成立（T2 分布式训练的基线参考）
- V8 max|Δ|=6.95e-3 < 1e-2（设计容差）；两次 load 逐位相等（确定性成立）
- C1 v1 / C2 v1 依约在 VERIFY 全过后生效冻结

## 与设计的偏差

无（V9 vocab=53 是 5000 字符子集的预期行为，全语料 65 由 T2 使用）。

## 副产物

- data/tiny_shakespeare.txt 已下载（gitignore，T2 共享）
- C3 消费接口就位：KVOrganization(pools=1, per_token/layer=256B, layout="paged_kt_vt")
  供 T3 block manager；T1b–e 挂变体零改 model.py

## 教训

1. 测试失败先查测试自身的前提（V5 是测试错不是实现错）——验证器也是代码
2. 注册模式的副作用 import 必须在包入口保证，不能依赖消费者记得 import 子模块
