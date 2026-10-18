# issue #3 · untied save/load 显式拒绝（tied-only 收口）

状态：DESIGN v1（2026-10-04）｜线：variants｜来源：GitHub issue #3（bug，2026-10-09 全仓 review 产出）

## 1. Bug 与裁决

`save_pretrained`（model.py L48）**无条件**过滤 `lm_head.*`，`load_pretrained`（L69-70）只装 backbone → `tie_word_embeddings=False` 时 roundtrip 后 lm_head 停留随机初始化，**静默**（无报错）。C1 契约只定义了 tied 形态的落盘规则，代码却把 untied 也静默按 tied 处理。

**用户裁决 = issue 方向 b**：保持只支持 tied，untied 进入 save/load 路径时显式 `NotImplementedError`（同 KDA 对 flash 豁免的收口风格，T1e 设计 §7①）。

依据：

- C1（`doc/contracts/weight_format.md` L26）「`lm_head.weight`：**不存**（tie_word_embeddings=true，加载方自行绑定）」——规则本来就以 tied 为前提，**b = 代码向契约对齐，零契约修订**（方向 a 需要动 root 线冻结件）
- nano-deepspeed `tp_nano_model.py` L119 已有同风格先例：`assert config.tie_word_embeddings, "C1 约定 tied lm_head"`
- 全栈现状：engines（nano-vllm/mini-sglang）的模型适配器读 config 分支处理，但 C1 键表 = HF Qwen3 风格 tied 形态；selftest/训练全用默认 tied

## 2. 接口（错误契约）

```python
# model.py · save_pretrained 入口（任何文件系统副作用之前）
if not self.config.tie_word_embeddings:
    raise NotImplementedError(
        "save_pretrained 仅支持 tie_word_embeddings=True（C1 §键表只定义 tied 落盘："
        "lm_head 不存，加载方自行绑定 embed_tokens）；untied 落盘 = issue #3 方向 a，"
        "未来 Topic 再议——现在显式拒绝，防 lm_head 静默丢失"
    )

# model.py · load_pretrained 读入 config 后、构造模型前
if not config.tie_word_embeddings:
    raise NotImplementedError(  # 同语义
    )
```

边界：untied 在**内存中依然合法**（`NanoModel(untied_cfg)` 正常构造与 forward，T2/实验可用）——拒绝面仅 save/load IO 路径。

## 3. 验证标准（C5 LV1，容器内 selftest）

| # | 检查 | 类型 | 断言 |
|---|------|------|------|
| V12 | untied save 拒绝 | 结构 | `NanoConfig(tie_word_embeddings=False)` → save_pretrained → NotImplementedError，消息含 "C1"，且**目录零副作用**（未产生任何文件——fail-loud 在副作用之前） |
| V12 | untied load 拒绝 | 结构 | 手写 untied config.json（无权重文件）→ load_pretrained → NotImplementedError（先于 safetensors 读取即拒绝） |
| V12 | untied 内存构造合法 | 独立语义 | untied 模型 forward 正常，lm_head 与 embed **不同源**（数值不等，对照 L27 绑定） |
| V7 回归 | tied roundtrip 不受影响 | 等价 | 既有 V7 全过（默认 tied 路径零改动） |

## 4. production mapping（C7）

| nano | 生产对标 | 级别 |
|------|----------|------|
| tied-only 落盘 + untied 显式拒绝 | HF transformers `PreTrainedModel._tied_weights_keys`（概念级）：tied 权重去重落盘、untied 全量落盘，两种形态都支持 | 概念映射 |
| 错误消息含契约依据（报错即文档） | 同 KDA flash 豁免风格（t1e_moe_flash.md §7①） | 仓库内先例 |

宿主：python 进程内 IO 方法（save_pretrained/load_pretrained）；语言 = Python（C7 判据同 T1a）。

## 5. 待裁决

无——方向 b 用户已裁决；错误消息文案实现期定稿。
