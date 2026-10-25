# root/029 · DeepSeek-V4.1-Flash 三引擎对比 + 官方实现导图（issue #29）

- 日期：2026-10-25
- 线：root（仓库级：doc/ + nano-model 工具包，不碰其它线代码）
- 触发：issue #29「三引擎实现对比与可视化（vLLM / SGLang / DeepInfer）」

## 交付

| 产物 | 位置 | 说明 |
|---|---|---|
| 对比文档 | `doc/topics/issue29_v41_flash_arch.md` | 官方 config 基线、三引擎入口、3 张 mermaid 结构图、8 维度差异表（每格带 `file:line`） |
| 类图 | `doc/figures/classes_{vllm_v41,sglang_v4,deepinfer_v41}.svg` | pyreverse 产物，30 / 13 / 49 节点 |
| 类图管线 | `nano-model/src/v4_1/viz.py` | pyreverse → dot 清洗 → graphviz SVG，纯 AST，不 import 引擎 |
| 导图管线 | `nano-model/src/v4_1/export_graph.py` | 官方 `Transformer` 实例化后导 TorchScript / TensorBoard |

## 决策

1. **画图工具换过三轮，每轮都有硬阻塞，记录如下**（避免后人重走）：
   - **pyreverse（UML 类图）**：可用，但只表达类关系，用户判定「丑、不直观」；保留为附录图。
   - **Netron + TorchScript**：`torch.jit.trace` 成功，但 Netron 的 aten 白名单缺 15 个算子（`copysign`/`masked_fill_`/`slice`/`to`/`unflatten`/`bitwise_xor`…），页面直接报 `X is not a function`，不可用。
   - **Netron + ONNX/.pt2**：`torch.export` 在 `official/model.py:896` 的 `bincount(...).tolist()` 失败——数据相关控制流，除非改官方 MoE 代码。
   - **TensorBoard `add_graph`**：唯一跑通的可交互方案（SVG 矢量渲染）。
2. **「图糊」不是位图放大**：实测 SVG 为 1:1（DPR=1），字号 5–6px、默认 fit 180%、总 1841 节点，所以观感糊；放大到 ~400% 后为 12–14px 且不失真。后续若要在默认视角可读，需给 trace 加模块命名域（`Transformer/layers/0`）让 TensorBoard 按层折叠——**未做**。
3. **缩放 config 而非发布尺寸**：4 层 / dim 256，但三种 `compress_ratios`（0/2/1）都出现，engram、hc、indexer、cross-layer 共享全在；552B 本机建不起来。
4. **CPU 导图必须装两个 shim**：`hc_split_sinkhorn` 按 `official/kernel.py:407-474` 公式用 torch 复刻；`sparse_attn` 用零输出占位（拓扑保留、数值无意义）。这是唯一偏离官方执行路径之处，已在 doc 中声明。
5. **大件不入库**：`figures/*.pt`（35MB TorchScript）、`figures/tb/`（TensorBoard event）为可重生成产物，加 `.gitignore`；`official/` 为官方 HF 仓库 `inference/` 的 6 个文件原样拷贝（`model.py`/`kernel.py`/`engram.py`/`vision.py`/`image_processor.py`/`generate.py`，一行未改），入库以保证导图可复现；若上游 license 不允许再分发，删该目录并按上游仓库重新获取即可，`export_graph.py` 不依赖本地改动。

## 关键事实（机器核对，非推断）

- `len(compress_ratios) == n_layer + nextn`：DeepInfer 在 `hugging_face/config.py:151` 直接 assert；官方 config 43 = 40 + 3。
- 三引擎同题不同解法：vLLM 类级策略 `_select_dsv4_attn_cls`（`nvidia/model.py:196`）；SGLang 单类 `MQALayer` + `compress_ratio_override`（`deepseek_v4.py:2068`）；DeepInfer 组合式 `V4AttentionBase` + `SharedLayerTopology`。
- DeepInfer 独有：yoco prefill 截断（按 `n_prefill_layer` 切 prefill/consumer）、显式 KV 格式 `V41_FORMAT=(64,133)`。

## 验证

- LV1 容器内：`python -m v4_1.viz --print-counts` 输出节点数 30/13/49（与 doc 表一致）；`export_graph.py --format tensorboard` 生成 event，TensorBoard `/info` 返回 tags=`step1`。
- 图形可用性以浏览器实测为准（TensorBoard Graphs 页可渲染、可缩放）。

## 遗留

- E2（HTTP Range 读 48 个分片 header 反算参数量对 552B）未做。
- TensorBoard 按层折叠（命名域）未做。
- `doc/topics/issue29_v41_flash_arch.md` 的 mermaid 在 GitHub 上需同时提交才渲染（本 PR 已含）。

本 Topic 完成，待回写甘特图。
