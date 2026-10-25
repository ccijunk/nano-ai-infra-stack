"""DeepSeek-V4.1-Flash 参照实现的可视化产物（issue #29）。

本包只做「看图 / 出图」，不实现模型：

- `viz.py`：pyreverse + graphviz 管线，对 vLLM / SGLang / DeepInfer 的 V4.1
  实现做静态类图（纯 AST，不 import 引擎、不需要 torch、不下载权重）。
- `figures/`：管线的产出（classes_{vllm_v41,sglang_v4,deepinfer_v41}.svg）。
- 结构对比与 8 维度差异表在 `doc/topics/issue29_v41_flash_arch.md`。
"""

__all__: list[str] = []
