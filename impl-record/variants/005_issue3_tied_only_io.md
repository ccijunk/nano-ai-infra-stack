# variants/005 · issue #3 修复：untied save/load 显式拒绝，代码向 C1 对齐（tied-only 收口）

日期：2026-10-18｜线：variants｜来源：GitHub issue #3（bug，2026-10-09 全仓 review）｜设计：doc/topics/issue3_tied_only_io.md（DESIGN v1，用户裁决 = issue 方向 b）

## WHAT

Bug：`save_pretrained` 无条件过滤 `lm_head.*`、`load_pretrained` 只装 backbone → `tie_word_embeddings=False` 时 roundtrip 后 lm_head 停留随机初始化，**静默丢失**（C1 只定义 tied 落盘规则，代码却把 untied 也静默按 tied 处理——代码替契约做了决定）。

修复（方向 b，~20 行 + 回归测试）：

- `save_pretrained` 入口（**任何文件系统副作用之前**）与 `load_pretrained`（config 读入后、构造模型前）显式 `raise NotImplementedError`，消息含 C1 依据与未来路径（"untied 落盘 = issue #3 方向 a，未来 Topic 再议"）——报错即文档，同 KDA flash 豁免风格
- untied **内存构造不受影响**（`NanoModel(untied_cfg)` 仍合法，实验可用）——拒绝面仅 save/load IO 路径
- selftest 增 V12（三断言：untied save 拒绝且目录零副作用 / untied load 拒绝（仅给 config.json）/ untied 内存构造 lm_head 与 embed 不同源），V6-V11 tied 路径零改动

选 b 不选 a 的关键：C1（weight_format.md L26）「lm_head 不存」规则本来就以 `tie_word_embeddings=true` 为前提——b = 代码向契约对齐，**零契约修订**；a 需要动 root 线冻结件并补 untied 键表。全栈佐证：nano-deepspeed `tp_nano_model.py` L119 早已 `assert config.tie_word_embeddings, "C1 约定 tied lm_head"`——tied-only 是既定约定，nano-model 是唯一漏网点。

## VERIFY（GPU，LV1-b 容器，45/45 全过 = V1–V12 + M1–M7 + S1–S8 + K1–K9 + E1–E6 + F1–F3）

命令：`docker run --rm --gpus all --network none -v "$PWD":/w -w /w -e PYTHONPATH=/w/nano-model/src nano-stack/base:torch-cu13-py312 python3 -u -m nano_model.selftest`

- `PASS V12 untied IO rejected ['save 拒绝（副作用前 fail-loud）', 'load 拒绝']（消息含 C1 依据；untied 内存构造不受影响）`
- tied 路径回归：`PASS V7 C1 conformance 46 keys, bf16`、`PASS V8 roundtrip load==load bitwise`——零影响

## 教训

1. **「契约只定义了 X」的代码必须对非 X 显式报错，而不是静默套用 X 的规则**：save 的注释写着"tied 权重与 embed 同源，按 C1 不落盘"，但过滤条件没有 tied 前提检查——注释为真、代码为错，说明**注释不能替代守卫**。config 加了 `tie_word_embeddings=False` 分支（L28-29）那天，save/load 就欠一条对称的守卫。
2. **全栈范围 grep 先于修复方案**：动手前 grep `tie_word_embeddings` 发现 T2 已有 assert tied 先例、engines 适配器各自处理——tied-only 是既定栈约定，b 方案从"两个选项之一"变成"唯一自洽选项"。修复类 Topic 的方案论证一半在仓库现状里。
3. **fail-loud 的位置是契约的一部分**：save 的拒绝放在 mkdir 之前（V12 断言目录零副作用），load 的拒绝放在 safetensors 读取之前（V12 只给 config.json）——"会报错"不够，"在哪一步报错"决定调用方状态是否干净。

## 边界遵守

- 设计文档先于实现（DESIGN v1 → IMPLEMENT），用户裁决（方向 b）记录在案
- 记录边界：variants 工作只记 stack 侧 impl-record/variants/005，harness 侧无记录（root/012 边界裁决）
- 只动本 Topic 文件（model.py / selftest.py / 设计文档 / 本记录）；C1 契约零改动（b 方案的核心收益）
- C5 合规：LV1-b 容器内挂载运行，`--network none`，宿主零依赖

## Pending

- commit 信息带 `fixes #3`——push 到 GitHub 默认分支时 issue 自动关闭（push 归集成方 pending）
- 方向 a（untied 落盘键表）若未来需要：root 线 C1 修订 Topic（新增 `lm_head.weight` 键 + config 语义扩展），variants 侧再解禁 save/load
