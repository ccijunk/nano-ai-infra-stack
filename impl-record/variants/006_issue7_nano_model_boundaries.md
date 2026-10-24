# variants/006 · issue #7 Batch A：nano-model 数值边界加固（5 文件 + F5 回归）

日期：2026-10-24｜线：variants｜来源：GitHub issue #7（Minor backlog，Batch A = nano-model 5 项）｜设计：无独立设计文档（边界修复，逐项修法在 issue review 中定稿）

## WHAT

issue #7 nano-model 部分五项，全部为**数值/语义边界**（常规输入下不触发，退化输入下静默错或性能塌方）：

1. **MLA append-only 前提未断言**（mla.py）：cache 路径下 causal mask 行用 `s_prev+i` 推导，RoPE 用真实
   positions——两者不一致（非连续 positions）时可见性静默错误。修：cache 分支内断言
   `positions[b,i] == s_prev+i`，违反 raise ValueError（快速失败优于静默错）。prefill 无 cache 不需要：
   mask 与 RoPE 同源 arange，相对顺序即因果。
2. **flash online softmax 0/0**（flash_softmax.py）：`acc / l` 在 l=0 时产生 NaN。l=0 ⟺ acc=0（p ≤ 1 故
   重缩放链路恒 0；l 上溢需 >65504 可见 key，fp16 也不可达）→ 单 `safe_l = where(l>0, l, 1)` 足够，
   0/0 归 0。docstring 同步修正「因果下每行必有可见 key」表述：q_offset ≥ 0 时每行至少可见 key 0，
   真正退化输入是 S=0 空 KV。
3. **KDA e^A 上溢**（kda.py）：`A.exp()` 在 fp16（A > 11.09）溢出 inf → `inf·0=NaN` 且 sigmoid(-inf)=0
   使 α 塌缩。修：`clamp(max=80)`——e^80 已使 sigmoid 饱和（|z| 常规量级下 80|z| > 4），零语义影响。
4. **MoE 逐专家 GPU sync**（moe_ffn.py）：循环内 `counts[e].item()` = E 次 host-device sync。修：一次
   `counts.tolist()` 后 enumerate。另 `last_aux_loss` 挂活图引用会拖住整张 probs 计算图——aux loss 设计
   为仅观察暴露（T2c 训练消费时取活图值），加 `.detach()`。
5. **argsort 平票不确定性**（swa_csa.py 三处：full 池排序 / reindex 池内排序 / decode top-k）：-inf 平票
   与截断边界在不同 run/device 下顺序不稳定。修：三处加 `stable=True`（按索引定序）。

回归测试：selftest 增 **F5 flash q_offset + degenerate rows**（手工全量 softmax 参考，防同源循环论证）：
① q_offset=15 位移因果（S=20 前缀缓存 + Tq=5 续写，MLA flash decode 同构场景）vs 参考 mask
`k_global > off+i`；② S=3 < Tq=5 尾行 qpos 超出全部 key（全可见），finite 且等参考；③ S=0 空 KV
→ 输出恒 0 而非 NaN。main 接线后汇总行 F1-F3 → F1-F5。

## 决策

- flash 用单 where 而非双 where：数学上 acc=0 ⟺ l=0，第二个 where 无增量价值。
- kda clamp 值 80 的依据：sigmoid 饱和阈值 ~4，80 已深度饱和；且 80 本身 fp16 可表示（e^80 ≈ 5.5e34
  不落 fp16，clamp 后值域 [0,80]）。参考实现 `_ref_kda`（K3）不改：A 初始化为 0，e^0=1，无上溢路径，
  且参考实现职责是数学同构而非工程加固。
- MLA 断言用 raise ValueError 而非 assert：`python -O` 会剥 assert，数值正确性守卫不应被优化开关静默
  关闭；与本文件既有参数校验（L82-83 成对 cache 检查）风格一致。
- moe `.tolist()` 只改方案 A 循环；forward_grouped_b 的 `counts.max().item()` 是单次 sync，不动。
- 离线验证前提：nano-model 无 transformers 依赖 + corpus 在地 → LV1-a 纯 `--network none` 可跑全量。

## VERIFY（GPU，LV1-a 容器，46/46 全过 = V1–V12 + M1–M7 + S1–S8 + K1–K9 + E1–E6 + F1–F5，EXIT=0）

命令：`docker run --rm --gpus all --network none -v "$PWD":/w -w /w/nano-model -e PYTHONPATH=/w/nano-model/src -v "$PWD/.cache":/opt/cache -e HF_HOME=/opt/cache/hf nano-stack/base:torch-cu13-py312 python3 -m nano_model.selftest`

关键结果：F5 三段全过（q_offset=15 max|d|=3.58e-07；S=3<Tq=5 尾行 finite；S=0 → 0）；既有 45 checks
零回归（M5 append decode / S3 top-k / S7 reindex 在 stable=True 后仍 bitwise/allclose 一致）。

## 残留声明

- issue #7 其余各项归 Batch B（nano-aibrix/mock-engine/nano-kvcache）与 Batch C（部署/文档），另记录。
- C4 §3 loadgen httpx 依赖漂移属 root 线契约修订，本批不触碰。
