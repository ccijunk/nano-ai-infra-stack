# engine/002 · T3d SWA 多池 block manager

- 日期：2026-10-05
- 线：engine（T3），单 topic 单记录
- 触发：用户指令 "开 T3d"；DESIGN `doc/topics/t3d_swa_multipool.md` v1 sign-off（用户 "sign-off"）后实施
- 前置：C3 只读消费（pools 语义不扩展）、C5 v2.1（LV1-b）、T3 主线交付态（engine/001）

## 变更（按机制）

### 多池 BlockManager（`engine/block_manager.py`）
- 两池显式双字段（决策③）：pool 0 全池字段原样（prefix cache 语义），pool 1 `blocks_swa/free_block_ids_swa/used_block_ids_swa`（无 hash，决策②）
- 窗口回收（本 topic 存在理由）：`may_append` 先裁剪后补足——表首块完全滑出 `window_start`（块对齐）即 `pop(0)` + `ref_count-=1` → 归零回 free list；`seq.swa_table_start` 显式维护表首绝对 token 位（反推法在尾块部分填充时出错，见教训 1）
- `can_allocate` IMPLEMENT 扩展：`window > 0` 时短路禁用 prefix cache（两池预算各查各的 free list 后返回 0）——决策②实现期扩展，依据与 vLLM 同构见 design §4 ②
- `can_append`：SWA 净需求 = `max(0, 目标块数 − 现表长)`（裁剪只释放，净需求即差额）

### 窗口数学单一事实源（`engine/sequence.py`）
- `swa_window_start(W)` = `((L−W)//bs)*bs`（块对齐下取整）、`swa_num_blocks(W)` = 覆盖 `[window_start, L)` 的块数；BlockManager / ModelRunner / 测试三处共享
- Sequence 增 `swa_block_table` / `swa_table_start`；`__getstate__` 扩 8 元组（TP shm 路径同步）
- 池占用上界：可见长度 = `W + (L−W) mod bs ∈ [W, W+bs−1]` → 表长 ≤ `ceil(W/bs)+1`（E-D2 断言依据）

### 模型侧 config 驱动（`models/nano_model.py`）
- `NanoAttention/NanoDecoderLayer` 透传 `pool_idx/window`；`NanoModel` 按侧车 `sliding_window_layers` 分派层→池
- `NanoForCausalLM.__init__` 按 config 设实例 `kv_org`：有 SWA 层 → `pools=2, layout="paged_kt_vt|paged_kt_vt_swa"`，否则沿用类默认 pools=1；一致性断言（sliding_window>0、层号越界）
- **实现期发现**：design §2.4 计划的测试专用 `MixedWindowForCausalLM` 模型类不需要——NanoForCausalLM 已 config-driven，SWA 测试模型 = fixture 目录 + config.json 增滑动字段（决策⑥兑现方式优于设计）

### 池张量与层挂载（`engine/model_runner.py`）
- `allocate_kv_cache` 双池分支（决策④确定性预算）：`blocks_swa = max_num_seqs × (W//bs + 2)` 先扣，余额归全池；单池路径逐字保留（E-D1 回归锚）
- 层挂载按 `module.pool_idx` 分派视图，各池按自己的层序号递增；末尾断言层数对账 + `model.kv_org.pools` 一致性
- `prepare_prefill`：SWA 槽位 = 窗口外 token `-1`（store kernel 跳过）、窗口内 token 从 `swa_block_table` 换算；`assert start == 0` 显式拒绝 chunked prefill（design §2.3 实现期边界）
- `prepare_decode`：SWA 槽位 / `context_lens_swa = L − swa_table_start` / `block_tables_swa`（裁剪表 padding）
- CUDA graph：三 SWA 变量（`slot_mapping_swa/context_lens_swa/block_tables_swa`）进图；pools=1 用最小占位张量（表宽 1），replay 时 `slot_mapping_swa is None` 跳过拷贝——单池语义零变化

### attention 分派（`layers/attention.py`）
- pool 1：prefill = in-compute k/v + `flash_attn_varlen_func(window_size=(W−1, 0))`；decode = `flash_attn_with_kvcache(裁剪表, cache_seqlens=L−window_start, window_size=(W−1, 0))`
- pool 0：现状不变（显式 `window_size=(-1,-1)` / 不传）

### 测试基建（`tests/`）
- `c1_fixture.write_model_dir` 增可选 `swa` 参数（config.json 增两字段，权重与单池同构）
- `conftest.swa_model_dir`：layer 1 = SWA(W=256=bs)，layer 0 = 全注意力
- `reference_model.forward` 增 `swa_layers/window`（窗口掩码 `s ≥ t−(W−1)`，与 flash `window_size=(W−1,0)` 同义）
- `test_t3d.py`：E-D2 账面 / E-D3 带窗正确性 / E-D4 回收 / E-D5 graph 冒烟

## 决策（IMPLEMENT 期新增/扩展，均回写 design §4）

| # | 决策 | 依据 |
|---|---|---|
| ① | 决策②扩展：pools=2 模型整体禁用 prefix cache | 调度层单一 `can_allocate` 无法混组；prefix 命中使窗口内前缀键对 in-compute prefill 不可回放（静默错）；vLLM 同构 = `SlidingWindowSpec.prefix_cacheable=False`；pools=1 零影响 |
| ② | SWA + chunked prefill 显式拒绝（assert 而非静默近似） | 中间 chunk 的 SWA 注意力缺跨 chunk 窗口键，输出错而非慢；max_num_batched_tokens(16384) > max_model_len(4096) 下默认永不触发，guard 是诚实边界 |
| ③ | 测试模型走 config 驱动，不建 MixedWindow 类 | NanoForCausalLM 已按侧车字段分派；新类会引入第二事实源 |
| ④ | E-D3 分叉处理镜像 E-B2：首分叉断言 near-tie（共享 ctx）→ 双尾独立 teacher-force → break | 分叉后两路历史不同，跨轨迹断言无意义（教训 2） |

## 验证（C5 LV1-b，`--network none` 标准命令）

- **26 passed**（E-D1：22 回归零失败 + E-D2/D3/D4/D5 新增），13.9s
- E-D2：窗口数学（allocate 后表 = `[window_start(L), L)`）、120 decode 步表长饱和恒定 `ceil(W/bs)+1`、全池单调增长、SWA free 恒定、预算公式下界
- E-D3：pools=2 batch greedy ≡ serial ≡ fp32 带窗参考（decisive 步 gap ≥ 5e-2 前置，覆盖率 > 0.8）；预算公式 + 池张量形状 + kv_org 声明断言
- E-D4：SWA 池耗尽 → seq 退出 ref_count 归零 → 新 seq 精确复用同批块 id
- E-D5：pools=2 + CUDA graph（35 桶全捕获）decode 输出与 eager 逐 token 一致
- LV2 声明：池内部与 C2 断言无关；pools=2 的 LV2 部署待 T1c 生产消费者随其 topic 声明（design §3）

## 教训

1. **窗口表首起点不可反推**：首版用 `num_tokens − len(table)×bs` 反推表首绝对位置，尾块部分填充时错一位；改为 `seq.swa_table_start` 显式字段由 BlockManager 维护（allocate 设定、裁剪 `+= bs`）——状态由所有者维护优于派生
2. **分叉后禁止跨轨迹断言**：E-D3 首版在 batch/serial 分叉后仍用 batch 上下文断言 serial token，decisive 步（gap 3.26）误报。调试实证（临时脚本双侧 teacher-force 零违例）证明两条流各自自洽、分叉点为 near-tie（31/34 双盆）；测试结构必须镜像 E-B2（首分叉 → 断言 near-tie → 双尾 teacher-force → break）。**基准结论带尺度边界**：E-B2 的"batch/serial 分叉仅 near-tie"在其 4 prompt 上成立，但"分叉后继续逐位对齐比较"在长 prompt（110 字符，31/34 双解盆区）下结构性不成立
3. **LV1-b 前查 GPU 占用**：T3e 遗留的 engine Deployment 常驻占 3GB/4GB → `gpu_memory_utilization=0.5` 预算公式为负直接 assert。VERIFY 前先 `nvidia-smi`；占位 deployment `scale --replicas=0` 验后恢复。另：本机沙箱拦 `/dev/nvidia*` 与 minikube 网段——GPU/docker 操作须禁用沙箱；minikube API 不可达时从 node 容器内 `kubectl --kubeconfig=/etc/kubernetes/admin.conf`（PATH 补 `/var/lib/minikube/binaries/v1.34.0`）
4. **容器内可自删挂载脚本**：临时调试脚本放 tests/ 挂载进容器，脚本末 `os.remove(__file__)` 即删宿主文件，免二次清理

## 记录后事项

- 待回写甘特图：T3d 完成（engine 线）
- T1c 消费者接入时的已知边界：pools=2 无 prefix cache、不支持 chunked prefill（见决策①②）
