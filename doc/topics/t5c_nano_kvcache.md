# t5c_nano_kvcache — 平台侧 KV 共享存储库（DESIGN v1）

线：platform ｜ 立项：root/017 ｜ 契约产出：C6 `doc/contracts/kv_share_format.md`（root/017 预授权"T5c DESIGN 时定稿"）

## 1. What / Why

**What**：`nano-kvcache/`（folder 组件，包名 `nano_kvcache`，src layout）——进程内**库**（非服务），实现 nano-vllm `KVOffloadTier` Protocol（结构化子类型，不 import nano-vllm）：

- **L1**：进程内 dict + LRU 驱逐（aibrix l1/eviction_policy 同构；s3fifo 选做不做）
- **L2**：文件系统连接器（aibrix l2/connectors/shfs 同构；PVC 挂载点，文件名 = block hash），C6 冻结磁盘格式
- **两层编排**：aibrix cache_manager 同构（get：L1→L2→None，L2 命中回填 L1；put：L1 + L2 write-through，同步语义——kv_offload.py "整块粒度同步"）

**Why**：T5b PD 路由的传输介质（root/017 §5：跨 pod 的只有 L2 共享存储，P/D 之间无直连）；T3 stretch 引擎侧 offload 的现成 tier；T6 demo 的 KV 复用卖点。

**边界（root/017 立项定义，有意不做）**：redis/infinistore/rdma 远程介质、独立 cache 服务进程、scheduler/worker 双侧状态机、chunk padding、TP 组同步、CUDA perf kernel（aibrix csrc）、异步管线。

## 2. 接口签名

```python
# src/nano_kvcache/l1.py
class LRUL1:
    def __init__(self, capacity_bytes: int) -> None: ...
    def put(self, h: int, arr: np.ndarray) -> bool:   # False = 容量不足放不下（含驱逐后仍不足）
    def get(self, h: int) -> np.ndarray | None:       # 命中刷新 LRU 位
    def capacity_bytes(self) -> int:

# src/nano_kvcache/l2_fs.py
class FileSystemL2:
    def __init__(self, root: str | Path) -> None: ...
    def put(self, model_id: str, h: int, arr: np.ndarray) -> None:  # C6 布局，tmp+rename 原子写
    def get(self, model_id: str, h: int) -> np.ndarray | None:      # 坏头/不存在 → None（不抛）
    def exists(self, model_id: str, h: int) -> bool:

# src/nano_kvcache/cache.py —— 对齐 KVOffloadTier 的三方法形态
class TwoTierCache:
    def __init__(self, l1: LRUL1, l2: FileSystemL2 | None,
                 model_id: str = "default") -> None: ...
    def put(self, block_hashes: list[int], blocks: list[Any]) -> None:
        # 接缝入边（库边界校验）：numpy 直取；torch 张量 .detach().cpu()，
        # bf16 经 int16 view → uint16 位模式容器（numpy 无 bf16，.numpy() 会
        # TypeError——实测发现）；bytes 不收（C6 §3 无裸字节码）
    def get(self, block_hashes: list[int]) -> list[Any | None]:
        # 返回 np.ndarray（CPU）；bf16 = uint16 容器（C6 §3）；引擎缝再 view 回 torch
    def capacity_bytes(self) -> int:                  # = L1 容量
    def stats(self) -> dict:  # hits_l1/hits_l2/misses/evictions/puts/bytes_stored
```

**张量形态**（C6 §2 输入）：块视图 = `kv_cache[:, :, block_id]` → `[2, L, block_size, H, D]`（[model_runner.py:125](../nano-vllm/nanovllm/engine/model_runner.py)）；bf16 主导，~1KB/token（root/028 尺度：10 万 token ≈ 100MB，CPU RAM/PVC 可承载）。

**依赖策略**：核心仅 numpy（`py312-slim` 基座可跑）；torch 仅 duck-typing 分支运行时探测（engine 进程内天然存在），不进依赖表。

## 3. C6 契约要点（定稿正文见 doc/contracts/kv_share_format.md）

- 路径：`<root>/<model_id>/<block_hash:016x>.bin`；hash = nano-vllm `BlockManager.compute_hash`（xxh64）——**C6 只锁布局与命名，hash 算法由调用方声明**
- 文件 = 自描述头 + LE payload：magic `NVKV`｜ver u8=1｜dtype u8（0=f32,1=f16,2=bf16-uint16容器）｜ndim u8｜rsvd 1B｜dims ndim×u32 LE
- 原子性：写 `<hash>.tmp` 后 `os.replace`——崩溃不留半文件
- PD 标记：预留 sidecar `<hash>.pd.json` 约定（T5b 消费），T5c 不实现
- 跨实例互通判据：writer 进程 put → 无共享内存的 reader 进程 get 逐字节相等

## 4. Production mapping（C7 §2）

| nano 机制 | 生产对标 | 宿主/语言 | 降级声明（三问过） |
|---|---|---|---|
| TwoTierCache get/put 流 | aibrix_kvcache `cache_manager.py`（L1→L2 编排） | 引擎进程内库 / Python（同款） | 零降级 |
| LRUL1 | `l1/eviction_policy/lru.py` + `l1/l1_cache.py` | 同上 | 同构；s3fifo/fifo 不做 |
| FileSystemL2 | `l2/connectors/shfs.py`（共享 FS 连接器）+ `l2/key_builders/simple_hash_key_builder.py` | 同上 | 只 FS 一种连接器（砍 redis/infinistore/eic/rdma） |
| C6 自描述头 | `l2/marshallers/tensor_serializer.py`（marshal 带元数据） | 同上 | 头 8+4n 字节 vs 完整 marshaller 栈 |
| tier 接缝语义 | vllm `v1/kv_offload/`（kv_offload.py 已锚最小公分母） | 同上 | 整块同步 vs 逐层异步 |

宿主拓扑：**引擎进程内库**——aibrix factory.py "Co-locate with worker process" 同款（root/017 §4 实测形态）；无独立服务进程。

## 5. 验证标准（C5，全部机器可验证）

**LV1-a（py312-slim 容器挂载 pytest，numpy only）**：
- V1 LRU 序：cap=2 块，put A,B,C → C 活 A 逐；touch B 后 put D → B 活（重插刷新）
- V2 记账：`capacity_bytes` 恒定；`stats.bytes_stored` 随驱逐回落
- V3 L2 往返：新 `FileSystemL2` 实例（无共享内存）get 逐元素相等
- V4 原子写：put 后无 `.tmp` 残留；坏 magic/ver 文件 → get 返回 None 非 crash
- V5 两层流：L1 miss→L2 hit→回填（`hits_l2==1` 且再 get `hits_l1==1`）；双 miss → None

**LV1-b（engine:vllm 镜像，torch 真 bf16）**：torch bf16 块 put → get uint16 容器 → `.view(torch.bfloat16)` 逐元素相等（C6 §3 bf16 容器判据）

**LV2（minikube 单 pod 双容器共享 PVC）**：initContainer put → 主容器 get 相等（PVC 跨容器共享 = PD 传输介质的机制证明）

**完成判据**：LV1-a/b 全绿 + LV2 Job 全绿 + C6 契约文件落盘。

## 6. 验收补遗（issue #11 第三梯队 T5c 部分 + issue #4 修复，2026-10-11）

原 §5 三关覆盖功能正路；本节补负向/并发/集群级场景（issue #11 "做完 feature 忘了写验收" 对照项）：

- **场景 A · 真 offload 路径**：lv2_pvc_share.yml 的 writer L1 从 1MB 缩至 256B——恰容 2 块 ×128B，第 3 块 put 触发 LRU 驱逐（断言 `evictions==1`），write-through 保证 L2 全量落盘；reader 空 L1 从 PVC 逐元素 get 相等。「L1→L2 offload/roundtrip 数值一致」从 write-through 直写升级为驱逐路径可见（issue #11 场景 1）。
- **场景 B · 损坏块 = miss 不 = 错误结果**（C6 §4 原子性判据）：新 `manifests/lv2_neg_corrupt.yml`——seed 容器 put 3 块后破坏**已发布**文件（garbage 覆写 + 截断）；reader 断言坏块 get → None（绝不返回错误数据）、好块数值不变、unknown hash miss、后续 put/get 不受污染。LV1 单进程负向（V4）已有，此为集群级载体（issue #11 场景 2）。
- **场景 C · 共享 FS 并发读写一致性**：新 `manifests/lv2_concurrent.yml`——双主容器并发对同一 20-hash 集交错 put（各写各值），每轮 get 断言「结果 ∈ {vA, vB}」——原子发布判据（读者永远看到某一个完整写者的值，绝无交错垃圾）；两写者落 sentinel 文件，judge 容器等齐后收尾：全 hash 可解码 + 无 `*.tmp` 残留（issue #11 场景 3）。
- **issue #4 修复（场景 B/C 的负向载体前置）**：`put()` 的确定性 tmp 名 `<hash>.bin.tmp` 在共享 FS 上被两个写者交错覆写 → `tempfile.mkstemp` 唯一 tmp 名（写完仍 `os.replace`，C6 §4 语义不变）；`decode()` 的 `np.frombuffer` 只读视图 → 返回 `.copy()` 可写数组（调用方原地写不再崩）；LV1 新增 multiprocessing 并发发布测试 + decode 可写断言。
