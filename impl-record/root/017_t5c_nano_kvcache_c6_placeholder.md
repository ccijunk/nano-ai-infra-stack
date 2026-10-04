# 017 · T5c nano-kvcache 立项 + C6 契约占位（PLAN 修订）

日期：2026-10-04｜线：root（用户授权集成方写 PLAN）｜触发：platform 线 T5 分期 1 交付后的设计咨询对话

## 背景

T5 分期 1（platform/001）交付后，用户连续追问 KV cache / LMCache / PD manager 的栈内定位。对话收敛出组件切分，用户最终裁决落 PLAN。

## 决策

1. **KV cache 组件 = T5c（platform 线，nano-kvcache）**，非 T6。否决理由：T6 = 端到端集成 demo（消费方、不产出功能），cache 服务有接口/实现/验证标准，是正经 Topic 形态。
2. **引擎侧/平台侧分离（用户裁决）**：
   - 引擎侧 offload 实现 = **T3 stretch**（对标 vllm `v1/kv_offload/`，T3b 只定接口不实现——t3 v1.1 §6.9 既有裁决，本次重申边界）
   - 平台侧共享存储 = **T5c**（对标 aibrix_kvcache：L1 内存 + L2 外置介质 + connector 集成层分层）
3. **T7 提案否决**（用户先提 T7 后改 T5c）：跨线消费由 C6 契约治理即可，顶级编号会稀释「一组件一 Topic 一线」的同构性。
4. **C6 契约收窄 = KV 共享存储格式契约**（block hash → 文件命名 + tensor layout + PD 标记传递），**不是 HTTP API**。证据：aibrix PD 实测形态 = aibrix_kvcache 以库形态长在引擎进程内（factory.py「Co-locate with worker process」+ connector L1016 进程内构造 BaseKVCacheManager），跨 pod 的只有 L2 共享存储；P/D 之间无直连（connector 注释「No side channel is needed」，remote_host 留空）。部署形态对齐 C5 PVC 模式。
5. **T5b PD 路由以 T5c 为传输介质**：gateway 选 (P, D) 配对 + 打标记 + 前缀影子索引（prefix hash → pod，gateway 自 tokenize，引擎本地缓存为权威真相，影子过期 = 优雅降级重算）；gateway 永不碰 KV 字节（穿边界的只有 hash/标记/metrics）。
6. **平台线顺序**：T5 分期 2/3（gateway 真身）→ T5c → T5b（线内一次一个 Topic）。

## T5c 范围（立项定义）

- folder `nano-kvcache/` + 包名 `nano_kvcache`（src layout）+ Dockerfile（镜像交付）
- 实现 T3b `KVOffloadTier` Protocol（`put/get/capacity_bytes`）——结构化子类型，不 import nano-vllm
- L1：进程内 dict + 驱逐（lru 必做；s3fifo 选做，对标 aibrix l1/ 与 vllm cpu/policies）
- L2：PVC 文件布局（文件名 = block hash），C6 冻结布局细节，落 `doc/contracts/kv_share_format.md`（T5c DESIGN 时定稿）
- 有意不做：redis/infinistore 等远程介质、独立 cache 服务进程、scheduler/worker 双侧状态机、chunk padding、TP 组同步（aibrix 完整插头这些都砍）
- 对标锚点：aibrix_kvcache（主）、vllm `v1/kv_offload/`（最小公分母）、LMCache（概念参照，不做源码映射）
- nano 尺度可行性：KV ~1KB/token（bf16），10 万 token ≈ 100MB 级，CPU RAM/PVC 可承载

## PLAN 改动清单

- 状态行：追加 T5c 立项 + C6 占位
- 甘特图平台线：插入 T5c 行（after t5），T6 改为 after t5c（全部镜像含 T5c）
- 仓库结构：加 `nano-kvcache/` folder 行
- T5 Topic：加 T5c 定义块；T5b stretch 更新（介质 = T5c + 影子索引）
- 关键决策表：组件形态 folder 清单加 T5c；新增「KV cache 形态」行

## 教学沉淀（对话中纠偏两处）

1. 「aibrix_kvcache 是服务」→ 修正为「库 + 外部存储后端」：L1 进程内、L2 字节在进程外（共享 FS/redis 元数据），"service" 一词曾误导。
2. cache 与 route 的两条耦合方向相反：A = 影子索引喂路由（gateway 拿 cache 状态做决策）；B = 路由为共享创造条件（PD 配对 + 标记）。gateway 与 cache 的接口是小元数据，不是数据面。

## 待办

- T5c DESIGN（`doc/topics/t5c_nano_kvcache.md`）待 platform 线排期；LV1 可独立测（put/get/驱逐，无引擎无网关依赖）
- T5 分期 2 仍阻塞于 root 落盘 `base:py312-slim`（C4 §3）
