# 016 · T5c 验收补遗——issue #11 三场景集群级落地

日期：2026-10-11（2026-10-24 rebase 落 main 编号）｜ 线：platform ｜ 前序：012（T6 VERIFY）

## 前置：记录编号修正

platform/ 出现两个 011（011_kpa 2026-10-07 先提交；011_t5c 后一会话未查目录，违反「编号 = 最大编号 + 1」）。
按 main 当前编号 renumber：t5c 011→**015**；t6 保持 **012**（012 唯一，无需动）；013/014 已由 issue #1/#2 记录占用。
交叉引用修正：t6 设计文档 / 需求分析 / 012 记录前序；PLAN.md 内旧号属 root 写域，留待集成回写（declared）。

## 背景

issue #11 第三梯队 T5c 部分：「代码已有，缺集群级/负向验收」三场景；其中损坏块场景同时是 issue #4（L2 tmp 文件名确定性碰撞）的负向测试载体。DESIGN：t5c topic doc §6。

**issue #4 修复（`l2_fs.put()` mkstemp 唯一 tmp + `format.decode()` 可写 `.copy()`）及对应 LV1 测试已由 PR #13 合入 main**；本记录只负责三场景验收载体，不再重复该修复的产出与验证。

## 产出

- **场景 A**（issue #11 #1）：`lv2_pvc_share.yml` v2——writer L1 缩至 256B，第 3 块触发 LRU 驱逐（集群内断言 `evictions==1`），roundtrip 数值一致升级为「驱逐路径可见」
- **场景 B**（#2）：新 `lv2_neg_corrupt.yml`——破坏**已发布**文件（garbage 覆写 + 截断坏 magic）→ 坏块 get None（绝不错数据）、好块无损、unknown miss、cache 不受污染
- **场景 C**（#3）：新 `lv2_concurrent.yml`——双写者 30 轮 × 20 hash 交错 put + 每轮 get 断言「值 ∈ {vA, vB}」（原子发布判据）；judge 容器 sentinel 收尾（全 hash 可解码 + 无 `*.tmp` 残留）
- `manifests/verify_lv2.sh`：三 Job 一键套件，`VERIFY_JSON={"S1_offload_roundtrip":"pass","S2_corrupt_miss":"pass","S3_concurrent_atomic":"pass"}` + exit 0

## 验证

- **LV1-a**（nano-stack/kvcache:t5c，rebase 后重跑）：工作树模式 `PYTHONPATH=/app/src` + 挂载 `nano-kvcache/` → 18 passed + 1 skipped（与 PR #13 合入态一致；本 PR 无源码改动）
- **LV1-b**（engine:vllm 真 bf16）：20 passed（PR #13 验证，源码未变）
- **LV2**（minikube，节点镜像 rmi→load→核对 ID a1d8cbbe152a 后跑）：三 Job 全绿；writer 证据 `{'puts': 3, 'evictions': 1}`、reader `corrupt=miss not wrong-answer OK`、judge `20/20 valid published blocks, no tmp residue`。rebase 后 `git diff 91d3d16 -- nano-kvcache/manifests doc/topics/t5c_nano_kvcache.md` 为空——验收载体与已验证版本逐字节相同，证据直接继承，未重跑集群。

## 决策与意外

1. **设计文档算术错误被集群级验证抓住（本记录最正面案例）**：§6 初稿断言 `evictions==2`——块实为 128B（非 192B），L1=256B 恰容 2 块，第 3 块才驱逐 → **evictions==1**。LV2 首跑 AssertionError 当场纠正（manifest + doc 同步改）。验收断言的算术必须可执行，不可拍脑袋。
2. **批 apply 部分失败 + wait 只看 condition = 假绿**：旧 `nano-kvcache-lv2` Job（建标前创建，无 suite 标签）躲过标签删除 → v2 spec apply 报 immutable 错误，但 kubectl apply 多文件继续处理其余文件、脚本未中止，**旧 pod（1MB L1，无驱逐路径）满足 wait** ——S1 首跑「全绿」是旧逻辑跑的。硬化：apply 显式 `|| exit 1`；旧 Job 按名补删后重跑真绿。与 platform/011（kpa）A 轮（旧 RS pod 服务期验收）同族：**「验收通过」必须绑定「新版本 pod 在跑」**，Job 形态下是「新建的 pod」。
3. **minikube image load 同 tag 静默跳过**（platform/011（kpa）教训复用）：本次按规程 rmi→load→核对节点镜像 ID（9c01b713 旧 → a1d8cbbe 新），无复发。
4. **mkstemp 副作用 declared**：发布的 .bin 权限 0600（mkstemp）vs 旧 0644（write_bytes）——nano 全镜像同 root 运行无影响；T5b/PD 跨 UID 消费若出现需 chmod 钩子（届时在 T5b DESIGN 声明）。
5. **并发验证的两级分工**：LV1 用 multiprocessing（真 OS 进程，抓同节点交错）；LV2 用 K8s 主容器并发（抓跨容器共享 FS）+ judge sentinel 收尾——init 容器串行、主容器并发的 K8s 语义正好分别服务「先破坏后验证」（场景 B）与「真并发」（场景 C）。
6. **rebase 重排（2026-10-24）**：分支原基于 #13 叠层、落后 main 11 个 commit；#13 已合入，本 PR 只保留「编号修正 + 验收梯队」两 commit。原方案（t6 012→013、新记录 014）在 main 已占用 013/014 后会二次撞号，故改为 t5c→015、t6 不动、本记录→016——**重号修复不能以制造新重号为代价**。
