# 014 · C5 验证契约（verify levels v2）

日期：2026-10-04｜线：root｜Topic：`doc/topics/c5_verify_contract.md`｜产物：`doc/contracts/verify_levels.md` v2

## 决策

1. **立 C5**：验证是五线都要执行的动作，"VERIFY 通过"必须有统一判据。两级：**LV1** 容器内挂载跑 pytest（秒级，每次改动）、**LV2** minikube Job 断言（分钟级，交付形态），禁止跳级。
2. **原则纠偏（用户裁决④，v1 被删的根因）**：v1 以"宿主零依赖"为纲——错了。宿主环境是宿主的自由，验证流程不关心宿主装了什么；真正约束的是 GB 级 artifact：**cuda / torch / flash-attn / dataset 全栈一份拷贝，机制共享，禁止复制**。判据换为**命令形态**：VERIFY 命令必须以 `docker run` / `minikube` 开头（grep 可查）。v1 由此在 review 中被删，v2 重写。
3. **量化依据（为什么"共享"是真问题，不是洁癖）**：
   - 反例教材 `nano-stack/verify:gpu` 6.92 GB 自带 torch cu126——没走 base 的复制事故（已裁决重建）；
   - 若五线各装 torch ≈ 5 × 6 GB；走 base 分层 = 5.87 GB × 1，L2 层 KB–MB 级；
   - 本机 docker 现状：images 54.6 GB（31.2 GB reclaimable，57%）+ volumes 84.5 GB——重复拷贝是真实磁盘成本；
   - 宿主 HF 缓存仅 4.9 MB → "直接挂宿主缓存"无收益，stack 根 `.cache/` 是 dataset 单例的正确存放点。
4. **pytest 进 base（用户裁决③）**：高频依赖装一次全栈 L2 继承，挂载即测；放 L2 = 五处重复配置（层序错误时还会随代码重装——层序正确时 layer cache 能兜住，但消除五处配置仍是净收益）。已重套进 Dockerfile.base 末层并重建。
5. **`.cache/` 运行期缓存（用户裁决①）**：stack 根 `.cache/`（gitignore）+ 挂载（`-v "$PWD/.cache":/opt/cache -e HF_HOME=/opt/cache/hf`）+ `--network none` 保留；预取也在容器内做（R1 不破），HF 资源必须带 `revision` pin 保确定性。

## 意外与坑

1. **wheels 下载与 base 首建**：612 MB torch 轮子多次断流后续传完成。后台 curl 被终端复用杀过两次（假象是"网络断了"）；查进程时 `pgrep -af "curl.*sjtu"` 自匹配打出整坨环境变量——pattern 要够specific 且排除自身 shell。base 首建 5.87 GB，torch 2.9.1+cu130 自检通过。`fetch-wheels.sh` 在 review 中被删，**不再需要**：续传命令本就文档化于 Dockerfile.base 头注。
2. **apt 层慢的根因不是 apt**：是 archive.ubuntu.com。换 TUNA 后同容器实测 **19.5 s**（此前卡死十几分钟）。注意 ubuntu24.04 用 deb822 格式，源文件在 `/etc/apt/sources.list.d/ubuntu.sources`（不是 `/etc/apt/sources.list`）。
3. **review 回退面比预期大**：verify_levels.md、fetch-wheels.sh 删除，SKILL.md / PLAN.md / Dockerfile.base / C4 的 C5 编辑一并回退——全部按裁决重套，以本记录为准。
4. **V2 判据写歪过一次**：`os.path.isdir('/opt/cache/hf')` 查的是不存在的子目录（HF 首次用时自建），应查挂载点本身 `os.path.ismount('/opt/cache')`。

## 验证（V1–V5，判据见 topic §4）

| # | 判据 | 结果 |
|---|---|---|
| V1 | VERIFY 命令形态（`docker run`/`minikube` 开头） | ✅ SKILL.md/PLAN.md 无裸 `uv run` 工作流（grep 0 hit；残留 2 处为"作废声明"引文） |
| V2 | `.cache/` 挂载 | ✅ `ismount(/opt/cache)=True, writable=True, HF_HOME=/opt/cache/hf` |
| V3 | LV1 实跑 pytest | ⚠️ 机制通（base 含 `pytest 9.1.1`）；实体判据待 `nano-model/tests/` 存在（T1 线补） |
| V4 | SKILL.md 无 `uv run` VERIFY、"五契约" | ✅ |
| V5 | C4 §3 与 Dockerfile.base 包清单一致 | ✅ pytest 双侧都在 |

## 变更清单

- 新增：`doc/contracts/verify_levels.md`（v2）、`doc/topics/c5_verify_contract.md`（裁决 ①–⑤ 记录）、`.cache/`
- 修改：`docker/Dockerfile.base`（TUNA 换源 + pytest 末层）、`doc/contracts/image_stack.md`（v1.1）、`.gitignore`（`docker/wheels/` + `/.cache/`）
- PLAN.md：状态行 + 甘特 c5 条目（`:done`）+ 设计原则 2/9 修订 + 新增原则 11（大依赖单例共享）+ T2 工作流与流程纪律摘要同步
- harness 侧：`.pi/skills/project-loop/SKILL.md`（五契约、LV1/LV2、验证纪律）——按 building-loop 规则 7 不另立 harness 记录，commit 引用本记录

## 开放点（移交）

- **LV2 dataset 进集群**：pod 不能直接挂宿主目录（节点 FS ≠ 宿主 FS）——`minikube mount`（9p，慢）/ hostPath PV（先 `docker cp` 进节点）/ PVC 三选一，**T2 交付形态前收口**（C5 §5）。

本 Topic 完成。甘特 c5 条目已由本线同步回写（`:done, c5, after c4, 1d`）。
