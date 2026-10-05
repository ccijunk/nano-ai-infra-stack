# root/022 · 平台线转 Go——C7 判据首次落地裁决（C4 v1.3 / C5 v2.2）

- 日期：2026-10-05
- 线：root
- 触发：用户两连问——"can you use go?" / "if you want to downgrade, you should tell the reason you **have to** downgrade"。对象 = t5 设计 v2 mapping 表里 gateway 行的语言格："Python（FastAPI）"未经论证地继承了全栈 Python 惯性，降级声明只论证了砍 Envoy/ext_proc，没论证语言本身。

## 判据核查（C7 §1 诚实应用）

| 判据项 | nano gateway 实况 | 锁语言？ |
|---|---|---|
| 宿主进程 | 自立进程——nano 砍了 Envoy，无 ext_proc 嵌入 | ✗ |
| 嵌入接口 | 对引擎只说 C2 HTTP（语言无关契约），无进程内 ABC | ✗ |
| 生态母语 | K8s-native 平台组件的生态母语 = Go / client-go（aibrix gateway、controllers、production-stack EPP、llm-d 全是） | **→ 指向 Go** |

结论：**没有任何约束强制 Python**；判据本身指向 Go。Python 是未论证的惯性（工具链统一、分期 1 先于 C7 存在、最短路），按用户标准 = 无强制理由的降级 = 不成立。用户裁决：**平台线转 Go**。

## 语言边界（本裁决的一般化，C7 §1 的首个落地）

- **平台侧 daemon（gateway / autoscaler）= Go**：无宿主锁定 → 生态母语裁定；构建形态对齐 aibrix（`CGO_ENABLED=0` 静态 + distroless/static:nonroot，Go pin = aibrix go.mod 锚点 `go 1.22.5`）。
- **引擎进程内代码 = Python**（真锁定）：aibrix_kvcache 形态（C7 §1 已锚 factory.py co-locate + importlib）、T5c nano-kvcache（实现 vllm `KVConnectorBase_V1` Python ABC）。
- **mock engine = Python（声明性理由，非硬锁）**：测试替身无生产语言可镜像；被模拟对象（vllm 进程）是 Python，同语言使行为模拟最直接；LV1 pytest 面零改动。替身是抛弃型组件，语言不是学习对象。
- 该三分与 aibrix 仓库自身形态同构（`cmd/` Go + `python/` 包）——C7 判据可视化了。

## 契约变更

**C4 → v1.3**：
- §2 新增 Go 工具链 pin（go 1.22，锚 aibrix go.mod；`vendor/` 入库供离线；GOPROXY 兜底）
- §3 `gateway:t5` 改静态多阶段（`golang:1.22-bookworm` → `gcr.io/distroless/static:nonroot`）；新增 `autoscaler:t5`（同 module `cmd/autoscaler`）、`mock-engine:t5`（py312-slim）
- **废止既批例外**：mock engine 原复用 `gateway:t5` 换 command——gateway 转 Go 后载体消失；C7 §5 例外清单收敛为空
- §6 Go 镜像自检行（`--version` flag）

**C5 → v2.2**：
- §2/§3 Go 组件 LV1-a 形态：`golang:1.22-bookworm` + `go test ./... -mod=vendor`（vendor 入库 → `--network none` 可跑；退出码 + `ok/FAIL` 行满足 R4）
- §6 nano-aibrix 行拆分：Go 代码（golang 容器）/ mock-engine（py312-slim pytest）双载体；LV2 = gateway Deployment（Go 静态）+ mock-engine Deployment

## 决策

| # | 决策 | 依据 |
|---|---|---|
| ① | 平台 daemon 转 Go，分期 3 Topic 内重写已交付的 Python gateway | 用户裁决；判据指向 Go；已交付代码由 git 历史保留（语言决策演化 = 作品集证据） |
| ② | 分期 3 未决项①（K8s 客户端形态）就此收敛：**client-go informer**——"python client vs 裸 watch"是错 dichotomy，生产同款库才是忠实答案 | 转 Go 的直接推论；PLAN L162 学习目标（kube controller list-watch 模式）在 Go 里原味落地 |
| ③ | mock engine 留 Python + 声明性理由（见上三分），不硬凑"宿主锁定" | 用户标准：降级理由必须写真实理由，能声明就不伪装成 have-to |
| ④ | Go 依赖 vendor/ 入库——离线 LV1 的前提，Go 社区常规实践 | C5 R1/R3 的 `--network none` 判据 |
| ⑤ | fnv1a 等纯函数在 Go 里获得**原生 uint64 溢出语义**，不再需要 Python 掩码——实现细节红利，记录备查 | 对齐 aibrix simple_session_affinity.go 语义 |

## 关联

- root/019（C7 立项——本裁决是其判据首次改变实际语言选择）、root/021（勘误——三态纪律）
- platform/005（t5 设计 v3：mapping 语言格、Go 签名、未决项①收敛、V 表更新）
- 下一 Topic：T5 分期 3 = Go 重写 gateway + autoscaler daemon（client-go）+ mock-engine 独立镜像 + LV2
