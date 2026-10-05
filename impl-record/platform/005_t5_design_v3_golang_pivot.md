# platform/005 · T5 设计 v3——平台线转 Go（root/022 落地）

- 日期：2026-10-05
- 线：platform（T5）
- 触发：用户质询 "can you use go? / if you want to downgrade, you should tell the reason you **have to** downgrade"——v2 mapping 表 gateway 行的语言格（Python）未经论证。C7 §1 判据诚实应用（宿主✗ / 嵌入接口✗ / 生态母语→Go）后无任何约束强制 Python → 用户裁决**平台线转 Go**，root/022 落契约（C4 v1.3 / C5 v2.2）。

## 变更

`doc/topics/t5_nano_aibrix.md` 重写为 DESIGN v3，无代码变更（Go 重写归分期 3 IMPLEMENT）：

1. **§1 mapping 语言格全部重新论证**：gateway/策略/pool/autoscaler/metrics → **Go**（零降级或判据指向）；mock engine → **Python（declared，非 have-to）**——替身无生产语言可镜像，被模拟对象是 Python 进程，同语言行为模拟最直接。降级声明从此区分 have-to（宿主锁定）与 declared（声明性取舍）。
2. **§2 组件签名换 Go**：`Strategy`/`Provider`/`ScalingPolicy` 接口；module 布局对齐 aibrix `cmd/` 形态（`cmd/gateway` + `cmd/autoscaler` + `internal/{strategy,pool,metrics,autoscaler}`）；fnv1a 原生 uint64 溢出（v1 Python 掩码 = 语言税，消失）。
3. **未决项①收敛**：K8s 客户端 = **client-go informer**（生产同款库）——"python client vs 裸 watch" 是错 dichotomy；未决项②（scale-from-zero 触发源）保留，分期 3 DESIGN 裁决。
4. **mock-engine 独立镜像**：原「复用 gateway:t5 换 command」例外随 gateway 转 Go 废止（C4 v1.3）；LV2 拓扑变三镜像三进程。
5. **V 表更新**：V1–V6/V7–V9 断言语义不变、载体换 Go（golang 容器 + vendor / httptest），platform/002 的 34 passed 作为 Python 对照基线；V10 改三镜像拓扑、V11 加「扩容新 pod 对网关可见」断言（static provider 不可通过）。
6. **§0 分期表恢复**（v2 缺失，回归）：分期 1/2 = Python 已交付（被分期 3 Go 重写替代，git 历史保留 = 语言决策演化证据）。

## 决策

| # | 决策 | 依据 |
|---|---|---|
| ① | Go 重写放分期 3 Topic，不单独开重写 Topic——重写本身是分期 3「minikube 部署」的组成（新镜像/新拓扑本就要交付） | 线内一次一个 Topic；避免碎片 Topic |
| ② | Python V1–V9 测试不复用进 Go，Go 复验以 platform/001/002 断言语义为对照逐条重写 | 断言同源 ≠ 代码同源；跨语言移植测试照抄会隐藏语义漂移 |
| ③ | mock engine 的语言格标注 declared 而非 have-to——不把取舍伪装成硬锁 | 用户标准（root/022 裁决③） |
| ④ | T5b 的 daemon 语言随本裁决 = Go（影子索引/事件订阅是 gateway 侧延伸） | C7 §1 判据一致性 |
| ⑤ | vendor/ 入库 + GOPROXY 兜底写入设计（契约侧已入 C4 §2/C5 v2.2） | LV1 `--network none` 离线前提 |

## 验证

纯设计文档变更，无代码/镜像影响。分期 1/2 的既有判绿结论（platform/001、002）对 Python 交付物继续有效；Go 交付物以 V1–V9 Go 复验 + V10–V13 LV2 为验收。

## 关联

- root/022（语言裁决 + C4 v1.3/C5 v2.2）、root/019（C7）、root/021（三态纪律勘误）
- platform/001/002（Python 交付基线——Go 重写的验收对照）
- 下一 Topic：T5 分期 3 IMPLEMENT——Go 重写 → vendor → 三镜像构建 → LV2 minikube（V10–V13）
- 本 Topic 完成后待回写甘特图
