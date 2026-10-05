# root/024 · Go 构建降噪——层序规则入 C4（v1.5）

- 日期：2026-10-05
- 线：root
- 触发：用户问 "then how can you reduce the download of go package"（vendor 撤销后，Go 下载降噪还剩什么手段）。

## 下载点矩阵

| 下载点 | 频率 | 降噪手段 | 锚点 |
|---|---|---|---|
| LV1-a 测试运行 | go.sum 变更 | `.cache/go-mod` 宿主单例挂载（预取一次后离线） | root/023 / C5 v2.3 |
| 镜像构建 stage（最大热点） | 每次构建 | **层序**：`COPY go.mod go.sum` → `go mod download` 单独成层 → 源码后拷；层缓存兜住源码改动，仅 manifests 变更重下 | **aibrix `Dockerfile` L7-12**（原注释："cache deps before building and copying source so that we don't need to re-download as much / and so that source changes don't invalidate our downloaded layer"） |
| go.sum 变更后的构建 | 偶发 | BuildKit cache mount `--mount=type=cache,target=/go/pkg/mod`——可选，aibrix 未用 | 声明性扩展，不伪装生产必选 |
| 速度/可靠性 | 全部 | `GOPROXY=https://goproxy.cn,direct`（CN CDN） | C4 §2（root/022 起） |
| 多镜像重复下载 | 2× 构建 | 同 builder 共享 cache mount，或接受（nano 依赖树小） | — |
| 依赖树本身 | — | go.mod 保持精简：client-go 不可免（informer），其余依赖进逐个给理由 | 设计纪律 |

## 变更

C4 → v1.5：§2 Go 行追加「构建降噪」规则（层序 = 强制；cache mount = 可选并标注 aibrix 未用）。层序规则与 R1「按变更频率分层」同构——manifests 层对应 L1 的 pin 变更边界。

## 关联

- root/022/023（Go 化与 vendor 勘误）、C4 §1 R1（同构逻辑）
- t5 设计文档同步（platform commit 引本记录）；分期 3 IMPLEMENT 写 Dockerfile 时按此层序执行
