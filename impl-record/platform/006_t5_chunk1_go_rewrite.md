# platform/006 · T5 分期 3 chunk 1——Go 重写交付（gateway + 决策核 + V1–V9 + LV1）

- 日期：2026-10-05
- 线：platform（nano-aibrix）
- 触发：t5 设计 v3（platform/005）分期 3 chunk 1 用户放行（"ok, implement it"）。
- 前置：root/022（平台线转 Go）、root/023（vendor 勘误）、root/024（构建层序）、root/025（版本现代化，C4 v1.6/C5 v2.4）。

## 交付物

| 交付 | 内容 | 验证 |
|---|---|---|
| Go module（`nano-aibrix/go.mod`，go 1.25.0） | `internal/{strategy,metrics,pool,autoscaler,gateway}` + `cmd/gateway` | 见下 |
| 决策核测试 V1–V4/V6 | registry 纪律、round_robin/least_queue/session_affinity（fnv1a HRW + two-stage mixing）、HPA 公式、Prometheus text 解析器 | host + 容器 go test 全绿 |
| 网关 e2e V7–V9（httptest） | B1 透传+spread、B2 failover/全 503 透传/502/400、B3 指标回读、B4/B5 策略 e2e、health/models | 同上 |
| `Dockerfile`（gateway） | 多阶段：golang:1.27-bookworm → distroless/static:nonroot，层序 = root/024（aibrix Dockerfile L7-12 原注释逐条镜像，含 TARGETOS/TARGETARCH 与 USER 65532） | 构建 ✓ + R6 `--version` ✓ |
| `Dockerfile.mock-engine` | `nano-stack/base:py312-slim` + hatchling/pytest + `--no-deps --no-build-isolation` 装 wheel；CMD `python3 -m nano_aibrix.mock_engine` | 构建 ✓ + R6 import ✓ + LV1-b V5 = 9 passed（离线） |
| LV1-a（C5 v2.4 命令） | golang:1.27-bookworm 预取 `.cache/go-mod` → `--network none go test ./...` | 全绿（模块缓存单例，零下载） |
| Python 超集删除 | `gateway/router/metrics/autoscaler.py` + 4 个对应 test 删除；`__init__.py`/`pyproject.toml` 收缩到 mock_engine（deps = []）；mock_engine.py 与 test_mock_engine.py 原样保留（V5 载体） | 收缩后 V5 全绿 |

## 语义镜像（Python → Go，逐条对齐承诺）

- router.py → internal/strategy（三策略 + registry 重名 error）；metrics.py → internal/metrics；autoscaler.py → internal/autoscaler（HPA 公式 `ceil(max(current,1)*metric/target)` + clamp）；gateway.py → internal/gateway（failover 逐 pod 至多一次、全 503 透传最后引擎错误、C2 错误信封、model None→"" parity）。

## 设计偏差（4 条，均有理由，declared 非 have-to）

1. **解析器直接移植，不用设计 §2.4 预告的 expfmt**：Python 契约语义 = 跳过 malformed 行不 crash + 扁平 name→samples 视图；expfmt 是 typed families 且报错——保持语义逐条对齐优先于换库。
2. **raw body 逐字节转发**（Python 侧为重序列化）：Go 侧更透传，C2 H2 满足度只升不降。
3. **ErrNoReadyPod → 502**（Python 为 500）：Python 是 fastapi 内部异常的副产品，502 才是"上游全不可达"的正确语义。
4. **counter `_total` 显式写进 CounterOpts**：client_golang v1.24 exposition 是 WYSIWYG（不自动补 `_total`，V7 首跑实证）；为保 C2/B3 契约名与 Python client 行为一致，后缀显式化。测试侧同步修正两处假设：CounterVec 序列首次 `.Inc()` 才物化（零计数不出现在 exposition，Python client 同款）。
5. （布局）新增 `internal/gateway`——设计 §2 布局图未画该目录，属实现期自然生长。

## 变更外记录

- mock-engine:t5 镜像含 hatchling+pytest（L2 加层，C4 §7 允许；pytest 进镜像 = C5 裁决③精神——slim base 无 pytest，LV1-b 要在 L2 内离线跑）。
- Dockerfile 首构建踩坑（不入契约，入笔记）：经典构建器下 COPY 目标路径相对 WORKDIR——aibrix 原文 `COPY go.mod go.mod` 的 dest 是裸文件名；为 stack 根上下文加 src 前缀时 dest 不能跟着加前缀（首版两处都加 → `/workspace/nano-aibrix/go.mod` → "no modules specified"）。

## Chunk 2 待办（未做）

`cmd/autoscaler` daemon（client-go informer + Prometheus 查询 + Scale 写回）、未决项② scale-from-zero 触发源、Dockerfile.autoscaler、minikube LV2（V10–V13）。
