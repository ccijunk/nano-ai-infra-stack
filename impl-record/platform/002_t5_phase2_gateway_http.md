# 002 · T5 分期 2：gateway HTTP 编排层 + `gateway:t5` 镜像（LV1-b）

日期：2026-10-04｜线：platform｜前置：root/018 落盘 `base:py312-slim`（用户「go ahead T5」授权 root 动作，同日解阻塞）

## 交付

- `src/nano_aibrix/gateway.py`：FastAPI 薄编排层——`EnginePool`（静态 addr 表 + 每 pod `/metrics` 按需快照 → `PodView`，不可达 pod 保留空 metrics 优雅降级）+ `create_app()`（POST /v1/completions 转发 / GET /v1/models 透传 / /health / /metrics 自导）
- `tests/test_gateway.py`：B1–B5 六用例（真 socket mock engine + canned-metrics stub）
- `Dockerfile` 解阻塞重写；镜像 `nano-stack/gateway:t5` 构建成功（f02147071042），自检 `nano-aibrix gateway image ok`
- **VERIFY LV1-b**：`docker run --rm --network none -v "$PWD":/w -w /w -e PYTHONPATH=/w/nano-aibrix/src nano-stack/gateway:t5 python3 -u -m pytest nano-aibrix/tests -q` → **34 passed**（分期 1 的 28 + 分期 2 的 6）

## 决策

1. **C2 全透传**：网关不校验、不改写请求/错误体（H2 开放命名空间 / H4 请求作用域的兑现）；仅对「非法 JSON / 非对象体」产 400（防崩溃边界，不属于 C2 校验）。
2. **failover 语义比设计正文略宽**：设计 §1.5 写「连接失败换下一 pod」，LV1-b 判据行写「503 触发 failover」——实现取并集：连接错误与 `503 engine_overloaded` 都触发，逐 pod 尝试、每 pod 至多一次、策略首选排头；全 503 → 透传最后一个引擎错误；全不可达 → 502 `gateway_unreachable`。
3. **`routed_total` = 转发尝试计数**（非成功计数）：b1 用例曾因按成功数断言挂掉（3 请求得 [2,1] 而非 [1,1]）；failover 单独走 `failover_total`。Counter 注册名不带 `_total`（prometheus_client 自动补），导出族名 `nano_gateway_routed_total` 对齐设计 §1.5。
4. **每 app 独立 `CollectorRegistry`**：测试创建多 app 实例，共享默认 registry 会重名注册崩溃。
5. **同步 httpx 阻塞事件循环**是文档化取舍（mock 尺度零延迟）；分期 3 换 K8s informer 时 `EnginePool.snapshot() → list[PodView]` 形状不变，策略层零改动。
6. **镜像层**：pytest 进 L2（LV1-b 容器内跑测的必要项，C5 R3 形态）；hatchling 由 L2 自装 + `--no-build-isolation`（slim base 附加内容 = 无，C4 既有裁决）；pip 源 TUNA（C4 §2.1 容器内实测）。

## 教训

1. **过载前置检查掩盖校验差异**：首轮 3 failed 全因测试请求体漏 C2 必填 `model`，而 `all_overloaded` 用例却通过——503 检查在 `_validate` 之前（mock_engine L88），「为什么这个用例过了」反推才定位根因。
2. **计数器断言先算总账**：routed_total 含全部尝试（含首个 200 断言请求），期望值要数全请求而非只数 spread 段。
3. `cmd | tail` 后 `EXIT=$?` 仍是 tail 的退出码（pipefail 教训复现）；本轮以 `34 passed` 文本判定，后续 VERIFY 命令统一加 `set -o pipefail`。

## 遗留

- 分期 3（minikube + autoscaler 接 K8s API + scale-to-zero）：待 deploy/cluster 结构与真引擎话题协同
- T5b / T5c 已立项（root/017），排在分期 3 之后
