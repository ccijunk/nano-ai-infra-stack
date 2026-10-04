# 001 · T5 分期 1：决策核 + mock engine（mock engine 起步）

日期：2026-10-04 ｜ 线：platform ｜ Topic：T5（分期 1/3）｜ 设计：`doc/topics/t5_nano_aibrix.md`

## 交付内容

- `nano-aibrix/src/nano_aibrix/router.py`：`Router` 接口 + registry（C2 H1 钩子的兑现）+ 三策略 `round_robin` / `least_queue` / `session_affinity`（rendezvous 双机制）
- `nano-aibrix/src/nano_aibrix/autoscaler.py`：HPA 式反应式公式（`ceil(current×metric/target)`，current=0→1 防死锁）+ 双信号取 max + clamp
- `nano-aibrix/src/nano_aibrix/metrics.py`：Prometheus text 0.0.4 解析（C2 §metrics 的读侧）
- `nano-aibrix/src/nano_aibrix/mock_engine.py`：C2 v1.2 全兼容 stub（校验/默认值/错误表/7 项 nano_* 指标），纯 stdlib
- `nano-aibrix/Dockerfile`：L2 `gateway:t5`（**未构建**，阻塞见下）
- `nano-aibrix/tests/`：V1–V6，**28 passed**

## 验证结论（C5 LV1-a，机器可读）

```
docker run --rm --network none -v "$PWD":/w -w /w -e PYTHONPATH=/w/nano-aibrix/src \
  nano-stack/base:torch-cu13-py312 python3 -m pytest nano-aibrix/tests -q
→ 28 passed in 0.55s
```

## 决策

1. **T5 拆三分期**（设计文档 §0）：分期 1 = 纯 stdlib 决策核 + mock engine（LV1-a）；分期 2 = FastAPI HTTP 编排层 + L2 镜像（LV1-b）；分期 3 = minikube 部署 + 真 K8s 扩缩容（LV2）。依据：C5 LV 分级 + 决策逻辑零依赖才有 LV1-a 资格（同时镜像 aibrix 自身 algorithms/*.go 纯函数分层）。
2. **LV1-b/LV2 阻塞依赖**：`nano-stack/base:py312-slim`（C4 §3「T5 前落盘」）尚未由 root 线交付，`docker/` 是 root 写域，platform 线不代写。Dockerfile 已落盘待构建。
3. **session_affinity 的 nano 偏离**：aibrix 无头 fallback 是随机选 pod（simple_session_affinity.go:155-174）；nano 改为对 `request_id` 做 rendezvous——每条路由决策可机器验证（C5 R4），偏离已在 router.py docstring 声明。fnv1a 双段混淆（key 段 → mix → addr 段）逐行对齐 aibrix L124-136，含 tie-break by addr。
4. **mock engine 用 stdlib `http.server` 而非 fastapi**：它是 T5 全程测试替身，零依赖才能进 LV1-a；LV2 复用 `gateway:t5` 镜像换 command 跑（`python3 -m nano_aibrix.mock_engine`），C4 镜像清单不增行。overload 开关驱动 503 `engine_overloaded`，供网关 failover 测试（分期 2 消费）。

## 意外与教训

1. **错误请求未计数**：首版 `nano_request_total{status="error"}` 永远是 0——校验失败路径在计数前就 return。V5 的 `'status="error"} 1'` 断言抓住。修复 = `_bump()` helper 覆盖 503/400/404/422 全部错误路径。教训：计数器类指标的正确性断言要写具体数值，不能只断言"family 存在"。
2. **registry 重复注册测试写法**：`@register_strategy` 在类定义时抛 ValueError，测试必须 `pytest.raises` 包住装饰表达式，不能让异常外溢。
3. mock engine 的 histogram 桶累计依赖"确定性 mock 观测值恒等"这一前提（bucket = 0 或 count），真引擎接入后不可复用该简化。

## 本 Topic 状态

T5 分期 1（mock engine 起步）完成；分期 2/3 未开始（阻塞/后续见决策 2）。**T5 未整体完成，不回写甘特图**；下步 = 催 root 落盘 slim base → 分期 2（gateway.py + L2 构建 + LV1-b 端到端）。
