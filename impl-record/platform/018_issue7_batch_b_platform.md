# platform/018 · issue #7 Batch B：nano-aibrix / mock-engine / nano-kvcache 边界加固（6 + 3 + 3 项 + 测试缺口回填）

日期：2026-10-24｜线：platform｜来源：GitHub issue #7（Minor backlog，Batch B；Batch A = variants/006 nano-model）｜设计：无独立设计文档（逐项修法随 issue review 定稿）

## WHAT

### nano-aibrix（Go）6 项

1. **带时间戳 exposition 行整行被跳**（internal/metrics/metrics.go:21）：sampleRe 要求 value 是最后一个字段，
   `m 1 1234`（expo 0.0.4 合法：value + int64 毫秒时间戳）不匹配被静默丢弃。修：正则加可选第三字段
   `(?:\s+(-?\d+))?`，接受即忽略；用 `(-?\d+)` 而非 `(\S+)`，`m 1 junk` 仍是 malformed 行被跳（strict 面
   fail-loud）。新增 `TestParseTimestampedLines`：带标签/负时间戳/非法尾巴三态。
2. **NaN 分支零覆盖**（internal/autoscaler/prometheus_test.go:73）：stub 返回 `[{},{"value":...,"NaN"}]`，
   首样本 `{}` 让 `vec[0]` 取 0 直接通过，query() 的 `IsNaN || IsInf` gate（prometheus.go:94-97）从未执行。
   修：NaN 样本放 vec[0]；另补 +Inf 样本（同一 gate 的另一半）。
3. **"All 0 engine(s) unreachable" 语义矛盾**（internal/gateway/gateway.go:204-214）：无 ready pod 时
   routeOrder 返回空，落到循环后的兜底 message，报告一次从未发生的尝试。修：空池路径单独
   `writeError(502, "No ready engine available.", api_error, gateway_unreachable)` 并提前 return——状态码与
   error code 不变（autoscaler 需求探针消费 no_upstream 计数器，platform/008 ②；C2 兼容面不动），
   TestNoUpstreamCounter 增加对 message 的精确断言。
4. **informer/autoscaler 测试缺口**（internal/pool/informer_test.go、internal/autoscaler/reconcile_test.go）：
   - 旧 "handler prune" 测试手工 `delete(p.state, name)` 自证。重写为
     `TestInformerDeleteFuncPrunesStateAndFiresHook`：fake clientset 走真实 Delete → DeleteFunc 剪 scrape
     state + issue #2 eviction hook 以 channel 收 `(name, addr)` 精确断言。旧测试是 `podName()` 的唯一
     调用者，函数随之成死代码 → 删除（生产路径 `deletedPod` 含 tombstone 分支由 deleted_pod_test.go 全覆盖）。
   - refreshLoop 首个测试 `TestInformerRefreshLoopScrapesPods`：fake watch cache + httptest 引擎
     （PodIP=127.0.0.1、Port=引擎实际端口，复用 podAddr 全路径），零直接 scrape() 调用下 Pods() 冒出指标。
   - `Reconciler.Run` 首个测试 ×2：ticker 路径（5ms tick，断言**首笔** write=3 + 有日志落 channel）与
     Wake 路径（1h ticker 永不触发，Wake 事件触发 sync）。用 atomic runScaler（CompareAndSwap 记首笔）保证
     观测期多 tick 下断言确定性且 race-free；logf drop-on-full，防 Run 阻塞在满 channel 上无法响应 cancel。
5. **assertRouted 断言强度弱**（internal/gateway/gateway_test.go:171-193）：按排序值比较，分布置换
   （{2,1} ≍ {1,2}）亦通过。修：逐 pod 精确 map 比较（len + 每键相等）。round_robin 首请求落 pods[0]、
   least_queue/session_affinity 期望本就确定性，既有测试数据零改动即通过——收索单独成立。
6. **`go build -a` 无谓全量重编译**（Dockerfile:32 / Dockerfile.autoscaler:34）：依赖层已 `go mod download`，
   `-a` 使每次构建强制重编全部依赖包。两处去掉 `-a`。

### mock-engine 3 项（src/nano_aibrix/mock_engine.py + tests/test_mock_engine.py）

1. **非法 Content-Length 杀 worker**（mock_engine.py:288-294）：`int(header)` 对 "abc" 抛 ValueError 直接
   冲出 handler，连接被杀无响应。修：ValueError → 400 invalid_request_error envelope；负数长度（int 解析
   成功但 read 阻塞/异常）一并 400。测试 `test_v5h_invalid_content_length_400` 用 raw socket 发坏头，
   断言 400 + 同 server 后续合法请求仍 200（worker 存活）。
2. **overload 503 先于 400 校验**（mock_engine.py:93-96）：契约未定 → 注释固化：过载引擎拒之门外、不付
   校验成本，invalid 请求在过载期呈现为 503 而非 400。`:105-106` 丢弃式 `req.get("top_p"/"seed")`（lint
   噪音）删除。
3. **测试缺口回填 4 个**：
   - `test_v5e_concurrent_requests_counter_integrity`：ThreadingHTTPServer 首个并发测试——8 请求
     （base_latency=0.15 保证重叠）+ watcher 线程采样 nano_queue_depth（峰值 ≥2 证明 inflight 真实并发）
     + 计数器精确后条件（ok=8 / prompt_tokens=16 / ttft_count=8 / queue 归零），竞争下无丢失更新。
   - `test_v5f_metrics_format_level_contract`：/metrics 首个格式级断言——Content-Type 精确匹配
     `text/plain; version=0.0.4; charset=utf-8` + 严格 exposition 语法 walk（样本行/名字/注释行语法）+
     histogram 不变量（le="+Inf" == _count、桶累计单调、_sum/_count 存在）。
   - `test_v5f_json_nan_temperature_regression`：json.loads 放行裸 `NaN` 字面量、恰好被 temperature range
     检查拦下——HTTP 原始体固化该行为为回归（400, param=temperature）。
   - `test_v5g_unknown_paths_404`：GET/POST 未知路径 404 + C2 error envelope。

### nano-kvcache 3 项（src/nano_kvcache/{cache,l1}.py + tests）

1. **单线程假设未声明**（l1.py、cache.py 模块 docstring）：不加锁（教学同构体零开销），声明契约——实例
   归引擎事件循环单线程所有，计数器与 L1 OrderedDict 不抗并发变更，共享须外部同步。
2. **put 记账失真**（cache.py:67-78）：`_l1.put` 返回值被忽略——超大块被 L1 拒收仍计 puts。修：拒收块不
   计 puts/bytes（L2 写透保留，块仍可从 L2 取回——只修记账不砍数据行为）；`bytes_stored` 命名误导 →
   `bytes_written`（累计 L1 写体积：同 key 重 put 重复计属语义正确，存活足迹看 `l1.bytes_used()`），
   stats() 键同步。新增两测：拒收块不计账但 L2 可取回；重 put 累计写体积而足迹不变。
3. **同 key 换尺寸重 put 零测试**（l1.py:33-34 路径）：`test_same_key_reput_with_new_size_resizes_accounting`
   ——原地长大（24→64B，不驱逐）与缩小（64→8B，释放额度）两段，bytes_used 精确、evictions=0。

## 决策

- metrics 时间戳字段校验为整数而非任意 token：解析器对非法行保持 fail-loud（skip 语义只属于「解析不动」
  的行，不属于「可以宽容放行」的行）。
- gateway 空池路径保留 502 + gateway_unreachable：该组合是 C2/autoscaler 的消费面（no_upstream 计数器 +
  demand probe），issue 只指出 message 与 no_upstream 语义矛盾——最小修只动 message。
- Run 测试断言 first write 而非最终 replicas：ticker 在观测窗口内继续 tick（5ms），只有首笔决策确定；
  停表（写后立刻 cancel）会引入与实现无关的时序脆弱性。
- 删除 `podName()` 而非留活：唯一调用者是被重写的自证测试；保留一个仅为测试而生的生产文件函数正是
  issue 指出的「自证式」温床。
- mock-engine 的 "prometheus_client 可解析性" 用 stdlib 严格 walk 等价替代：base 镜像无 prometheus_client
  （docker/Dockerfile.base 仅 torch/safetensors/numpy/hatchling/pytest），nano-aibrix Python 侧契约是
  stdlib-only（pyproject deps=[]，C5 LV1-a），--network none 下无法补装；walk 覆盖同一失败面
  （行语法/名字/数值可 float），另加 histogram 不变量。与 issue 措辞的偏差在此声明。
- kvcache 超大块保留 L2 写透：L2 无容量门、原本可从 L2 取回，砍掉属行为变更超出记账修复范围；
  bytes_written 只统计 L1 接受的写入（注释内声明）。

## VERIFY（C5，三条全绿）

1. **Go**（golang:1.27-bookworm，--network none，.cache/go-mod + .cache/go-build 挂载，形态同 006/014）：
   `docker run --rm --network none -v "$PWD":/w -w /w/nano-aibrix -v "$PWD/.cache/go-mod":/go/pkg/mod -e GOMODCACHE=/go/pkg/mod -v "$PWD/.cache/go-build":/root/.cache/go-build golang:1.27-bookworm bash -c "go vet ./... && go test ./..."`
   → `go vet` 0 错；7 包 ok（cmd/{gateway,autoscaler} + internal/{autoscaler,gateway,metrics,pool,strategy}），
   新增 6 个测试函数全过（含 refreshLoop/Run 首覆盖与 DeleteFunc 真路径）。
2. **nano-aibrix pytest**（base 镜像，--network none，形态同 001）：
   `docker run --rm --network none -v "$PWD":/w -w /w -e PYTHONPATH=/w/nano-aibrix/src nano-stack/base:torch-cu13-py312 python3 -m pytest nano-aibrix/tests -q`
   → **14 passed in 3.23s**（9 既有 + 5 新增；真实回环 socket，C5 R1 合规）。
3. **nano-kvcache pytest**（同镜像同形态，PYTHONPATH=/w/nano-kvcache/src；无模型/网络需求，从简未挂 .cache）：
   `... python3 -m pytest nano-kvcache/tests -q` → **23 passed in 0.90s**（20 既有 + 3 新增）。

与既有记录形态无偏差；mock-engine/kvcache 测试不需要 HF/模型缓存，按约定从简。

## 残留声明

- Dockerfile `-a` 移除未做镜像重建验证：改动面 = 构建参数删除，同源码编译已由 go vet/test 覆盖；下次
  镜像重建自然复验。
- informer tombstone（DeletedFinalStateUnknown）删除事件由 deletedPod 单测覆盖；经 fake-watch 断连触发的
  端到端 tombstone 路径未做（需注入 watch 断连，超出本批范围）。
- issue #7 其余各项（t6 prometheus 卷/探针、资源声明回填、pip pin 纪律、C4 §3 loadgen httpx 漂移）归
  Batch C，另记录。
