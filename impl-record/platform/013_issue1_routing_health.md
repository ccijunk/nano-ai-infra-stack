# platform/013 · issue-1 路由健康语义修复

- 日期：2026-10-11
- Topic：[doc/topics/issue1_routing_health.md](../../doc/topics/issue1_routing_health.md)
- 来源：[issue #1](https://github.com/ccijunk/nano-ai-infra-stack/issues/1)（分支 `fix/issue-1-routing`，worktree `.worktree/issue-1`）

## 决策

1. **三处缺陷、三个层次各自修，不做"一处大改"**：
   - strategy 层：`queueDepth` 缺 key → `+Inf`（惩罚），tie-break 语义不变。依据：
     gauge 缺失 ⇔ 抓取失败/未首抓（空闲也导出 0），"无证据"不得读成"最健康"。
   - gateway 层：请求预算阶段化——`Dialer.Timeout=2s` + `ResponseHeaderTimeout=25s`
     + 总预算 30s。2s 的取值依据 = 集群内健康 connect 亚毫秒（千倍余量）× 不对称
     代价（误判 = 多试一次且 failover 自愈；漏判 = 每请求烧满 30s 且重载下级联）。
   - pool 层：`podAddr` 加 `isPodReady && !Terminating` 两道闸（B 案直拨 podIP 必须
     自担 Service 免费提供的 Ready 过滤）；这同时是优雅下缩开关（SIGTERM → probe
     翻转 → 出路由表，不等进程退出）。
2. **Python-parity 契约本身被裁决为 bug**：原 "missing metric counts as 0" 注释与
   把它钉死的测试（`TestV2LeastQueue` missing-case）一并反转。Static provider 的
   "抓取失败仍保留可见" 行为**保持不变**（可见性正确，错的是下游零值解读）——两层
   各修各的，provider 不需要 else 打标（"缺失"本身就是信号）。
3. **issue 建议方向 4（static 后台刷新）不做**：毒性链已断，串行抓取是时延优化而非
   正确性问题，Static 是 LV1/测试接缝。声明为后续增量（见 topic 偏差节）。
4. **上游锚点驱动**：FilterReadyPod / scored[] / Envoy connect_timeout 三组
   file:line 锚点写入 topic 文档（C7 production mapping），修法顺序 = 上游层次复刻。

## 意外与排障

1. **模块缓存单例失效**：`.cache/go-mod` 中 k8s.io 全量缺失（T5 预取后被清理），
   首跑 `GOPROXY=off` 报 module lookup disabled。处置 = 按 C5 预取流程重灌
   （`goproxy.cn`，`go mod download all`），随后正式 LV1-a 以 `--network none` 离线
   通过。教训：单例缓存属宿主态，任何 `docker system prune` 类操作后应重验。
2. **旧测试钉的是错误契约**：`TestInformerPods` 用无 condition 的 pod 断言 "Running+IP
   即可路由"、`TestV2LeastQueue` 断言 "缺指标=0"。修复的反作用力落在测试上——两处
   全部反转并新增排除用例（`TestInformerExcludesNotReadyAndTerminating`、
   全缺指标确定性兜底）。这与 2026-10-09 review 的结论互证：**T5 交付时这些行为是
   "被测试固化的 bug"，不是笔误**。

## 验证结论

- **LV1-a 全绿（离线）**：`golang:1.27-bookworm` + `.cache/go-mod` 单例 + `--network none`，
  `go vet ./... && go test ./...` → 5 包 ok、vet 0 错（strategy/pool/gateway/metrics/autoscaler）。
- **LV2 推迟**（topic 偏差节）：杀 pod → least_queue 避开 + failover 不增长的场景
  验证依赖集群，作为增量补验（T4 推迟先例）。

## 编号与集成说明

- 本记录编号 = main 上 platform 目录最大编号（012）+ 1 = **013**。
- `feat/t5c-acceptance-issue11` 分支含重编号（t5c→012、t6→013、t5c-acc→014）：
  两分支合并时本 013 与该分支的 t6→013 冲突，由集成方统一重编号（149da45 先例）。
- 本 Topic 完成，待回写甘特图（root 写域）。
