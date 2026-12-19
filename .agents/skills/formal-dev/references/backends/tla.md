# Backend Guide · TLA+ / TLC

> `formal-dev` 首版插件化后端指南。适用对象：**分布式控制面、并发状态机、背压队列、异步指标抓取与扩缩容竞态**。
> 预留同级扩展卡：`z3.md`（SMT 约束求解 / 资源分配）、`dafny.md`（函数级契约证明）。

## 1. TLA+ 擅长 vs 不擅长

| 擅长（可直接证明 / 抓反例） | 不擅长（应放入 `Not Promised` 或交给仿真器） |
|---|---|
| 安全性（Safety）：不丢不重、容量不越界、流式首 token 后不重试 | 精确定量阈值（如 `0.15` vs `0.20`） |
| 竞态条件：陈旧快照 `obsKV` vs 真实状态 `podKV` 的惊群窗口 | 挂钟延迟 / P99 TTFT / 60s 冷启动分布 |
| 活跃性（Liveness）：扩缩容盲区死锁、停发后最终排空 | 无界输出下的统计意义“99% 零抢占” |

## 2. 建模约定（Small-Scope + 竞态暴露）

1. **小范围假设（Small-Scope Hypothesis）**：用最小能暴露并发交错的常数（例如 `Pods = {p1, p2}`, `Reqs = {r1, r2, r3}`, `KVCap = 6`），把显式状态空间控制在数千到数十万状态内（秒级完成）。
2. **拆分真实状态与观测快照**：凡存在异步 scrape / watch 延迟的系统，必须把真实值（`podKV`）和网关缓存值（`obsKV`）拆成两个独立变量，并由非确定性 `SyncMetrics` 动作推进。
3. **`SYMMETRY` 对称集纪律**：
   - 验证 **Safety（不变式 + 动作属性）**：可以在 `.cfg` 中启用 `SYMMETRY` 显著压缩状态空间；
   - 验证 **Liveness（`WF_vars` / `SF_vars` 时序属性）**：**必须关闭 `SYMMETRY`**（TLC 在对称约简下对某些 fairness/liveness 属性可能给出错误结论）。
4. **Mutant / Bug 开关模式**：
   - 通过 `CONSTANTS` 布尔开关（如 `BuggyResetOpt`、`AutoscalerSeesGWQ`）在同一份 `.tla` 规约中派生独立 `.cfg`：
     - `MC_Safety.cfg` / `MC_Liveness.cfg`：预期 `PASS`；
     - `MC_Bug_<Name>.cfg`：开启缺陷开关，预期 `FAIL`（TLC 必须给出针对目标性质的反例轨迹）。
   - 这样既防止规约与 Mutant 分叉漂移，又保证每个 Mutant 都能被 `check_formal_scope.py` 机械核验。

## 3. 容器化离线运行（C5 R1 / R3 / R4）

遵循 C5：不在宿主安装 Java/TLC，统一使用轻量验证镜像 `nano-stack/verify:tla`（`eclipse-temurin:21-jre-alpine` + 固定版本 `tla2tools.jar`）离线挂载运行：

```bash
# 仅首次构建需要联网
docker build -f <component>/formal/Dockerfile.tla -t nano-stack/verify:tla <component>/formal

# 日常 LV1 验证一律离线纯 CPU 运行
docker run --rm --network none \
  -v "$PWD":/w -w /w/<component>/formal \
  nano-stack/verify:tla python3 verify_tla.py
```

### `VERIFY_JSON` 契约（供 `check_formal_scope.py` 消费）

`verify_tla.py` 须同时将结果写入 `<component>/formal/verify_out.json` 并在 stdout 打印单行 `VERIFY_JSON {...}`：

```json
{
  "backend": "tlc",
  "pass": true,
  "runs": [
    {
      "name": "MC_Safety",
      "expect": "pass",
      "actual": "pass",
      "states": 12345,
      "seconds": 1.2,
      "detail": "ok"
    },
    {
      "name": "MC_Bug_StaleReset",
      "expect": "fail",
      "actual": "fail",
      "caught": true,
      "violated": "NoThunderingHerdBeyondDodge",
      "states": 42,
      "seconds": 0.4,
      "detail": "counterexample reproduced"
    }
  ]
}
```

> 关键要求：预期 `fail` 的 Mutant **必须** 因目标不变式/活跃性失败（`caught: true` 且 `violated` 非空），不能把语法错误或超时当作 `caught: true`。

## 4. 未来后端扩展约定

新增 `z3.md` / `dafny.md` 时只需保持同一套接口：
- 小范围/有界假设写进 `intent.md` 的 `Guarantee Edges`；
- 至少 1 个 Mutant（改松约束或注入 Bug 案例）注册进 `spec.lock.json`；
- 输出符合上表 `runs[]` 结构的 `verify_out.json` 与单行 `VERIFY_JSON`；
- 容器化离线运行（`docker run --rm --network none`）。
