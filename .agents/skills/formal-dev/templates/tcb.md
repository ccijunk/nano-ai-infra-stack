# TCB Sign-Off & Model-to-Source Mapping · <Topic 名称>

> **阶段**：Stage 2 (`formal-model`) — 冻结前须逐条审阅签字。
> 凡被形式化模型**假设成立、但验证器本身无法检查**的外部组件或实现细节，必须全部登记在下表。

---

## 1. Trusted Computing Base (TCB) 签字表

| TCB-ID | 组件 / 边界 | 模型假设契约 | 若假设失效会打破哪条保证 | 绑定的实证测试（Given/When/Then） | 状态 |
|---|---|---|---|---|---|
| `TCB-01` | <组件名 + `file:line`> | <模型假定它保证什么> | <对应的 Safety/Liveness 名称> | `<test_file::test_name>` | `planned` / `verified` |

---

## 2. Model-to-Source 映射表（C7 Production Mapping）

| 模型变量 / 动作 | 本仓库代码（`file:line`） | 生产参照（`repos/...`） | 宿主进程 / 语言 | 降级与抽象说明 |
|---|---|---|---|---|
| `<var_or_action>` | `<nano path:line>` | `<repos path:line>` | `<process / lang>` | <砍掉了什么、为何仍保真> |
