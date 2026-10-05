# root/025 · Go 版本现代化——go 1.25 指令 + golang:1.27 构建镜像（C4 v1.6 / C5 v2.4）

- 日期：2026-10-05
- 线：root
- 触发：用户连续质询「go 1.22 why do you use this old version」「client_golang v1.20.4 … why, there so many cve in this version」。

## 三态归属（本裁决的核心）

- **anchor（保留）**：aibrix `go.mod` `go 1.22.5`（L3）锚定的是构建**形态**——多阶段、`CGO_ENABLED=0`、distroless/static、不提交 vendor、层序降噪。这些不变。
- **erratum（撤销）**：「Go 版本也锚 aibrix」是我把形态保真（C7）过度延伸到版本保真——aibrix 钉旧版只反映其发版时点，不是保真要求。与 root/023 vendor 事件同根因（把 decision 包装成 anchor），第三次。
- **decision（新裁决）**：go 指令 `1.25.0` + 构建镜像 `golang:1.27-bookworm` + 依赖全层级现代化。

## 事实依据（三条独立证据链）

1. **EOL**：Go 只维护最近两个 minor（裁决时点 = 1.27/1.26）；`golang:1.22-bookworm` 工具链 2025-02 起无标准库安全修复，会原样进入公开作品集仓库的产物。
2. **go 指令墙**：client_golang 最新 v1.24.1 要求 `go 1.25.0`；两个模块级 CVE 的修复版（klauspost/compress ≥v1.18.7 要求 go 1.24、x/sys ≥v0.44.0 要求 go 1.25）在 go 1.22 指令下**结构性不可达**——留 1.22 等于永久携带。
3. **实测归零**：升级后 `govulncheck ./...` = `No vulnerabilities found`（此前 0 可达 + 2 模块级）；且 `go mod tidy` 后 **klauspost/compress 彻底退出依赖图**（v1.24 的 import 路径不再引用）——s2 CVE 面从「修复」变为「不存在」。

## 版本裁决过程（归属如实记录）

三条路（留 1.22 原样 / 留 1.22 升依赖 / 现代化）呈报后用户未答复，转入指标体系教学问；其后指令 "execute"。按用户既定规则（T1e 裁决⑤：开放问题用户不答 → 按推荐决定 + 记录，不重复追问），**采纳推荐 = 现代化**。本记录即该决策的落档。

## 落地差异（同一 pin 引发的连锁）

- `go get client_golang@v1.24.1` 单 pin 即可：MVS 自动带 compress → v1.19.1、x/sys → v0.47.0、common → v0.70.1、procfs → v0.21.1、protobuf → v1.36.11。
- **client_golang v1.24 exposition 是 WYSIWYG**：CounterOpts 名字给什么输出什么（不再自动补 `_total`）。为保 C2/B3 契约名（`nano_gateway_routed_total`，Python client 行为），Go 侧把后缀**显式写进 CounterOpts**。V1–V9 host 测试据此修正后全绿。

## 变更

- C4 → v1.6：§2 Go 行（go 1.22 → go 指令 1.25.0 + golang:1.27-bookworm，标注决策与理由）；§3 gateway 行构建镜像同步。
- C5 → v2.4：§2/§3 LV1-a 预取与测试命令、§6 nano-aibrix 行镜像名同步。
- `nano-aibrix/go.mod`：`go 1.25.0`；go.sum 重生成。

## 关联

- root/022（平台线转 Go——形态锚点不变）、root/023（vendor 勘误——同根因第三次：版本锚定）、C7 §1（语言/形态判据本义）
- platform/006（T5 chunk 1 实现记录，引用本记录的 WYSIWYG 修正）
