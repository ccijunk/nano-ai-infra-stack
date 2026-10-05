# root/023 · 勘误——撤销 vendor 入库（C4 v1.4 / C5 v2.3）

- 日期：2026-10-05
- 线：root
- 触发：用户质询 "why do you want vendor"——指向 root/022 / C4 v1.3 §2 / C5 v2.2 里的「模块依赖 `vendor/` 入库」条款。

## 事实核查

- **我的真实理由（回答用户）**：vendor/ 是让 C5 `--network none` 配**现成** `golang:1.22-bookworm` 镜像跑通的最省事形态——依赖折进工作树，无需挂载、无需预取。这是对 LV1 命令形态的便利取舍。
- **我宣称的理由（"Go 社区常规实践"）无锚**：生产锚点反向——aibrix **不提交 vendor/**（仓库无 vendor 目录，全文 60 MB；`.gitignore` L18 的 vendor 行被注释）。生产在构建/CI 时联网拉依赖。
- 三态纪律第五次违规，同根因：把实现偏好写成社区/生产事实。

## 为什么 vendor 对本栈确实是错的（两条独立理由）

1. **C5 §0 单例精神**：vendor = 每 clone 一份依赖拷贝；模块缓存 = 宿主一份单例、跨容器共享（`.cache/` HF 资产同款模式）。client-go 依赖树数十 MB、数千文件，提交进公开作品集仓库 = 机械噪音 + 每次依赖升级全量 diff。
2. **确定性不靠 vendor**：go.sum 才是 pin；模块缓存按 hash 对内容寻址、逐条校验 go.sum——离线可复现与 vendor 无关。Docker 多阶段构建本来就在联网期跑（C5 只约束测试运行），构建期同样不需要 vendor。

## 变更

- **C4 → v1.4**：§2 Go 行撤销「vendor/ 入库」，改为「不提交 vendor/（aibrix 反向锚点）；pin = go.sum；GOPROXY 兜底」。
- **C5 → v2.3**：Go LV1-a 形态改为**模块缓存单例挂载** `.cache/go-mod → /go/pkg/mod`（宿主单例、gitignore、容器内预取一次后离线）；§3 补预取命令（与 HF 预取同款形态）；§6 措辞同步。

## 关联

- root/022（vendor 条款的出处——记录只增不改，本记录勘误）
- root/021（三态纪律——第五次违规，同根因：偏好伪装成事实）
- platform/005 决策⑤（vendor 表述）随本记录作废；t5 设计文档同步（platform commit 引本记录）
