# 013 · Git 历史清除 `__pycache__` + `.gitignore` 落地

日期：2026-10-03 ｜ 线：root ｜ 类型：仓库卫生（用户指令：remove it from history）

## 决策

公开作品集仓库不追踪构建产物。T1a 提交（旧 f9675be）因当时无 `.gitignore` 误提交 13 个 `.pyc`，
此后从未再 commit 过 pyc 内容（本次工作树中的 M 均为运行 selftest 的噪音）。用户裁决从历史中
彻底移除，而非仅前向修复（前向修复会保留公开历史中的垃圾 blob）。

## 执行

```bash
git bundle create /tmp/stack-pre-rewrite.bundle --all        # 全 refs 备份
git filter-branch --force --index-filter \
  'git rm -r --cached --ignore-unmatch nano-model/src/nano_model/__pycache__' -- --all
```

- filter-branch 自动保留 `refs/original/`（本地二重保险，验证后可 `git for-each-ref` 清理）
- 新增 `.gitignore`：`__pycache__/`、`*.pyc`、`.venv/`
- 已 push 的历史（f9675be 及之前）同样被改写 → 需要 `git push --force-with-lease`

## 哈希映射（旧 → 新）

| 旧 | 新 | 主题 |
|---|---|---|
| f9675be | a12144a | t1a（pycache 引入点） |
| 1b9bea7 | c2f49ff | t1b MLA |
| 648f1a4 | b0ce572 | wip(root/012) |
| 1f66581 | 1b158a8 | wip |
| 8f22272 | 0bfc177 | wip(train/t2b)，改写时 HEAD |

## 引用影响面

- 全仓库 grep：stack 内部 commit 哈希引用唯一一处 = `doc/topics/t1c_swa_csa.md` L6（已同步为 c2f49ff）
- fork submodule pin（nano-vllm `bb823b3` 等）指向**其他仓库**，不受本仓库改写影响
- harness 侧 submodule pin（历史记录于 harness impl-record/040）不回改；pin 随 T1c 流程正常前移

## 验证

- `git log --oneline main -- nano-model/src/nano_model/__pycache__` → 空
- `git ls-files | grep -c __pycache__` → 0
