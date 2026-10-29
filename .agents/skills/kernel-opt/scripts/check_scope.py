#!/usr/bin/env python3
"""文件分权检查（Gate G3）：断言本次改动只落在允许路径内。

用法：
  python scripts/check_scope.py --allow optimization/ --allow nano-model/src/nano_model/kda_triton.py

规则：
  - 保护路径**任何情况下都不允许改动**（测试、基准规格、契约、PLAN）
  - 其余改动必须命中 --allow 前缀之一
退出码：0 通过；2 越界（输出 JSON，含违规清单）。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

PROTECTED = (
    "doc/contracts/",
    "PLAN.md",
    "bench_spec.py",
    "selftest.py",
    "/test/",
    "test_",
)


def changed_paths() -> list[str]:
    out = subprocess.run(
        ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
    ).stdout
    paths: list[str] = []
    for line in out.splitlines():
        if not line.strip():
            continue
        entry = line[3:].strip()
        if " -> " in entry:                    # 重命名：取目标路径
            entry = entry.split(" -> ")[-1]
        paths.append(entry.strip('"'))
    return paths


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow", action="append", default=[],
                    help="允许改动的路径前缀，可重复；默认 optimization/ 与 .agents/")
    args = ap.parse_args()
    allow = args.allow or ["optimization/", ".agents/"]

    paths = changed_paths()
    violations = []
    for p in paths:
        hit_protected = any(k in p for k in PROTECTED)
        hit_allowed = any(p.startswith(a) for a in allow)
        if hit_protected or not hit_allowed:
            violations.append({
                "path": p,
                "reason": "protected" if hit_protected else "outside allowed scope",
            })

    ok = not violations
    print(json.dumps({
        "ok": ok,
        "checked": len(paths),
        "allowed": allow,
        "violations": violations,
    }, ensure_ascii=False, indent=2))
    if not ok:
        print("G3 失败：改动越界。测试/基准/契约 只读，只能改 kernel。", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
