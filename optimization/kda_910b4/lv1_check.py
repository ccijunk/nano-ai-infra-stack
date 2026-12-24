#!/usr/bin/env python3
"""LV1 CPU-side static validator & scope gate for Ascend 910B4 KDA experiments (DESIGN v2 §5.2).

Checks before any NPU execution:
  1. AST parse of all target Python files
  2. Step B static guards on @triton.jit kernels:
     - No torch.nn.functional fallback
     - Mandatory .to(tl.int64) on tl.program_id(...) calls (prevents BH=32, T > 512K INT32 overflow)
     - Mandatory mask= keyword on tl.load/tl.store for non-divisible T boundary handling
  3. Zero private cluster / leak strings
  4. Optional Gate G3 file-ownership check via .agents/skills/kernel-opt/scripts/check_scope.py
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FILES = [
    "kernel/device_backend.py",
    "kernel/probe_910b4_hw.py",
    "optimization/kda_910b4/bench_spec.py",
    "optimization/kda_910b4/original_kda_910b4.py",
]
FORBIDDEN_RE = re.compile(
    r"(?:^|[\s'\"])(?:10\.\d+\.\d+\.\d+|172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+|192\.168\.\d+\.\d+)|\.kube/",
    re.IGNORECASE,
)


def is_triton_jit(fn: ast.FunctionDef) -> bool:
    for dec in fn.decorator_list:
        src = ast.unparse(dec)
        if "triton.jit" in src or "triton.autotune" in src:
            return True
    return False


def audit_file(path: Path) -> dict[str, object]:
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text, filename=str(path))
    issues: list[str] = []

    if FORBIDDEN_RE.search(text):
        issues.append("forbidden private string detected")

    jit_kernels = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and is_triton_jit(n)]
    int64_ok = True
    mask_ok = True
    for kfn in jit_kernels:
        ksrc = ast.unparse(kfn)
        if "torch.nn.functional" in ksrc or "F." in ksrc:
            issues.append(f"{kfn.name}: forbidden torch.nn.functional fallback")
        prog_ids = re.findall(r"tl\.program_id\([^)]*\)(?:\.to\(tl\.int64\))?", ksrc)
        if not prog_ids or any(".to(tl.int64)" not in p for p in prog_ids):
            int64_ok = False
            issues.append(f"{kfn.name}: missing .to(tl.int64) on tl.program_id")
        if "mask=" not in ksrc:
            mask_ok = False
            issues.append(f"{kfn.name}: missing tail boundary mask= on tl.load/tl.store")

    return {
        "file": str(path.relative_to(ROOT)),
        "ast_ok": True,
        "jit_kernels": [k.name for k in jit_kernels],
        "int64_guard": int64_ok,
        "mask_guard": mask_ok,
        "issues": issues,
        "pass": len(issues) == 0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="*", default=DEFAULT_FILES)
    ap.add_argument("--check-scope", action="store_true")
    ap.add_argument("--allow", action="append", default=[])
    args = ap.parse_args()

    results = []
    for rel in args.files:
        p = ROOT / rel
        if not p.exists():
            results.append({"file": rel, "ast_ok": False, "issues": ["file not found"], "pass": False})
            continue
        results.append(audit_file(p))

    scope_ok = True
    scope_out = None
    if args.check_scope:
        cmd = [
            sys.executable,
            str(ROOT / ".agents/skills/kernel-opt/scripts/check_scope.py"),
        ]
        for a in (args.allow or ["optimization/", "kernel/"]):
            cmd.extend(["--allow", a])
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        scope_ok = proc.returncode == 0
        scope_out = proc.stdout.strip()

    all_pass = all(r["pass"] for r in results) and scope_ok
    payload = {
        "level": "LV1",
        "ast_ok": all(r.get("ast_ok", False) for r in results),
        "int64_guard": all(r.get("int64_guard", True) for r in results),
        "mask_guard": all(r.get("mask_guard", True) for r in results),
        "scope_ok": scope_ok,
        "files": results,
        "pass": all_pass,
    }
    if scope_out:
        print(scope_out)
    print("VERIFY_JSON " + json.dumps(payload, ensure_ascii=False))
    return 0 if all_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())
