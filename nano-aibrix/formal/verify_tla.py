#!/usr/bin/env python3
"""C5 LV1 containerized TLC runner for ElasticLLMGateway.tla (pure stdlib).

Runs all registered expected-PASS and expected-FAIL (Mutant/Probe) TLC configs,
parses state counts and violated property names, writes verify_out.json, and
emits a single-line VERIFY_JSON summary to stdout.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
TLA_JAR = Path("/opt/tla/tla2tools.jar")
SPEC = HERE / "ElasticLLMGateway.tla"

# (cfg_name, expect, expected_violated_any)
RUN_MATRIX: list[tuple[str, str, tuple[str, ...]]] = [
    ("MC_Safety", "pass", ()),
    ("MC_Liveness", "pass", ()),
    ("MC_Preemption_Bounded", "pass", ()),
    ("MC_Preemption_Probe", "fail", ("NoPreemption",)),
    ("MC_Bug_StaleReset", "fail", ("NoThunderingHerdBeyondDodge",)),
    ("MC_Bug_AutoscalerBlindSpot", "fail", ("EventualDrain", "ScaleOutBreaksSaturation")),
]

STATES_RE = re.compile(r"(\d+)\s+states generated,\s+(\d+)\s+distinct states found")
INV_VIOL_RE = re.compile(r"Error:\s+Invariant\s+([A-Za-z0-9_]+)\s+is violated")
PROP_VIOL_RE = re.compile(r"Error:\s+Temporal properties(?:\s+([^\n.]+?))?\s+were violated")
ACTION_VIOL_RE = re.compile(r"Error:\s+Action property\s+([A-Za-z0-9_]+)\s+is violated")
DEADLOCK_RE = re.compile(r"Error:\s+Deadlock reached")


def parse_tlc_output(stdout: str, stderr: str) -> dict[str, Any]:
    combined = stdout + "\n" + stderr
    states = 0
    distinct = 0
    m = STATES_RE.search(combined)
    if m:
        states = int(m.group(1))
        distinct = int(m.group(2))

    violated: str | None = None
    if m := INV_VIOL_RE.search(combined):
        violated = m.group(1)
    elif m := ACTION_VIOL_RE.search(combined):
        violated = m.group(1)
    elif m := PROP_VIOL_RE.search(combined):
        violated = m.group(1).strip() if m.group(1) else "TemporalProperty"
    elif DEADLOCK_RE.search(combined):
        violated = "Deadlock"

    syntax_or_eval_error = any(
        needle in combined
        for needle in (
            "Parsing or semantic analysis failed",
            "SANY",
            "TLC threw an unexpected exception",
            "Cannot find source file",
            "Configuration file error",
        )
    )
    return {
        "states": states,
        "distinct_states": distinct,
        "violated": violated,
        "syntax_or_eval_error": syntax_or_eval_error,
    }


def run_one(name: str, expect: str, target_props: tuple[str, ...]) -> dict[str, Any]:
    cfg = HERE / f"{name}.cfg"
    if not cfg.is_file():
        return {
            "name": name,
            "expect": expect,
            "actual": "error",
            "caught": False,
            "detail": f"missing config {cfg.name}",
        }

    meta_dir = Path(tempfile.mkdtemp(prefix=f"tlc_{name}_"))
    t0 = time.monotonic()
    try:
        cmd = [
            "java",
            "-XX:+UseParallelGC",
            "-Xmx1g",
            "-cp",
            str(TLA_JAR),
            "tlc2.TLC",
            "-workers",
            "auto",
            "-metadir",
            str(meta_dir),
            "-config",
            str(cfg),
            str(SPEC),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, cwd=str(HERE))
        elapsed = round(time.monotonic() - t0, 3)
        parsed = parse_tlc_output(proc.stdout, proc.stderr)
        combined = proc.stdout + "\n" + proc.stderr

        if parsed["syntax_or_eval_error"]:
            return {
                "name": name,
                "expect": expect,
                "actual": "error",
                "caught": False,
                "states": parsed["states"],
                "distinct_states": parsed["distinct_states"],
                "seconds": elapsed,
                "violated": parsed["violated"],
                "detail": "TLC parse/eval error: " + combined.strip().splitlines()[-1][:200],
            }

        ok_zero = proc.returncode == 0 and parsed["violated"] is None
        actual = "pass" if ok_zero else "fail"

        if expect == "pass":
            return {
                "name": name,
                "expect": "pass",
                "actual": actual,
                "states": parsed["states"],
                "distinct_states": parsed["distinct_states"],
                "seconds": elapsed,
                "violated": parsed["violated"],
                "detail": "ok" if actual == "pass" else f"unexpected violation: {parsed['violated']}",
            }

        # expect == "fail" (Mutant / Probe): must fail on its target property, NOT TypeOK or syntax!
        violated = parsed["violated"]
        matched = [p for p in target_props if violated and p in violated]
        if not matched and violated == "TemporalProperty" and target_props:
            matched = [p for p in target_props if p in combined] or [target_props[0]]

        caught = (actual == "fail") and bool(matched)
        return {
            "name": name,
            "expect": "fail",
            "actual": actual,
            "caught": caught,
            "violated": violated,
            "states": parsed["states"],
            "distinct_states": parsed["distinct_states"],
            "seconds": elapsed,
            "detail": (
                f"counterexample reproduced ({violated})"
                if caught
                else f"mutant not caught on target {target_props}: actual={actual}, violated={violated}"
            ),
        }
    finally:
        shutil.rmtree(meta_dir, ignore_errors=True)
        for trace in HERE.glob("*_TTrace_*.tla"):
            trace.unlink(missing_ok=True)
        for trace in HERE.glob("*_TTrace_*.bin"):
            trace.unlink(missing_ok=True)


def main() -> int:
    if not TLA_JAR.is_file():
        summary = {"backend": "tlc", "pass": False, "error": f"missing {TLA_JAR}", "runs": []}
        print("VERIFY_JSON " + json.dumps(summary, ensure_ascii=False, sort_keys=True))
        return 2

    runs: list[dict[str, Any]] = []
    all_ok = True
    for name, expect, target_props in RUN_MATRIX:
        res = run_one(name, expect, target_props)
        runs.append(res)
        if expect == "pass" and res["actual"] != "pass":
            all_ok = False
        if expect == "fail" and not res.get("caught", False):
            all_ok = False

    summary = {
        "backend": "tlc",
        "spec": SPEC.name,
        "pass": all_ok,
        "runs": runs,
    }
    (HERE / "verify_out.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print("VERIFY_JSON " + json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
