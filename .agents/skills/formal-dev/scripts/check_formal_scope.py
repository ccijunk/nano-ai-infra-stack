#!/usr/bin/env python3
"""Mechanical governance gate for the formal-dev workflow (pure stdlib).

Subcommands:
  lock   Compute SHA-256 hashes of frozen spec/mutant files and write spec.lock.json.
  check  Verify Statement-Preservation (G1), Anti-Vibe-Verification (G2), and
         TCB/Receipt completeness (G3), emitting a single-line VERIFY_JSON summary (G4).

Exit codes:
  0  all required gates passed
  2  one or more gates failed
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

PLACEHOLDER_BINDINGS = {"", "tbd", "todo", "n/a", "none", "-", "pending"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_rel(path_str: str, base_dir: Path) -> tuple[str, Path]:
    p = Path(path_str)
    full = p if p.is_absolute() else (base_dir / p)
    full_res = full.resolve()
    base_res = base_dir.resolve()
    try:
        rel = full_res.relative_to(base_res).as_posix()
    except ValueError:
        rel = p.as_posix()
    return rel, full_res


def emit_verify_json(payload: dict[str, Any]) -> None:
    print("VERIFY_JSON " + json.dumps(payload, ensure_ascii=False, sort_keys=True))


def cmd_lock(args: argparse.Namespace) -> int:
    base_dir = Path(args.base_dir).resolve()
    lock_path = Path(args.lock_file)
    if not lock_path.is_absolute():
        lock_path = (Path.cwd() / lock_path).resolve()

    if not args.spec:
        emit_verify_json({"gate": "check_formal_scope", "action": "lock", "pass": False, "error": "no --spec provided"})
        return 2

    specs: dict[str, str] = {}
    for spec_str in args.spec:
        rel, full = normalize_rel(spec_str, base_dir)
        if not full.is_file():
            emit_verify_json({
                "gate": "check_formal_scope",
                "action": "lock",
                "pass": False,
                "error": f"spec file not found: {spec_str}",
            })
            return 2
        specs[rel] = sha256_file(full)

    mutants = sorted(dict.fromkeys(m.strip() for m in args.mutant if m.strip()))
    tcbs = sorted(dict.fromkeys(t.strip() for t in args.tcb if t.strip()))
    properties = sorted(dict.fromkeys(p.strip() for p in args.property if p.strip()))

    data = {
        "version": 1,
        "base_dir_name": base_dir.name,
        "specs": dict(sorted(specs.items())),
        "properties": properties,
        "mutants": mutants,
        "tcbs": tcbs,
    }
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    emit_verify_json({
        "gate": "check_formal_scope",
        "action": "lock",
        "pass": True,
        "lock_file": lock_path.name,
        "spec_count": len(specs),
        "mutant_count": len(mutants),
        "tcb_count": len(tcbs),
    })
    return 0


def check_g1_statement_preservation(lock_data: dict[str, Any], base_dir: Path) -> list[dict[str, str]]:
    violations: list[dict[str, str]] = []
    specs = lock_data.get("specs", {})
    if not isinstance(specs, dict) or not specs:
        violations.append({"gate": "G1", "reason": "statement_preservation", "detail": "lock file has no specs"})
        return violations
    for rel, expected_hash in sorted(specs.items()):
        target = (base_dir / rel).resolve()
        if not target.is_file():
            violations.append({"gate": "G1", "reason": "statement_preservation", "detail": f"missing locked spec: {rel}"})
            continue
        actual_hash = sha256_file(target)
        if actual_hash != expected_hash:
            violations.append({
                "gate": "G1",
                "reason": "statement_preservation",
                "detail": f"hash mismatch for {rel}: expected {expected_hash[:12]} got {actual_hash[:12]}",
            })
    return violations


def check_g2_anti_vibe(lock_data: dict[str, Any], verify_json_path: str | None) -> list[dict[str, str]]:
    violations: list[dict[str, str]] = []
    mutants: list[str] = list(lock_data.get("mutants", []))
    if not mutants:
        violations.append({
            "gate": "G2",
            "reason": "zero_mutants",
            "detail": "spec.lock.json registers zero mutants; at least 1 mutant is required to prevent vibe verification",
        })
        return violations

    if not verify_json_path:
        violations.append({"gate": "G2", "reason": "missing_verify_json", "detail": "--verify-json is required"})
        return violations

    vp = Path(verify_json_path)
    if not vp.is_file():
        violations.append({"gate": "G2", "reason": "missing_verify_json", "detail": f"file not found: {verify_json_path}"})
        return violations

    try:
        vdata = json.loads(vp.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        violations.append({"gate": "G2", "reason": "invalid_verify_json", "detail": str(exc)})
        return violations

    runs_raw = vdata.get("runs")
    if isinstance(runs_raw, list):
        runs_map = {str(r.get("name")): r for r in runs_raw if isinstance(r, dict) and r.get("name")}
    elif isinstance(runs_raw, dict):
        runs_map = {str(k): v for k, v in runs_raw.items() if isinstance(v, dict)}
    else:
        runs_map = {}

    if not runs_map:
        if vdata.get("pass") is not True:
            violations.append({"gate": "G2", "reason": "verify_failed", "detail": "verify_json pass is not true and no runs[] present"})
        violations.append({
            "gate": "G2",
            "reason": "missing_mutant_runs",
            "detail": "verify_json must include runs[] covering expected-pass and mutant runs",
        })
        return violations

    for name, entry in sorted(runs_map.items()):
        expect = str(entry.get("expect", "pass")).lower()
        actual = str(entry.get("actual", "")).lower()
        caught = entry.get("caught")
        if expect == "pass":
            if actual != "pass":
                violations.append({
                    "gate": "G2",
                    "reason": "expected_pass_failed",
                    "detail": f"run {name} expected pass, got actual={actual or 'missing'}",
                })
        elif expect == "fail":
            is_caught = (caught is True) or (caught is None and actual == "fail")
            if not is_caught:
                violations.append({
                    "gate": "G2",
                    "reason": "surviving_mutant",
                    "detail": f"mutant {name} was not caught (actual={actual or 'missing'}, caught={caught})",
                })

    for m in mutants:
        if m not in runs_map:
            violations.append({
                "gate": "G2",
                "reason": "missing_mutant_run",
                "detail": f"registered mutant {m} not present in verify_json runs",
            })
            continue
        entry = runs_map[m]
        expect = str(entry.get("expect", "fail")).lower()
        actual = str(entry.get("actual", "")).lower()
        caught = entry.get("caught")
        if expect != "fail" or not ((caught is True) or (caught is None and actual == "fail")):
            violations.append({
                "gate": "G2",
                "reason": "surviving_mutant",
                "detail": f"registered mutant {m} did not fail as expected (expect={expect}, actual={actual}, caught={caught})",
            })

    if vdata.get("pass") is False:
        violations.append({"gate": "G2", "reason": "verify_overall_fail", "detail": "verify_json overall pass is false"})

    return violations


def check_g3_receipt(lock_data: dict[str, Any], receipt_path: str | None) -> list[dict[str, str]]:
    violations: list[dict[str, str]] = []
    if not receipt_path:
        violations.append({"gate": "G3", "reason": "missing_receipt", "detail": "--receipt is required for stage deliver"})
        return violations
    rp = Path(receipt_path)
    if not rp.is_file():
        violations.append({"gate": "G3", "reason": "missing_receipt", "detail": f"receipt not found: {receipt_path}"})
        return violations

    text = rp.read_text(encoding="utf-8")
    if not re.search(r"(?im)^#{1,6}\s+.*not\s+promised", text):
        violations.append({
            "gate": "G3",
            "reason": "missing_not_promised",
            "detail": "receipt.md must include a 'Not Promised' heading",
        })

    tcbs: list[str] = list(lock_data.get("tcbs", []))
    for tcb_id in tcbs:
        matching_lines = [line for line in text.splitlines() if tcb_id in line]
        if not matching_lines:
            violations.append({
                "gate": "G3",
                "reason": "missing_tcb_entry",
                "detail": f"TCB id {tcb_id} missing from receipt.md",
            })
            continue
        bound = False
        for line in matching_lines:
            if "|" in line:
                cells = [c.strip().strip("`") for c in line.strip().strip("|").split("|")]
                # Expect at least: | TCB-ID | summary | binding | [status] |
                if len(cells) >= 3:
                    candidate = cells[2].strip().lower()
                    if candidate not in PLACEHOLDER_BINDINGS:
                        bound = True
                        break
            else:
                after = line.split(tcb_id, 1)[1].strip(" :-`\t").lower()
                if after and after not in PLACEHOLDER_BINDINGS and not after.startswith(("todo", "tbd")):
                    bound = True
                    break
        if not bound:
            violations.append({
                "gate": "G3",
                "reason": "unbound_tcb",
                "detail": f"TCB id {tcb_id} in receipt.md has empty or placeholder test binding",
            })
    return violations


def cmd_check(args: argparse.Namespace) -> int:
    base_dir = Path(args.base_dir).resolve()
    lock_path = Path(args.lock_file)
    if not lock_path.is_file():
        emit_verify_json({
            "gate": "check_formal_scope",
            "stage": args.stage,
            "pass": False,
            "violations": [{"gate": "G1", "reason": "missing_lock_file", "detail": str(args.lock_file)}],
        })
        return 2

    try:
        lock_data = json.loads(lock_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        emit_verify_json({
            "gate": "check_formal_scope",
            "stage": args.stage,
            "pass": False,
            "violations": [{"gate": "G1", "reason": "invalid_lock_file", "detail": str(exc)}],
        })
        return 2

    violations: list[dict[str, str]] = []
    violations.extend(check_g1_statement_preservation(lock_data, base_dir))
    violations.extend(check_g2_anti_vibe(lock_data, args.verify_json))
    if args.stage == "deliver" or args.receipt:
        violations.extend(check_g3_receipt(lock_data, args.receipt))

    passed = len(violations) == 0
    emit_verify_json({
        "gate": "check_formal_scope",
        "stage": args.stage,
        "pass": passed,
        "spec_count": len(lock_data.get("specs", {})),
        "mutant_count": len(lock_data.get("mutants", [])),
        "tcb_count": len(lock_data.get("tcbs", [])),
        "violations": violations,
    })
    return 0 if passed else 2


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Mechanical gate for formal-dev workflow.")
    sub = ap.add_subparsers(dest="command", required=True)

    p_lock = sub.add_parser("lock", help="Freeze spec files into spec.lock.json.")
    p_lock.add_argument("--base-dir", default=".", help="Base directory for relative spec paths.")
    p_lock.add_argument("--lock-file", required=True, help="Path to output spec.lock.json.")
    p_lock.add_argument("--spec", action="append", default=[], help="Spec/config file to hash (repeatable).")
    p_lock.add_argument("--property", action="append", default=[], help="Core property name (repeatable).")
    p_lock.add_argument("--mutant", action="append", default=[], help="Mutant/bug-toggle run name (repeatable).")
    p_lock.add_argument("--tcb", action="append", default=[], help="TCB entry ID (repeatable).")
    p_lock.set_defaults(func=cmd_lock)

    p_check = sub.add_parser("check", help="Run G1/G2/G3 gates against spec.lock.json.")
    p_check.add_argument("--base-dir", default=".", help="Base directory matching lock creation.")
    p_check.add_argument("--lock-file", required=True, help="Path to spec.lock.json.")
    p_check.add_argument("--stage", choices=("verify", "deliver"), required=True, help="Workflow stage.")
    p_check.add_argument("--verify-json", default=None, help="Path to verifier output JSON.")
    p_check.add_argument("--receipt", default=None, help="Path to receipt.md (required for deliver).")
    p_check.set_defaults(func=cmd_check)

    return ap


def main() -> int:
    args = build_parser().parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
