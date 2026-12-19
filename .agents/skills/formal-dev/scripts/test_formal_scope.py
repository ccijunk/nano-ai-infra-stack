#!/usr/bin/env python3
"""Unit & structure tests for formal-dev workflow (pure stdlib)."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
SCRIPT = Path(__file__).resolve().parent / "check_formal_scope.py"
SKILLS_ROOT = REPO_ROOT / ".agents" / "skills"
EXPECTED_SKILLS = ("formal-dev", "formal-intent", "formal-model", "formal-verify", "formal-deliver")


def run_cli(*args: str) -> tuple[int, dict]:
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    verify_line = None
    for line in proc.stdout.splitlines():
        if line.startswith("VERIFY_JSON "):
            verify_line = line[len("VERIFY_JSON "):]
    assert verify_line is not None, f"missing VERIFY_JSON in stdout={proc.stdout!r} stderr={proc.stderr!r}"
    return proc.returncode, json.loads(verify_line)


class FormalScopeGateTest(unittest.TestCase):
    def _setup_workspace(self, tmp: Path, mutants: list[str] | None = None, tcbs: list[str] | None = None):
        spec_dir = tmp / "formal"
        spec_dir.mkdir(parents=True, exist_ok=True)
        model = spec_dir / "Model.tla"
        model.write_text("---- MODULE Model ----\nInv == TRUE\n====\n", encoding="utf-8")
        cfg = spec_dir / "MC_Safety.cfg"
        cfg.write_text("SPECIFICATION Spec\nINVARIANT Inv\n", encoding="utf-8")
        bug_cfg = spec_dir / "MC_Bug_Demo.cfg"
        bug_cfg.write_text("SPECIFICATION Spec\nCONSTANT Buggy = TRUE\n", encoding="utf-8")

        lock_file = spec_dir / "spec.lock.json"
        lock_args = [
            "lock",
            "--base-dir", str(spec_dir),
            "--lock-file", str(lock_file),
            "--spec", "Model.tla",
            "--spec", "MC_Safety.cfg",
            "--spec", "MC_Bug_Demo.cfg",
        ]
        for m in (["MC_Bug_Demo"] if mutants is None else mutants):
            lock_args.extend(["--mutant", m])
        for t in (["TCB-01"] if tcbs is None else tcbs):
            lock_args.extend(["--tcb", t])

        rc, data = run_cli(*lock_args)
        self.assertEqual(rc, 0, data)
        self.assertTrue(data["pass"])

        verify_json = spec_dir / "verify_out.json"
        verify_json.write_text(json.dumps({
            "backend": "tlc",
            "pass": True,
            "runs": [
                {"name": "MC_Safety", "expect": "pass", "actual": "pass", "states": 10},
                {"name": "MC_Bug_Demo", "expect": "fail", "actual": "fail", "caught": True, "violated": "Inv"},
            ],
        }), encoding="utf-8")

        receipt = spec_dir / "receipt.md"
        receipt.write_text(
            "# Verification Receipt\n\n"
            "## 3. Trusted Boundaries (TCB)\n\n"
            "| TCB-ID | Summary | Binding | Status |\n"
            "|---|---|---|---|\n"
            "| `TCB-01` | Metrics scrape contract | `internal/pool::TestInformerScrape` | `verified` |\n\n"
            "## 4. Not Promised / Guarantee Edges\n\n"
            "- Wall-clock latency\n",
            encoding="utf-8",
        )
        return spec_dir, model, lock_file, verify_json, receipt

    def test_lock_and_pass_verify_and_deliver(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            spec_dir, _, lock_file, verify_json, receipt = self._setup_workspace(Path(d))

            rc_v, dv = run_cli(
                "check", "--base-dir", str(spec_dir), "--lock-file", str(lock_file),
                "--stage", "verify", "--verify-json", str(verify_json),
            )
            self.assertEqual(rc_v, 0, dv)
            self.assertTrue(dv["pass"])
            self.assertEqual(dv["violations"], [])

            rc_d, dd = run_cli(
                "check", "--base-dir", str(spec_dir), "--lock-file", str(lock_file),
                "--stage", "deliver", "--verify-json", str(verify_json), "--receipt", str(receipt),
            )
            self.assertEqual(rc_d, 0, dd)
            self.assertTrue(dd["pass"])
            self.assertEqual(dd["violations"], [])

    def test_g1_tampered_spec_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            spec_dir, model, lock_file, verify_json, _ = self._setup_workspace(Path(d))
            model.write_text(model.read_text(encoding="utf-8") + "\\* tampered\n", encoding="utf-8")

            rc, data = run_cli(
                "check", "--base-dir", str(spec_dir), "--lock-file", str(lock_file),
                "--stage", "verify", "--verify-json", str(verify_json),
            )
            self.assertEqual(rc, 2)
            self.assertFalse(data["pass"])
            self.assertTrue(any(v["gate"] == "G1" and v["reason"] == "statement_preservation" for v in data["violations"]))

    def test_g2_surviving_mutant_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            spec_dir, _, lock_file, verify_json, _ = self._setup_workspace(Path(d))
            verify_json.write_text(json.dumps({
                "backend": "tlc",
                "pass": True,
                "runs": [
                    {"name": "MC_Safety", "expect": "pass", "actual": "pass"},
                    {"name": "MC_Bug_Demo", "expect": "fail", "actual": "pass", "caught": False},
                ],
            }), encoding="utf-8")

            rc, data = run_cli(
                "check", "--base-dir", str(spec_dir), "--lock-file", str(lock_file),
                "--stage", "verify", "--verify-json", str(verify_json),
            )
            self.assertEqual(rc, 2)
            self.assertFalse(data["pass"])
            self.assertTrue(any(v["gate"] == "G2" and v["reason"] == "surviving_mutant" for v in data["violations"]))

    def test_g2_zero_mutants_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            spec_dir, _, lock_file, verify_json, _ = self._setup_workspace(Path(d), mutants=[])

            rc, data = run_cli(
                "check", "--base-dir", str(spec_dir), "--lock-file", str(lock_file),
                "--stage", "verify", "--verify-json", str(verify_json),
            )
            self.assertEqual(rc, 2)
            self.assertFalse(data["pass"])
            self.assertTrue(any(v["gate"] == "G2" and v["reason"] == "zero_mutants" for v in data["violations"]))

    def test_g3_missing_tcb_binding_or_not_promised_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            spec_dir, _, lock_file, verify_json, receipt = self._setup_workspace(Path(d), tcbs=["TCB-01", "TCB-02"])
            receipt.write_text(
                "# Verification Receipt\n\n"
                "| `TCB-01` | Metrics scrape | `TODO` | `planned` |\n",
                encoding="utf-8",
            )

            rc, data = run_cli(
                "check", "--base-dir", str(spec_dir), "--lock-file", str(lock_file),
                "--stage", "deliver", "--verify-json", str(verify_json), "--receipt", str(receipt),
            )
            self.assertEqual(rc, 2)
            self.assertFalse(data["pass"])
            reasons = {(v["gate"], v["reason"]) for v in data["violations"]}
            self.assertIn(("G3", "missing_not_promised"), reasons)
            self.assertIn(("G3", "unbound_tcb"), reasons)
            self.assertIn(("G3", "missing_tcb_entry"), reasons)

    def test_skills_and_references_integrity(self) -> None:
        link_re = re.compile(r"\[[^\]]+\]\(([^)#]+)(?:#[^)]*)?\)")
        for skill in EXPECTED_SKILLS:
            skill_md = SKILLS_ROOT / skill / "SKILL.md"
            self.assertTrue(skill_md.is_file(), f"missing {skill_md}")
            text = skill_md.read_text(encoding="utf-8")
            self.assertTrue(text.startswith("---\n"), f"{skill_md} missing YAML frontmatter start")
            parts = text.split("---\n", 2)
            self.assertEqual(len(parts), 3, f"{skill_md} malformed YAML frontmatter")
            fm = parts[1]
            self.assertIn(f'name: "{skill}"', fm, f"{skill_md} name mismatch")
            self.assertIn("description:", fm, f"{skill_md} missing description")

            for target in link_re.findall(text):
                if target.startswith(("http://", "https://", "file://", "mailto:")):
                    continue
                resolved = (skill_md.parent / target).resolve()
                self.assertTrue(resolved.exists(), f"broken link {target!r} in {skill_md}")

        # Verify shared assets
        for rel in (
            "references/backends/tla.md",
            "templates/intent.md",
            "templates/tcb.md",
            "templates/receipt.md",
            "scripts/check_formal_scope.py",
        ):
            self.assertTrue((SKILLS_ROOT / "formal-dev" / rel).is_file(), f"missing formal-dev/{rel}")

        # Verify doc/reference/README.md links resolve
        ref_readme = REPO_ROOT / "doc" / "reference" / "README.md"
        self.assertTrue(ref_readme.is_file())
        for target in link_re.findall(ref_readme.read_text(encoding="utf-8")):
            if target.startswith(("http://", "https://", "file://", "mailto:")):
                continue
            resolved = (ref_readme.parent / target).resolve()
            self.assertTrue(resolved.exists(), f"broken ref link {target!r} in {ref_readme}")


if __name__ == "__main__":
    unittest.main()
