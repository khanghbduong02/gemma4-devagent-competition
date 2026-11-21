#!/usr/bin/env python3
"""Checks for training/import_public_tasks.py, on a small local fixture."""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
good_patch = (
    "diff --git a/pkg/a.py b/pkg/a.py\n"
    "--- a/pkg/a.py\n"
    "+++ b/pkg/a.py\n"
    "@@ -1 +1 @@\n-old\n+new\n"
)
instances = [
    {"instance_id": "ok__1", "repo": "pkg", "base_commit": "abc",
     "problem_statement": "Fix the thing so the graded tests pass on the snapshot", "patch": good_patch,
     "FAIL_TO_PASS": ["tests/test_a.py::test_one"]},
    {"instance_id": "big__1", "repo": "pkg", "base_commit": "abc",
     "problem_statement": "Fix the thing so the graded tests pass on the snapshot",
     "patch": good_patch + ("+x\n" * 9000), "FAIL_TO_PASS": ["t"]},
    {"instance_id": "wide__1", "repo": "pkg", "base_commit": "abc",
     "problem_statement": "Fix the thing so the graded tests pass on the snapshot",
     "patch": good_patch + "+++ b/pkg/b.py\n+++ b/pkg/c.py\n+++ b/pkg/d.py\n",
     "FAIL_TO_PASS": ["t"]},
    {"instance_id": "notest__1", "repo": "pkg", "base_commit": "abc",
     "problem_statement": "Fix the thing so the graded tests pass on the snapshot", "patch": good_patch,
     "FAIL_TO_PASS": []},
    {"instance_id": "short__1", "repo": "pkg", "base_commit": "abc",
     "problem_statement": "fix", "patch": good_patch, "FAIL_TO_PASS": ["t"]},
]

with tempfile.TemporaryDirectory() as tmp:
    src = pathlib.Path(tmp) / "in.jsonl"
    out = pathlib.Path(tmp) / "out.jsonl"
    src.write_text("\n".join(json.dumps(i) for i in instances) + "\n", encoding="utf-8")
    proc = subprocess.run([sys.executable, str(ROOT / "training/import_public_tasks.py"),
                           "--instances", str(src), "--out", str(out)],
                          capture_output=True, text=True)
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    checks = [
        ("exit status", proc.returncode == 0, proc.stderr.strip()[:200]),
        ("only the usable instance survives", len(rows) == 1, f"{len(rows)} rows"),
        ("id maps from instance_id", rows and rows[0]["id"] == "ok__1", ""),
        ("public rows are marked unverified", rows and rows[0]["verified"] is False, ""),
        ("source is recorded", rows and rows[0]["source"] == "swe-smith", ""),
        ("filters are reported", "patch too large" in proc.stdout
         and "too many files" in proc.stdout and "no FAIL_TO_PASS" in proc.stdout, ""),
    ]

failed = 0
for name, ok, detail in checks:
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail and not ok else ""))
    failed += 0 if ok else 1
print(f"\n{len(checks) - failed}/{len(checks)} checks passed")
sys.exit(1 if failed else 0)
