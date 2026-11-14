#!/usr/bin/env python3
"""Bring the SFT corpus's prompt and budget up to the version that gets scored.

The corpus was exported on 2026-10-26 against a 16,692-character system turn and
the 4.5 min / 20 calls / 24 turns budget. The scored prompt is now
`submission/prompts/system.md` (9,837 B) with 5.5 min / 28 calls / 80 turns, so a
model trained on the old rows would learn to pace itself to a budget the harness
no longer gives it - the prompt says 28 calls while the training context says 20,
which is exactly the skew `prompts/system.md` is supposed to rule out.

What changes per row:

- `messages[0].content` becomes the current `system.md`, verbatim (the harness
  passes it unsubstituted, `{problem_description}` included).
- `messages[1].content` keeps its captured structure and only its budget lines
  and the budget prose are rewritten to the live numbers.
- the prompt was edited, so the pinned `HARNESS_SYSTEM_SHA256` in
  `training/export_sft.py` is updated to the new digest (the docstring there
  calls this out: an intentional prompt edit means re-pinning, not deleting the
  check).

Usage:
    python training/refresh_sft_corpus.py
    python training/refresh_sft_corpus.py --dry-run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA = REPO_ROOT / "training" / "data"
SYSTEM = REPO_ROOT / "submission" / "prompts" / "system.md"
EVAL_CONFIG = REPO_ROOT / "submission" / "eval_config.yaml"
MANIFEST = DATA / "manifest.json"
CORPORA = ("sft_train.jsonl", "sft_holdout.jsonl")

# The captured user turn spells the budget in two places: the bullet list under
# "Task Budget" and the prose line in the execution rules.
BUDGET_PATTERNS = (
    (re.compile(r"^- Time allowance: [\d.]+ minutes$", re.M), "- Time allowance: {max_time_minutes} minutes"),
    (re.compile(r"^- Tool calls allowance: \d+ calls$", re.M), "- Tool calls allowance: {max_tool_calls} calls"),
    (re.compile(r"^- Max loop iterations: \d+ turns$", re.M), "- Max loop iterations: {max_turns} turns"),
)
PROSE = (
    (re.compile(r"\babout [\d.]+ minutes per task\b"), "about {max_time_minutes} minutes per task"),
    (re.compile(r"\bafter \*\*\d+ tool calls\b"), "after **{max_tool_calls} tool calls"),
)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_budget() -> dict[str, float]:
    text = EVAL_CONFIG.read_text(encoding="utf-8")
    out: dict[str, float] = {}
    for key in ("max_time_minutes", "max_tool_calls", "max_turns"):
        m = re.search(rf"^\s*{key}:\s*([\d.]+)\s*$", text, re.M)
        if not m:
            raise SystemExit(f"ERROR: {key} missing from {EVAL_CONFIG}")
        out[key] = float(m.group(1)) if "." in m.group(1) else int(m.group(1))
    return out


def rewrite_user(text: str, budget: dict) -> tuple[str, list[str]]:
    """Rewrite only the budget mentions; return the text and what changed."""
    changes: list[str] = []
    for pattern, replacement in BUDGET_PATTERNS + PROSE:
        want = replacement.format(**budget)
        found = pattern.findall(text)
        for _ in found:
            changes.append(f"{pattern.pattern} -> {want}")
        text = pattern.sub(want, text)
    return text, changes


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    system_md = SYSTEM.read_text(encoding="utf-8")
    budget = read_budget()
    print(f"system.md: {len(system_md.encode('utf-8'))} B sha256 {sha256_text(system_md)}")
    print(f"budget: {budget}")
    if "{problem_description}" not in system_md:
        raise SystemExit("ERROR: system.md lost the {problem_description} placeholder")

    totals = {"rows": 0, "system_changed": 0, "user_changed": 0, "stale_budget_rows": 0}
    samples: list[str] = []
    for name in CORPORA:
        path = DATA / name
        if not path.exists():
            print(f"  {name}: absent, skipped")
            continue
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        for row in rows:
            messages = row["messages"]
            if messages[0]["content"] != system_md:
                messages[0]["content"] = system_md
                totals["system_changed"] += 1
            before = messages[1]["content"]
            after, changes = rewrite_user(before, budget)
            if changes:
                messages[1]["content"] = after
                totals["user_changed"] += 1
                totals["stale_budget_rows"] += 1
                if len(samples) < 3:
                    samples.append("\n".join(changes))
            row.setdefault("meta", {})["system_sha256"] = sha256_text(system_md)
            row["meta"]["budget"] = budget
            totals["rows"] += 1
        if not args.dry_run:
            with path.open("w", encoding="utf-8", newline="\n") as fh:
                for row in rows:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"  {name}: {len(rows)} rows rewritten")

    print(f"\nrows {totals['rows']}  system turn replaced in {totals['system_changed']}  "
          f"budget rewritten in {totals['user_changed']}")
    for s in samples:
        print("  e.g.", s.replace("\n", " | "))

    if not args.dry_run:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}
        manifest["system_sha256"] = sha256_text(system_md)
        manifest["system_bytes"] = len(system_md.encode("utf-8"))
        manifest["budget"] = {k: int(v) if float(v).is_integer() else v for k, v in budget.items()}
        manifest["refreshed_by"] = "training/refresh_sft_corpus.py"
        manifest["refreshed_note"] = (
            "System turn and budget rewritten to the scored prompt: the corpus "
            "was captured against a 16,692-char system turn and the 4.5 min / "
            "20 calls budget."
        )
        MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"manifest updated: {MANIFEST}")

        pin = sha256_text(system_md)
        export = REPO_ROOT / "training" / "export_sft.py"
        text = export.read_text(encoding="utf-8")
        m = re.search(r'HARNESS_SYSTEM_SHA256 = "([0-9a-f]{64})"', text)
        if not m:
            raise SystemExit("ERROR: HARNESS_SYSTEM_SHA256 not found in export_sft.py")
        if m.group(1) != pin:
            export.write_text(text.replace(m.group(1), pin), encoding="utf-8")
            print(f"export_sft.py pin: {m.group(1)[:12]} -> {pin[:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
