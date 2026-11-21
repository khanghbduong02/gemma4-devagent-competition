#!/usr/bin/env python3
"""Filter a public SWE corpus into rows our SFT exporter can read.

Why the filters. Our budget is 28 calls and the training window is 8192
tokens, so a public instance is only usable if its gold patch is small and
touches few files. SWE-smith ships patches up to 223 KB; feeding those to the
exporter teaches one giant blind write, which is exactly the behaviour the
traces show failing.

What the output is. Rows in the schema of the competition `tasks.jsonl`
(id, repo, base_commit, problem_statement, test_patch, patch, FAIL_TO_PASS),
plus `source` and `verified: false`. The flag is deliberate: public rows have no
snapshot in this workspace, so the exporter's replay check cannot run on them,
and they must never be confused with the replay-verified competition corpus.

Usage:
    python training/import_public_tasks.py --instances swe_smith.jsonl \
        --out training/data/public_tasks.jsonl
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

MAX_PATCH_BYTES = 8_000
MAX_FILES = 3
MIN_STATEMENT_CHARS = 50


def files_touched(patch: str) -> int:
    return sum(1 for line in patch.splitlines() if line.startswith("+++ b/"))


def as_list(value) -> list[str]:
    if isinstance(value, list):
        return [str(v) for v in value]
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except ValueError:
            return [value] if value else []
        return [str(v) for v in parsed] if isinstance(parsed, list) else []
    return []


def convert(instance: dict) -> tuple[dict | None, str]:
    patch = instance.get("patch") or ""
    statement = instance.get("problem_statement") or ""
    fails = as_list(instance.get("FAIL_TO_PASS"))
    if len(patch.encode("utf-8")) > MAX_PATCH_BYTES:
        return None, "patch too large"
    if files_touched(patch) > MAX_FILES:
        return None, "too many files"
    if not fails:
        return None, "no FAIL_TO_PASS"
    if len(statement) < MIN_STATEMENT_CHARS:
        return None, "statement too short"
    row = {
        "id": instance.get("instance_id") or instance.get("id"),
        "repo": instance.get("repo") or "",
        "base_commit": instance.get("base_commit") or "",
        "problem_statement": statement,
        "test_patch": instance.get("test_patch") or "",
        "patch": patch,
        "FAIL_TO_PASS": fails,
        "PASS_TO_PASS": as_list(instance.get("PASS_TO_PASS")),
        "source": instance.get("source") or "public",
        "verified": False,
    }
    if not row["id"]:
        return None, "no id"
    return row, "kept"


def main() -> None:
    global MAX_PATCH_BYTES, MAX_FILES
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--instances", type=Path, required=True,
                    help="JSONL (one instance per line) or a JSON list")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--source", default="swe-smith")
    ap.add_argument("--max-patch-bytes", type=int, default=MAX_PATCH_BYTES)
    ap.add_argument("--max-files", type=int, default=MAX_FILES)
    args = ap.parse_args()

    MAX_PATCH_BYTES, MAX_FILES = args.max_patch_bytes, args.max_files

    text = args.instances.read_text(encoding="utf-8")
    if text.lstrip().startswith("["):
        instances = json.loads(text)
    else:
        instances = [json.loads(line) for line in text.splitlines() if line.strip()]

    kept, reasons = [], Counter()
    for instance in instances:
        instance.setdefault("source", args.source)
        row, why = convert(instance)
        reasons[why] += 1
        if row:
            kept.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as fh:
        for row in kept:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"read {len(instances)} instances, kept {len(kept)}")
    for reason, count in reasons.most_common():
        print(f"  {reason}: {count}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
