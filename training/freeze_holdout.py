#!/usr/bin/env python3
"""Freeze and validate the 24-task stratified hold-out list.

The list is frozen at iteration 9, before any training run, so that the
training data can permanently exclude it and a later LoRA/RFT checkpoint can
be compared against the base model on tasks it never saw.

Selection rule (deterministic, re-runnable):

1. The 10 tasks that formed the iteration 5-9 local dev sample are kept as
   hold-out tasks: they are already "seen" by prompt iteration, so training
   on them would overstate progress. Three of them are flagged:
   - requests_7315 is harness-blocked locally (its test_patch cannot apply
     to the shipped snapshot);
   - httpx_3672, requests_7315, requests_7427 live in src-layout repositories,
     where the local subprocess sandbox used to grade the released wheels
     instead of the workspace source (fixed in the iteration 9 eval cell).
2. The remaining quota (13 fastapi, 8 rich, 2 requests, 1 httpx = 24 total)
   is filled per repository from the non-env-blocked pool, sorted by
   instance_id, taking evenly spaced indices so the picks spread across the
   dataset instead of clustering at one end.
3. Env-blocked tasks (test_patch referencing inline_snapshot or httpbin)
   are never picked: they cannot be graded in the local wheelhouse, so they
   would add nothing to a hold-out measurement.

Usage:
    python training/freeze_holdout.py            # write, refuse if exists
    python training/freeze_holdout.py --force    # rewrite
    python training/freeze_holdout.py --check    # compare with the frozen file
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = REPO_ROOT.parent / "gemma4-workspace" / "data" / "gemma-4-developer-agent"
DEFAULT_TASKS = DEFAULT_DATA_DIR / "tasks.jsonl"
DEFAULT_OUT = REPO_ROOT / "training" / "holdout_tasks.json"

# The iteration 5-9 dev sample, in eval-cell order.
DEV_SAMPLE = [
    "fastapi_15661",
    "fastapi_15588",
    "fastapi_15589",
    "httpx_3672",
    "rich_4077",
    "fastapi_15280",
    "requests_7427",
    "rich_4070",
    "fastapi_15023",
    "requests_7315",
]

# Quotas by repo, ~ proportional to the dataset (67 fastapi / 48 rich /
# 13 requests / 1 httpx), rounded to 24 total.
QUOTA = {
    "fastapi/fastapi": 13,
    "Textualize/rich": 8,
    "psf/requests": 2,
    "encode/httpx": 1,
}

ENV_BLOCKED_MARKERS = ("inline_snapshot", "httpbin")

FLAGS = {
    "requests_7315": ["harness_blocked", "src_layout"],
    "httpx_3672": ["src_layout"],
    "requests_7427": ["src_layout"],
}


def load_tasks(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def env_blocked(task: dict) -> bool:
    return any(marker in (task.get("test_patch") or "") for marker in ENV_BLOCKED_MARKERS)


def pick_evenly(pool: list[dict], k: int) -> list[dict]:
    """k evenly spaced entries of an id-sorted pool (deterministic)."""
    n = len(pool)
    if k <= 0 or n == 0:
        return []
    if k >= n:
        return list(pool)
    if k == 1:
        return [pool[n // 2]]
    indices = sorted({round(i * (n - 1) / (k - 1)) for i in range(k)})
    return [pool[i] for i in indices]


def build_list(tasks: list[dict]) -> dict:
    by_id = {t["instance_id"]: t for t in tasks}
    missing = [i for i in DEV_SAMPLE if i not in by_id]
    if missing:
        sys.exit(f"ERROR: dev-sample tasks missing from tasks.jsonl: {missing}")

    chosen: dict[str, dict] = {}
    for iid in DEV_SAMPLE:
        t = by_id[iid]
        chosen[iid] = {"instance_id": iid, "repo": t["repo"], "source": "dev sample"}
        if env_blocked(t):
            chosen[iid]["env_blocked"] = True

    for repo, quota in QUOTA.items():
        have = sum(1 for c in chosen.values() if c["repo"] == repo)
        need = quota - have
        if need <= 0:
            continue
        pool = [
            t
            for t in sorted((t for t in tasks if t["repo"] == repo), key=lambda t: t["instance_id"])
            if t["instance_id"] not in chosen and not env_blocked(t)
        ]
        for t in pick_evenly(pool, need):
            chosen[t["instance_id"]] = {"instance_id": t["instance_id"], "repo": t["repo"], "source": "added at freeze"}

    for iid, entry in chosen.items():
        flags = list(FLAGS.get(iid, []))
        if "env_blocked" in entry:
            flags.append("env_blocked")
        if flags:
            entry["flags"] = sorted(set(flags))
        entry.pop("env_blocked", None)

    counts: dict[str, int] = {}
    for entry in chosen.values():
        counts[entry["repo"]] = counts.get(entry["repo"], 0) + 1

    return {
        "frozen_at": "iteration 9 (2026-10-04), before any training run",
        "purpose": (
            "Never train on these tasks. They measure whether a trained adapter (or an "
            "RFT/GRPO policy) beats the base bundle on tasks the training data excluded."
        ),
        "selection_rule": (
            "Keep the 10 iteration 5-9 dev-sample tasks; fill each repo quota (13 fastapi, "
            "8 rich, 2 requests, 1 httpx = 24) from the non-env-blocked pool sorted by "
            "instance_id at evenly spaced indices. Regenerate with training/freeze_holdout.py."
        ),
        "counts": dict(sorted(counts.items())) | {"total": len(chosen)},
        "environment_note": (
            "env-blocked = test_patch needs inline_snapshot/httpbin (not in the local "
            "wheelhouse; hidden grading is unaffected); harness_blocked = requests_7315 "
            "whose test_patch cannot apply to the shipped snapshot."
        ),
        # Keep the frozen order stable: dev sample first, then additions sorted by id.
        "tasks": [
            chosen[i] for i in sorted(chosen, key=lambda i: (DEV_SAMPLE.index(i) if i in DEV_SAMPLE else len(DEV_SAMPLE), i))
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS, help="tasks.jsonl path")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="hold-out JSON path")
    parser.add_argument("--force", action="store_true", help="overwrite an existing hold-out file")
    parser.add_argument("--check", action="store_true", help="only compare the frozen file with the rule")
    args = parser.parse_args()

    if not args.tasks.exists():
        sys.exit(f"ERROR: tasks file not found: {args.tasks}")
    tasks = load_tasks(args.tasks)
    expected = build_list(tasks)

    if args.check:
        if not args.out.exists():
            sys.exit(f"ERROR: no hold-out file at {args.out} (run without --check to create it)")
        frozen = json.loads(args.out.read_text(encoding="utf-8"))
        got = [t["instance_id"] for t in frozen.get("tasks", [])]
        want = [t["instance_id"] for t in expected["tasks"]]
        if got != want:
            only_got = [i for i in got if i not in want]
            only_want = [i for i in want if i not in got]
            sys.exit(f"DRIFT: frozen={len(got)} expected={len(want)}\n  extra in file: {only_got}\n  missing: {only_want}")
        print(f"OK: {len(got)} hold-out tasks match the selection rule")
        return

    if args.out.exists() and not args.force:
        sys.exit(f"ERROR: {args.out} already exists (frozen list); use --force to overwrite")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(expected, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Wrote {args.out}: {expected['counts']}")
    for t in expected["tasks"]:
        flags = ",".join(t.get("flags", []))
        print(f"  {t['instance_id']:<18} {t['repo']:<18} {t['source']:<16} {flags}")


if __name__ == "__main__":
    main()
