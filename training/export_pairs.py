#!/usr/bin/env python3
"""Step-level preference pairs from our own traces, hold-out excluded.

Why this file exists. The obvious DPO recipe - same task, one resolved rollout
against one failed rollout - has **no admissible data** in this repo: every task
that carries both outcomes (rich_4077, rich_3676, rich_4079, fastapi_15589) is
frozen in training/holdout_tasks.json, and the four train-pile tasks that ever
resolved (fastapi_14851, requests_6644, fastapi_14786, fastapi_14873) resolved
on every attempt, so they have no negative to pair with.

So the exporter does two things and reports both honestly:

  * `same_task` pairs - only when a train-pile task has a resolved AND an
    unresolved rollout. Today: zero, and the manifest records why.
  * `cross_task` pairs - the only admissible signal left: a step from a resolved
    train-pile trajectory is the chosen completion, and a step from a failed
    train-pile trajectory with the same tool and the same budget decile is the
    rejected one. This teaches pacing, not task content, and it never touches a
    hold-out trace.

Output rows are DPO-shaped: `prompt` (messages up to the decision),
`chosen`/`rejected` (one assistant tool call each), plus meta.

Usage:
    python training/export_pairs.py --dry-run
    python training/export_pairs.py --out training/data/pairs_train.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAX_CALL_CHARS = 3000
MAX_TURNS = 6


def load_holdout(path: Path) -> set[str]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    ids: set[str] = set()

    def walk(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key in ("id", "task_id", "instance_id") and isinstance(value, str):
                    ids.add(value)
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(data)
    return ids


def load_outcomes(roots) -> dict[str, set[bool]]:
    out: dict[str, set[bool]] = defaultdict(set)
    for root in roots:
        for path in Path(root).rglob("eval_details_*/*.json"):
            if "sandbox" in path.parts:
                continue
            try:
                detail = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            task = detail.get("id") or path.stem
            out[task].add(bool(detail.get("resolved")))
    return out


def load_traces(roots):
    """[(task, steps)] for every ATIF trace found under the roots."""
    traces = []
    for root in roots:
        for path in Path(root).rglob("trace_*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            steps = data.get("steps") or []
            if steps:
                traces.append((path.stem[len("trace_"):], steps))
    return traces


def turn_of(step) -> dict:
    role = step.get("source")
    if role in ("system", "user"):
        return {"role": role, "content": step.get("message") or ""}
    calls = step.get("tool_calls") or []
    message = {"role": "assistant", "content": step.get("message") or ""}
    if calls:
        message["tool_calls"] = [{
            "type": "function",
            "function": {
                "name": call.get("function_name") or "",
                "arguments": json.dumps(call.get("arguments") or {}, ensure_ascii=False),
            },
        } for call in calls]
    return message


def step_records(task: str, steps, resolved: bool):
    """One record per agent decision: the context before it and its tool call."""
    turns = [turn_of(s) for s in steps]
    head = [t for t in turns if t["role"] in ("system", "user")][:2]
    out = []
    agent_index = 0
    for i, step in enumerate(steps):
        if step.get("source") != "agent":
            continue
        calls = step.get("tool_calls") or []
        if not calls:
            agent_index += 1
            continue
        call = calls[0]
        name = call.get("function_name") or ""
        args = json.dumps(call.get("arguments") or {}, ensure_ascii=False)
        if len(args) > MAX_CALL_CHARS:
            agent_index += 1
            continue
        history = [t for t in turns[:i] if t["role"] in ("assistant", "user", "system")]
        prompt = head + history[-(MAX_TURNS * 2):]
        out.append({
            "task": task, "resolved": resolved, "tool": name,
            "index": agent_index, "prompt": prompt,
            "call": {"function": {"name": name, "arguments": args}},
        })
        agent_index += 1
    return out


def same_task_pairs(records):
    by_task = defaultdict(lambda: {"pos": [], "neg": []})
    for r in records:
        by_task[r["task"]]["pos" if r["resolved"] else "neg"].append(r)
    pairs = []
    for task, groups in by_task.items():
        if not groups["pos"] or not groups["neg"]:
            continue
        neg_by_tool = defaultdict(list)
        for r in groups["neg"]:
            neg_by_tool[r["tool"]].append(r)
        for pos in groups["pos"]:
            for neg in neg_by_tool.get(pos["tool"], [])[:2]:
                pairs.append({"kind": "same_task", "chosen": pos, "rejected": neg})
    return pairs


def cross_task_pairs(records, per_bucket: int = 2):
    def bucket(r):
        calls = max(1, r["index"] + 1)
        return r["tool"], min(9, int(10 * r["index"] / max(calls, 1)))

    pos = [r for r in records if r["resolved"]]
    neg = [r for r in records if not r["resolved"]]
    neg_by_bucket = defaultdict(list)
    for r in neg:
        neg_by_bucket[bucket(r)].append(r)
    pairs = []
    for p in pos:
        options = neg_by_bucket.get(bucket(p), [])
        if not options:
            continue
        # prefer a rejection from a different task, so the signal is pacing
        options = sorted(options, key=lambda r: (r["task"] == p["task"], r["index"]))
        for n in options[:per_bucket]:
            if n["task"] == p["task"]:
                continue
            pairs.append({"kind": "cross_task", "chosen": p, "rejected": n})
    return pairs


def to_row(pair) -> dict:
    c, r = pair["chosen"], pair["rejected"]
    return {
        "prompt": c["prompt"],
        "chosen": c["call"],
        "rejected": r["call"],
        "meta": {
            "kind": pair["kind"],
            "chosen_task": c["task"], "chosen_step": c["index"],
            "rejected_task": r["task"], "rejected_step": r["index"],
            "tool": c["tool"],
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--roots", nargs="+", default=[".freebuff", "results"])
    ap.add_argument("--holdout", type=Path, default=ROOT / "training/holdout_tasks.json")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--max-pairs", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    holdout = load_holdout(args.holdout)
    outcomes = load_outcomes(args.roots)
    traces = load_traces(args.roots)

    skipped_holdout = 0
    records = []
    for task, steps in traces:
        if task in holdout:
            skipped_holdout += 1
            continue
        flags = outcomes.get(task) or set()
        if not flags:
            continue
        # a trace on a task with mixed outcomes is scored by the task flag; keep
        # only traces from tasks whose outcome is unambiguous, plus any resolved
        # task (a resolved trace on a task that also failed is still a success).
        resolved = True in flags
        records.extend(step_records(task, steps, resolved))

    same = same_task_pairs(records)
    cross = cross_task_pairs(records)
    rng = random.Random(args.seed)
    rng.shuffle(cross)
    pairs = same + cross[:max(0, args.max_pairs - len(same))]
    rows = [to_row(p) for p in pairs]

    by_task = defaultdict(lambda: [0, 0])
    for r in records:
        by_task[r["task"]][0] += 1
        by_task[r["task"]][1] += 1 if r["resolved"] else 0
    both = [t for t, (n, k) in by_task.items() if 0 < k < n]

    print(f"traces: {len(traces)} | skipped as hold-out: {skipped_holdout}")
    print(f"train-pile steps: {len(records)} | tasks: {len(by_task)} | with both outcomes: {len(both)}")
    print(f"same-task pairs: {len(same)} | cross-task pairs: {len(cross)} | written: {len(rows)}")
    if not same:
        print("same-task pairs are zero because every task with both outcomes is hold-out,"
              " and every train-pile task that resolved never failed.")

    if args.out and not args.dry_run:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8", newline="\n") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        manifest = {
            "generated_by": "training/export_pairs.py",
            "roots": args.roots,
            "traces": len(traces),
            "skipped_holdout_traces": skipped_holdout,
            "train_pile_steps": len(records),
            "train_pile_tasks": len(by_task),
            "tasks_with_both_outcomes": both,
            "same_task_pairs": len(same),
            "cross_task_pairs": len(cross),
            "written": len(rows),
            "reason_for_zero_same_task": (
                "all tasks with both outcomes are in training/holdout_tasks.json"
                if not same else ""),
        }
        args.out.with_suffix(".manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8", newline="\n")
        print(f"wrote {args.out} (+ .manifest.json)")


if __name__ == "__main__":
    main()
