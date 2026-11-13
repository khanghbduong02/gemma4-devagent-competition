"""Reward-weighted SFT corpus from scored rollouts.

The objective the RL class calls for: R = 1 when the hidden tests pass, and a
step discount G = gamma ** (calls - shortest_successful_calls) so that among two
solutions the shorter one carries more weight. Unresolved rollouts are dropped,
not down-weighted: a failed trajectory teaches the failure mode.

Sources, both produced by the serving notebook:
  <results>/eval_details_<tag>/*.json   id, resolved, tool_calls, patch
  <results>/results/traces/trace_*.json ATIF-v1.7 steps (system, user, agent)

Output rows match training/data/sft_train.jsonl exactly - id, repo, base_commit,
split, messages (system / user / assistant-with-tool_calls), meta - plus a
`weight` key the trainer can read once a weighted sampler exists.

Usage:
  python training/export_outcome_sft.py --results D:/Downloads/results --gamma 0.7 --dry-run
  python training/export_outcome_sft.py --results D:/Downloads/results --out training/data/sft_outcome.jsonl
"""
import argparse
import json
from pathlib import Path

MIN_EXAMPLES = 30
MIN_TASKS = 8


def load_details(results):
    out = []
    for path in sorted(Path(results).glob("eval_details_*/*.json")):
        try:
            detail = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"skip {path}: {exc}")
            continue
        if detail.get("id"):
            out.append(detail)
    return out


def load_traces(results):
    traces = {}
    for path in sorted(Path(results).rglob("trace_*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        steps = data.get("steps") or []
        if not steps:
            continue
        task_id = path.stem[len("trace_"):]
        traces[task_id] = steps
    return traces


def step_rows(task_id, steps, repo, base_commit, weight, calls):
    """One row per agent step, in the schema sft_train.jsonl already uses."""
    system = next((s["message"] for s in steps if s.get("source") == "system"), "")
    user = next((s["message"] for s in steps if s.get("source") == "user"), "")
    rows = []
    agent_steps = [s for s in steps if s.get("source") == "agent" and (s.get("tool_calls") or s.get("message"))]
    for index, step in enumerate(agent_steps, start=1):
        tool_calls = []
        for call in step.get("tool_calls") or []:
            tool_calls.append({
                "function": {
                    "name": call.get("function_name", ""),
                    "arguments": json.dumps(call.get("arguments") or {}, ensure_ascii=False),
                }
            })
        rows.append({
            "id": f"{task_id}:step{index}",
            "repo": repo,
            "base_commit": base_commit,
            "split": "train",
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
                {"role": "assistant", "content": step.get("message") or "", "tool_calls": tool_calls},
            ],
            "meta": {
                "task": task_id,
                "step": index,
                "of_steps": len(agent_steps),
                "resolved": True,
                "tool_calls": calls,
                "return": weight,
                "source": "outcome-weighted",
            },
            "weight": weight,
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="folder holding eval_details_*/ and results/traces/")
    ap.add_argument("--gamma", type=float, default=0.7)
    ap.add_argument("--out", help="write the weighted corpus here; omit for a census only")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    assert 0.0 < args.gamma <= 1.0, "gamma is a per-call discount in (0, 1]"

    details = load_details(args.results)
    traces = load_traces(args.results)
    resolved = [d for d in details if d.get("resolved") and (d.get("patch") or "").strip()]
    usable = [d for d in resolved if d["id"] in traces]
    print(f"rollouts read: {len(details)} | resolved with a patch: {len(resolved)} | with a trace: {len(usable)}")
    if not usable:
        print("no usable successes - nothing to weight")
        return 1

    calls = {d["id"]: int(d.get("tool_calls") or 0) for d in usable}
    shortest = min(calls.values())
    weights = {task: args.gamma ** (n - shortest) for task, n in calls.items()}
    for task in sorted(calls):
        print(f"  {task:15s} calls={calls[task]:3d} weight={weights[task]:.4f}")

    rows = []
    for detail in usable:
        task = detail["id"]
        rows.extend(step_rows(
            task, traces[task], detail.get("repo", ""), detail.get("base_commit", ""),
            weights[task], calls[task],
        ))
    tasks = len({r["meta"]["task"] for r in rows})
    print(f"corpus: {len(rows)} step rows over {tasks} task(s); calls {shortest}-{max(calls.values())}; "
          f"gamma {args.gamma}; weight {min(weights.values()):.4f}-{max(weights.values()):.4f}")
    below = len(rows) < MIN_EXAMPLES or tasks < MIN_TASKS
    print(f"threshold: {'BELOW' if below else 'MET'} - need >={MIN_EXAMPLES} rows over >={MIN_TASKS} tasks "
          f"before a training run is worth a submission")
    if args.out and not args.dry_run:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"wrote {out} ({out.stat().st_size:,} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
