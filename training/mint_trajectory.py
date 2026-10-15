#!/usr/bin/env python3
"""Mint pacing-shaped SFT examples from a returned ATIF-v1.7 trace.

Why this file exists
--------------------
The SFT set (training/export_sft.py, template iter11-sft-v2) teaches only
one-shot gold patches: every assistant turn is a perfect final answer with
zero reads, zero greps and zero verification. The graded agent is scored on
how it *spends* its 20 tool calls, and the swap run's own traces show the
failure shape (late first edits, re-greps, heredoc scratch files, 5/10 tasks
never calling submit_patch). This script converts ONE resolved trace into
per-step prefix examples that teach pacing with the trainer UNCHANGED:

    example k = [system, user, asst_1, user(obs_1), ..., asst_k]

Each example trains exactly one assistant decision given its full history,
which is what the current build_sequence() already masks for (everything
except the last assistant turn is context, labels -100).

Tool observations are encoded as `user`-role turns ("Tool <name> returned:
...") so no chat-template change is needed: the Gemma 4 template already
renders system/user/assistant, while a `tool` role is template-dependent
and unverified here.

Hold-out guard
--------------
The ten swap-run traces are all hold-out tasks (rich_4077 included), so
minting from them would train on the practice pile -- forbidden by the team
plan (section 5, rule 4). This script REFUSES any trace whose task id is in
training/holdout_tasks.json. Real use is: run the helper over TRAINING-pile
tasks, keep the ones that resolve, mint those.

Usage:
    python training/mint_trajectory.py --trace <trace.json> --out training/data/trajectory_prefix.jsonl
    python training/mint_trajectory.py --trace-dir <dir> --out training/data/trajectory_prefix.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HOLDOUT = REPO_ROOT / "training" / "holdout_tasks.json"
DEFAULT_OUT = REPO_ROOT / "training" / "data" / "trajectory_prefix.jsonl"

# Cap observation text per turn: full stdout dumps would blow max_seq_len and
# drown the decision. 2000 chars keeps grep hits / error lines, drops dumps.
OBS_MAX_CHARS = 2000


def load_holdout_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    frozen = json.loads(path.read_text(encoding="utf-8"))
    return {t["instance_id"] for t in frozen["tasks"]}


def trace_task_id(trace: dict, path: Path) -> str | None:
    for key in ("instance_id", "task_id", "id"):
        if isinstance(trace.get(key), str):
            return trace[key]
    # Fall back to the filename: trace_<instance_id>.json
    stem = path.stem
    if stem.startswith("trace_"):
        return stem[len("trace_"):]
    return None


def _obs_text(step: dict) -> str:
    obs = step.get("observation") or {}
    content = obs.get("content", "")
    if not isinstance(content, str):
        content = json.dumps(content, ensure_ascii=False)
    content = content.strip()
    if len(content) > OBS_MAX_CHARS:
        content = content[:OBS_MAX_CHARS] + "\n...[truncated]"
    return content


def _assistant_msg(step: dict) -> dict:
    calls = []
    for tc in step.get("tool_calls") or []:
        name = tc.get("function_name") or tc.get("name") or "unknown"
        args = tc.get("arguments", {})
        if not isinstance(args, dict):
            args = {"value": args}
        calls.append({
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
        })
    msg: dict = {"role": "assistant", "content": step.get("message") or ""}
    if calls:
        msg["tool_calls"] = calls
    return msg


def mint_prefix_examples(trace: dict, system: str, user: str,
                         task_id: str) -> list[dict]:
    """One example per agent turn with a tool call or the submit."""
    agent_steps = [s for s in trace.get("steps", []) if s.get("source") == "agent"]
    # Drop the final no-op turns (no tool calls, e.g. the closing text reply).
    while agent_steps and not agent_steps[-1].get("tool_calls"):
        agent_steps.pop()
    if not agent_steps:
        raise ValueError(f"{task_id}: no agent tool turns in trace")
    last = agent_steps[-1]
    names = [(c.get("function_name") or "") for c in (last.get("tool_calls") or [])]
    if "submit_patch" not in names:
        raise ValueError(f"{task_id}: last tool turn is not submit_patch "
                         f"({names}); only resolved traces are mintable")

    examples = []
    history: list[dict] = []
    for k, step in enumerate(agent_steps, start=1):
        turn = _assistant_msg(step)
        messages = ([{"role": "system", "content": system},
                     {"role": "user", "content": user}]
                    + history + [turn])
        examples.append({
            "id": f"{task_id}::step{k:02d}",
            "repo": trace.get("repo", ""),
            "base_commit": trace.get("base_commit", ""),
            "split": "train",
            "messages": messages,
            "meta": {
                "template": "trajectory-prefix-v1",
                "verified": True,
                "minted_from": task_id,
                "step": k,
                "of_steps": len(agent_steps),
                "tool": (step.get("tool_calls") or [{}])[0].get("function_name", ""),
            },
        })
        obs = _obs_text(step)
        tool_name = (step.get("tool_calls") or [{}])[0].get("function_name", "tool")
        history.append(turn)
        if obs:
            history.append({"role": "user",
                            "content": f"Tool {tool_name} returned:\n{obs}"})
    return examples


def extract_prompt(trace: dict) -> tuple[str, str]:
    """System + user turns straight from the trace (what the harness sent)."""
    system = user = ""
    for s in trace.get("steps", []):
        if s.get("source") == "system" and not system:
            system = s.get("message", "")
        elif s.get("source") == "user" and not user:
            user = s.get("message", "")
        if system and user:
            break
    if not system or not user:
        raise ValueError("trace has no system/user prompt steps")
    return system, user


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", type=Path, default=None)
    ap.add_argument("--trace-dir", type=Path, default=None)
    ap.add_argument("--holdout", type=Path, default=DEFAULT_HOLDOUT)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--allow-holdout", action="store_true",
                    help="mint even for hold-out tasks (never for training; "
                         "debug only, output is marked split=holdout)")
    args = ap.parse_args()
    if bool(args.trace) == bool(args.trace_dir):
        sys.exit("pass exactly one of --trace / --trace-dir")

    paths = [args.trace] if args.trace else sorted(args.trace_dir.glob("trace_*.json"))
    if not paths:
        sys.exit(f"no traces in {args.trace_dir}")
    holdout = load_holdout_ids(args.holdout)

    all_rows: list[str] = []
    for path in paths:
        trace = json.loads(path.read_text(encoding="utf-8"))
        tid = trace_task_id(trace, path) or path.stem
        if tid in holdout and not args.allow_holdout:
            print(f"SKIP {tid}: hold-out task (practice pile is never training data)")
            continue
        try:
            system, user = extract_prompt(trace)
            rows = mint_prefix_examples(trace, system, user, tid)
        except ValueError as exc:
            print(f"SKIP {path.name}: {exc}")
            continue
        split = "holdout" if tid in holdout else "train"
        for row in rows:
            row["split"] = split
        all_rows.extend(json.dumps(r, ensure_ascii=False) for r in rows)
        print(f"minted {len(rows)} prefix examples from {tid} (split={split})")

    if not all_rows:
        print("no examples minted (all traces skipped)")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(all_rows) + "\n", encoding="utf-8")
    print(f"wrote {args.out} ({len(all_rows)} examples)")


if __name__ == "__main__":
    main()
