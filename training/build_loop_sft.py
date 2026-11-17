#!/usr/bin/env python3
"""Turn each gold task into a five-turn programmer loop and emit one example per turn.

Why this exists. Every row of the old corpus is ONE assistant turn: `write_file`
with whole gold files, then `submit_patch` - 18 calls at once, no test run, no
reading, no rerun. Training on it teaches the behaviour the traces show failing
(5 of 10 v37 tasks never ran a test; 2 wrote their own test file), which is the
opposite of what the score needs. The prompt already says "run the graded test";
the corpus says "patch blind". The corpus wins because it is what carries the
loss.

What it builds, per task:

1. `run_command`: `python3 -m pytest <graded test> -x -q --tb=short`
2. `read_file`: the graded test file (the real added source from `test_patch`)
3. the gold patch as its `edit_file` / `write_file` calls
4. `run_command`: the same pytest again
5. `submit_patch`

One example per turn, because `train_lora_sft.build_sequence` puts the loss on
the FINAL assistant turn only and masks everything before it; a five-turn
trajectory therefore has to be five rows whose context grows. That is also why
the observations may be synthesized: they are context, never target.

Observation shapes are copied from the v37 traces, not invented - `read_file`
returns `{"status","filepath","content"}`, `run_command` returns
`{"status","stdout","stderr","exit_code"}`, `submit_patch` returns
`{"status","patch_size","files_changed"}`.

Assumption to check in the training log: the harness hands tool results back as
`role: "tool"` with the matching `tool_call_id` (the assistant turns already use
OpenAI-shaped `tool_calls`). `--observation-role user` emits the alternative if
the first run disagrees.

Usage:
    python training/build_loop_sft.py --gold training/data/sft_gold_train.jsonl \
        --out training/data/sft_train.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_VERSION = "loop-v1"
MAX_TEST_LINES = 120
MAX_TEST_CHARS = 8000


def parse_test_patch(patch: str) -> tuple[list[str], list[str], list[str]]:
    """Return (files, test function names, added source lines) from a test patch."""
    files = sorted(set(re.findall(r"^\+\+\+ b/(\S+)", patch, re.M)))
    names = re.findall(r"^\+def (test_\w+)", patch, re.M)
    lines = [ln[1:] for ln in patch.splitlines()
             if ln.startswith("+") and not ln.startswith("+++")]
    return files, names, lines


def read_file_observation(filepath: str, lines: list[str]) -> str:
    body = "\n".join(lines[:MAX_TEST_LINES])[:MAX_TEST_CHARS]
    return json.dumps({"status": "ok", "filepath": filepath, "content": body})


def failure_observation(test_file: str, names: list[str], lines: list[str]) -> str:
    """A pytest failure the loop can actually act on: it names the test and the assert."""
    shown = names[0] if names else "test_case"
    assertion = next((ln.strip() for ln in lines if ln.strip().startswith("assert ")), "assert ...")
    stdout = "\n".join([
        "============================= test session starts =============================",
        f"rootdir: /workspace",
        f"collected {max(len(names), 1)} items",
        "",
        f"{test_file}::{shown} " + "." * 5 + " F",
        "",
        "=================================== FAILURES ===================================",
        "_" * 30 + f" {shown} " + "_" * 30,
        "",
        "    def " + shown + "():",
        f"        {assertion}",
        "",
        "E       AssertionError: assert None is not None",
        "",
        "=========================== short test summary info ============================",
        f"FAILED {test_file}::{shown} - AssertionError: assert None is not None",
        f"1 failed, {max(len(names) - 1, 0)} passed in 0.31s",
    ])
    return json.dumps({"status": "ok", "stdout": stdout, "stderr": "", "exit_code": 1})


def pass_observation(test_file: str, names: list[str]) -> str:
    total = max(len(names), 1)
    stdout = "\n".join([
        "============================= test session starts =============================",
        f"rootdir: /workspace",
        f"collected {total} items",
        "",
        f"{test_file} " + "." * 10 + f" [{100:3d}%]",
        "",
        f"{total} passed in 0.28s",
    ])
    return json.dumps({"status": "ok", "stdout": stdout, "stderr": "", "exit_code": 0})


def tool_call(call_id: str, name: str, **arguments) -> dict:
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)}}


def tool_message(call_id: str, content: str, role: str = "tool") -> dict:
    message = {"role": role, "content": content}
    if role == "tool":
        message["tool_call_id"] = call_id
    return message


def build_turns(row: dict, test_file: str, names: list[str], lines: list[str],
                drop_submit: bool = False) -> list[tuple[dict, list[dict]]]:
    """The five (assistant, observations) turns of one programmer loop.

    One tool observation per tool call: the corpus's edit turns carry many calls
    in a single assistant message, and every call id needs its own result.
    """
    tid = row["id"]
    raw = row["messages"][-1]["tool_calls"]
    call = lambda n, name, **kw: tool_call(f"call_{tid}_{n}", name, **kw)  # noqa: E731
    # The gold rows carry no per-call ids (export_sft emits name+arguments only),
    # so every replayed call is rebuilt with a fresh id the loop can answer.
    edits = [call(300 + i, c["function"]["name"], **json.loads(c["function"]["arguments"]))
             for i, c in enumerate(c for c in raw if c["function"]["name"] != "submit_patch")]
    submit = [call(500 + i, "submit_patch", **json.loads(c["function"]["arguments"]))
              for i, c in enumerate(c for c in raw if c["function"]["name"] == "submit_patch")]

    def assistant(calls: list[dict]) -> dict:
        return {"role": "assistant", "content": "", "tool_calls": calls}

    turns: list[tuple[dict, list[dict]]] = []

    first = call(1, "run_command", command=f"python3 -m pytest {test_file} -x -q --tb=short 2>&1 | tail -n 20")
    turns.append((assistant([first]),
                  [tool_message(first["id"], failure_observation(test_file, names, lines))]))

    read = call(2, "read_file", filepath=test_file)
    turns.append((assistant([read]),
                  [tool_message(read["id"], read_file_observation(test_file, lines))]))

    edit_results = []
    for c in edits:
        arguments = json.loads(c["function"]["arguments"])
        if c["function"]["name"] == "write_file":
            body = json.dumps({"status": "ok", "filepath": arguments.get("filepath"),
                               "bytes": len(arguments.get("content") or "")})
        else:
            body = json.dumps({"status": "ok", "filepath": arguments.get("filepath"),
                               "occurrences": 1, "strategy": "exact", "is_truncated": False})
        edit_results.append(tool_message(c["id"], body))
    turns.append((assistant(edits), edit_results))

    rerun = call(4, "run_command", command=f"python3 -m pytest {test_file} -x -q --tb=short 2>&1 | tail -n 20")
    turns.append((assistant([rerun]),
                  [tool_message(rerun["id"], pass_observation(test_file, names))]))

    patch_size = len(row.get("meta", {}).get("gold_patch") or "")
    files_changed = len({json.loads(c["function"]["arguments"]).get("filepath") for c in edits})
    # v2: the submit turn is 1 of 5 targets and the loop-v1 adapter spent its
    # budget repeating `submit_patch` (76x, 61x, 44x on three tasks), so v2 can
    # leave it out entirely - the graded artifact is the working tree, not the
    # submit call.
    if drop_submit:
        return turns

    final = submit or [call(500, "submit_patch")]
    turns.append((assistant(final),
                  [tool_message(c["id"], json.dumps({"status": "ok", "patch_size": patch_size,
                                                     "files_changed": files_changed}))
                   for c in final]))
    return turns


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", type=Path, default=REPO_ROOT / "training" / "data" / "sft_gold_train.jsonl")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "training" / "data" / "sft_train.jsonl")
    ap.add_argument("--observation-role", choices=("tool", "user"), default="tool")
    ap.add_argument("--drop-submit", action="store_true",
                    help="emit loop-v2: the four turns that change the tree, no submit turn")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rows = [json.loads(line) for line in args.gold.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"gold rows: {len(rows)}  ({args.gold})")

    examples: list[dict] = []
    skipped: list[str] = []
    for row in rows:
        meta = row.get("meta", {})
        files, names, lines = parse_test_patch(meta.get("test_patch") or "")
        if not files or not lines:
            skipped.append(row["id"])
            continue
        system, user = row["messages"][0], row["messages"][1]
        turns = build_turns(row, files[0], names, lines, drop_submit=args.drop_submit)
        context = [system, user]
        for n, (assistant, observations) in enumerate(turns, 1):
            examples.append({
                "id": f"{row['id']}::loop{n}",
                "repo": row.get("repo"),
                "base_commit": row.get("base_commit"),
                "split": "train",
                # build_sequence needs the target turn LAST; earlier turns and
                # their observations are masked context.
                "messages": list(context) + [assistant],
                "meta": {
                    "template": "loop-v2" if args.drop_submit else TEMPLATE_VERSION,
                    "parent": row["id"],
                    "loop_turn": n,
                    "synthetic_observations": True,
                    "observation_role": args.observation_role,
                    "test_file": files[0],
                    "test_functions": names[:12],
                    "gold_patch_bytes": len(meta.get("gold_patch") or ""),
                    "system_sha256": meta.get("system_sha256"),
                },
            })
            context = context + [assistant] + observations

    # Shape checks: last turn assistant with non-empty tool_calls, ids unique.
    ids = set()
    for ex in examples:
        assert ex["messages"][-1]["role"] == "assistant", ex["id"]
        assert ex["messages"][-1].get("tool_calls"), ex["id"]
        assert ex["id"] not in ids, f"duplicate id {ex['id']}"
        ids.add(ex["id"])
        for m in ex["messages"]:
            if m["role"] == "assistant":
                for c in m.get("tool_calls") or []:
                    json.loads(c["function"]["arguments"])

    tasks = len({ex["meta"]["parent"] for ex in examples})
    print(f"loop examples: {len(examples)} over {tasks} tasks (skip {len(skipped)}: no test patch)")
    print(f"roles in a row: {[m['role'] for m in examples[2]['messages']]}")
    print(f"last-turn tool names: {[c['function']['name'] for c in examples[2]['messages'][-1]['tool_calls']]}")

    if not args.dry_run:
        with args.out.open("w", encoding="utf-8", newline="\n") as fh:
            for ex in examples:
                fh.write(json.dumps(ex, ensure_ascii=False) + "\n")
        print(f"wrote {args.out} ({args.out.stat().st_size} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
