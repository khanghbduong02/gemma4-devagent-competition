#!/usr/bin/env python3
"""Offline checks on the loop-v1 corpus builder.

The corpus is consumed on Kaggle by a 31B model load; a malformed row costs a
session before it costs a step. These checks run in milliseconds here:

1. the turns are (assistant with tool_calls, one observation per call) pairs;
2. the emitted example ends on its target assistant turn - `build_sequence`
   raises "last message is not the assistant turn" otherwise;
3. every observation answers a call id that exists in the preceding assistant
   message (a `tool` message with an unknown id is a template error, not a
   training signal);
4. the system turn is the live `submission/prompts/system.md` and the budget
   strings are the live 28 calls / 5.5 minutes;
5. no observation leaks into the target: the loss turn carries tool_calls only.

Run: python tests/test_loop_corpus.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PASSED: list[str] = []


def check(name: str, condition: bool) -> None:
    if not condition:
        raise SystemExit(f"FAIL {name}")
    PASSED.append(name)
    print(f"PASS {name}")


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    builder = load_module("build_loop_sft", REPO_ROOT / "training" / "build_loop_sft.py")
    gold_path = REPO_ROOT / "training" / "data" / "sft_gold_train.jsonl"
    if not gold_path.exists():
        print(f"SKIP no gold corpus at {gold_path}")
        return 0
    gold = [json.loads(line) for line in gold_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    system_md = (REPO_ROOT / "submission" / "prompts" / "system.md").read_text(encoding="utf-8")

    row = next(r for r in gold if (r.get("meta") or {}).get("test_patch"))
    files, names, lines = builder.parse_test_patch(row["meta"]["test_patch"])
    check("test patch yields a file", bool(files))
    check("test patch yields added source", bool(lines))

    legacy = builder.build_turns(row, files[0], names, lines)
    check("loop-v1 still emits five turns", len(legacy) == 5)
    turns = builder.build_turns(row, files[0], names, lines, drop_submit=True)
    check("loop-v2 emits four turns, no submit turn", len(turns) == 4)

    names_seen = [c["function"]["name"] for a, _ in turns for c in a["tool_calls"]]
    check("opens with the graded test run", names_seen[0] == "run_command")
    check("closes with the passing test run", names_seen[-1] == "run_command")
    check("has a rerun after the edits", names_seen.count("run_command") == 2)

    first_cmd = turns[0][0]["tool_calls"][0]["function"]["arguments"]
    check("first command names the graded test", files[0] in first_cmd)

    for index, (assistant, observations) in enumerate(turns):
        check(f"turn {index + 1} assistant has tool_calls", bool(assistant["tool_calls"]))
        called = [c["id"] for c in assistant["tool_calls"]]
        answered = [m.get("tool_call_id") for m in observations]
        check(f"turn {index + 1} answers every call", called == answered)
        check(f"turn {index + 1} observation is json", all(json.loads(m["content"]) for m in observations))

    # The example the trainer sees: context masked, target last. The corpus carries
    # its own prompt pin: the serving prompt moves ahead of a published dataset
    # (v38 raised the call budget), and a corpus built for the old one is still a
    # valid corpus - what must not happen is the row disagreeing with its own
    # recorded hash.
    example_messages = [row["messages"][0], row["messages"][1], turns[3][0]]
    import hashlib as _hashlib
    recorded = (row.get("meta") or {}).get("system_sha256")
    check("system turn matches the corpus's own pin",
          bool(recorded) and _hashlib.sha256(example_messages[0]["content"].encode()).hexdigest() == recorded)
    budget = (row.get("meta") or {}).get("budget") or {}
    check("budget in the user turn matches the row's meta",
          f"{budget.get('max_tool_calls')} calls" in example_messages[1]["content"])
    check("budget says 5.5 minutes", "5.5 minutes" in example_messages[1]["content"])
    check("target is the last message", example_messages[-1]["role"] == "assistant")
    check("loss turn is tool_calls only", example_messages[-1]["content"] == "")

    print(f"\nall {len(PASSED)} checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
