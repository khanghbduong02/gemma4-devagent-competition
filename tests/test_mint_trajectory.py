"""No-GPU checks for training/mint_trajectory.py.

Run: python tests/test_mint_trajectory.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MOD = ROOT / "training" / "mint_trajectory.py"


def load():
    spec = importlib.util.spec_from_file_location("mint_trajectory", MOD)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fake_trace(task_id: str, resolved: bool = True) -> dict:
    def agent(msg, tool, args, obs):
        return {"source": "agent", "message": msg,
                "tool_calls": [{"function_name": tool, "arguments": args}],
                "observation": {"content": obs}}
    steps = [
        {"source": "system", "message": "SYS"},
        {"source": "user", "message": "USER"},
        agent("let me look", "run_command", {"command": "grep -rn foo ."}, "hit"),
        agent("read it", "read_file", {"path": "a.py"}, "content"),
        agent("fix", "edit_file", {"filepath": "a.py"}, "ok"),
    ]
    if resolved:
        steps.append(agent("done", "submit_patch", {}, "ok"))
    else:
        steps.append(agent("gave up", "run_command", {"command": "true"}, "ok"))
    return {"instance_id": task_id, "steps": steps}


def main() -> None:
    mod = load()
    # Resolved train trace mints one example per tool turn.
    rows = mod.mint_prefix_examples(fake_trace("train_task_1"), "SYS", "USER", "train_task_1")
    assert len(rows) == 4, f"want 4 prefix rows, got {len(rows)}"
    assert all(r["split"] == "train" for r in rows)
    assert [m["role"] for m in rows[0]["messages"]] == ["system", "user", "assistant"]
    assert "tool_calls" in rows[0]["messages"][-1]
    last_tools = [c["function"]["name"] for c in rows[-1]["messages"][-1]["tool_calls"]]
    assert last_tools == ["submit_patch"], last_tools
    # History grows: example 2 carries the first observation as a user turn.
    roles2 = [m["role"] for m in rows[1]["messages"]]
    assert roles2 == ["system", "user", "assistant", "user", "assistant"], roles2
    assert rows[1]["messages"][3]["content"].startswith("Tool run_command returned:")
    # Unresolved traces are refused.
    try:
        mod.mint_prefix_examples(fake_trace("t2", resolved=False), "S", "U", "t2")
    except ValueError:
        pass
    else:
        raise AssertionError("unresolved trace should raise")
    print("test_mint_trajectory: OK")


if __name__ == "__main__":
    sys.exit(main())
