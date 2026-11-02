"""No-GPU checks for training/mint_trajectory.py.

Run: python tests/test_mint_trajectory.py
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
import tempfile
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MOD = ROOT / "training" / "mint_trajectory.py"
EVAL_CELL = ROOT / "notebooks" / "cells" / "eval_phase1.py"
HOLDOUT = ROOT / "training" / "holdout_tasks.json"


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
    # Resolution gate: only a resolved eval_details checkpoint passes.
    with tempfile.TemporaryDirectory() as tmp:
        details = Path(tmp)
        (details / "good.json").write_text(json.dumps({"resolved": True}), encoding="utf-8")
        (details / "bad.json").write_text(json.dumps({"resolved": False, "exit_code": 2}), encoding="utf-8")
        (details / "broken.json").write_text("not json", encoding="utf-8")
        assert mod.eval_is_resolved(details, "good") is True
        assert mod.eval_is_resolved(details, "bad") is False
        assert mod.eval_is_resolved(details, "missing") is False
        assert mod.eval_is_resolved(details, "broken") is False
        # Provenance: traces carry no repo/base_commit; eval_details fills repo.
        (details / "prov.json").write_text(
            json.dumps({"resolved": True, "repo": "fastapi/fastapi",
                        "patch": "diff --git a/x b/x"}), encoding="utf-8")
        repo, commit = mod.resolve_task_meta({"steps": []}, "prov", details, None)
        assert repo == "fastapi/fastapi", repo
        assert mod.eval_detail_has_patch(details, "prov") is True
        assert mod.eval_detail_has_patch(details, "good") is False
        assert mod.eval_detail_has_patch(details, "missing") is False
        # Minted rows carry the resolved provenance, not empty strings.
        t = fake_trace("prov")
        prows = mod.mint_prefix_examples(t, "SYS", "USER", "prov", repo, "abc123")
        assert all(r["repo"] == "fastapi/fastapi" for r in prows)
        assert all(r["base_commit"] == "abc123" for r in prows)
    # The cell's HOLDOUT_IDS mirror must equal training/holdout_tasks.json.
    frozen = {t["instance_id"] for t in json.loads(HOLDOUT.read_text(encoding="utf-8"))["tasks"]}
    cell_src = EVAL_CELL.read_text(encoding="utf-8")
    m = re.search(r"HOLDOUT_IDS = frozenset\(\[(.*?)\]\)", cell_src, re.S)
    assert m, "HOLDOUT_IDS block missing from eval cell"
    mirrored = set(re.findall(r"'([a-z0-9_]+)'", m.group(1)))
    assert mirrored == frozen, f"cell mirror drifted: extra={mirrored - frozen} missing={frozen - mirrored}"
    # pick_tasks (exec'd from the shipped cell source): exclude drops the
    # always-include head and the fill; empty exclude keeps old behavior.
    fn_src = re.search(r"def pick_tasks\(.*?return chosen\[:n\]", cell_src, re.S).group(0)
    ns = {"defaultdict": defaultdict, "zip_longest": zip_longest,
          "ENV_BLOCKED": ["inline_snapshot", "httpbin"]}
    exec(compile(fn_src, str(EVAL_CELL), "exec"), ns)
    pick = ns["pick_tasks"]

    class T:
        def __init__(self, iid, repo, tp=""):
            self.instance_id, self.repo, self.test_patch = iid, repo, tp
    tasks = [T("h1", "r/a"), T("t1", "r/a"), T("t2", "r/b"), T("t3", "r/b")]
    got = pick(tasks, 3, ["h1"], frozenset({"h1"}))
    assert [t.instance_id for t in got] == ["t1", "t2", "t3"], [t.instance_id for t in got]
    got = pick(tasks, 2, ["h1"])
    assert [t.instance_id for t in got] == ["h1", "t1"], [t.instance_id for t in got]

    # The next adapter A/B must use a frozen hold-out sample; it must never
    # collect trajectories from the evaluation tasks.
    candidate = EVAL_CELL.read_text(encoding="utf-8")
    # A tag must be set so checkpoints cannot be reused silently. Do not pin a
    # literal: every run is expected to move it (v28-pace -> v29-think -> ...).
    m_tag = re.search(r"^RUN_TAG = '([^']+)'", candidate, re.M)
    assert m_tag, "RUN_TAG assignment missing from eval cell"
    m = re.search(r"HOLDOUT_SAMPLE = \[(.*?)\]", candidate, re.S)
    assert m, "HOLDOUT_SAMPLE block missing from eval cell"
    sample = re.findall(r"'([a-z0-9_]+)'", m.group(1))
    assert len(sample) == 10 and len(set(sample)) == 10, sample
    assert set(sample) <= frozen, f"evaluation tasks outside frozen holdout: {set(sample) - frozen}"
    assert "SAMPLE_TASKS = [task_by_id[iid] for iid in HOLDOUT_SAMPLE]" in candidate
    assert "TRAIN_ONLY = True" not in candidate

    # Exercise the exact helper against both the source expression and the
    # captured-stdout writer shape observed in the returned Kaggle session.
    import ast
    helper_src = candidate[
        candidate.index("def patch_src_layout_shadowing("):
        candidate.index("\n\npatch_src_layout_shadowing(")
    ]
    helper_ns = {}
    exec(compile("import re\nfrom pathlib import Path\n" + helper_src,
                 str(EVAL_CELL), "exec"), helper_ns)
    writer_sources = [
        'def execute_fast_path():\n'
        '    target.write_text("\\n".join(paths_to_add) + "\\n")\n',
        'def execute_fast_path():\n'
        '    dst.write_text(cat_res.stdout, encoding="utf-8")\n',
    ]
    with tempfile.TemporaryDirectory() as tmp:
        for index, writer_source in enumerate(writer_sources):
            writer = Path(tmp) / f"setup_{index}.py"
            writer.write_text(writer_source, encoding="utf-8")
            report = helper_ns["patch_src_layout_shadowing"](
                search_roots=[writer.parent], verbose=False
            )
            patched = writer.read_text(encoding="utf-8")
            assert report[0].startswith("PATCHED"), report
            ast.parse(patched)
            assert "_swegemma_src_fix" in patched and "sys.path.insert" in patched
            assert r"insert({_i}, {_p!r})\n" in patched
            assert helper_ns["patch_src_layout_shadowing"](
                search_roots=[writer.parent], verbose=False
            )[0].startswith("already patched")
            writer.unlink()
    print("test_mint_trajectory: OK")


if __name__ == "__main__":
    sys.exit(main())
