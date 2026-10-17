"""Chunked curriculum examples for oversize gold patches (--chunk-oversize).

Run: python tests/test_export_chunk.py
"""
from __future__ import annotations

import io
import json
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training"))

from export_sft import (  # noqa: E402
    TEMPLATE_VERSION,
    export_task,
    parse_gold_patch,
    pick_chunk_block,
    serialize_block,
)

A_PY = "line1\nold_a\nline3\n"
B_PY = "x\nold_b\n"

PATCH = """--- a/pkg/a.py
+++ b/pkg/a.py
@@ -1,3 +1,3 @@
 line1
-old_a
+new_a
 line3
--- a/pkg/b.py
+++ b/pkg/b.py
@@ -1,2 +1,2 @@
 x
-old_b
+new_b
"""

NEW_ONLY_PATCH = """--- a/pkg/c.py
+++ b/pkg/c.py
@@ -0,0 +1,%d @@
%s""" % (0, "")


def make_snapshot(tmp: Path, iid: str) -> Path:
    snap_dir = tmp / "snapshots"
    snap_dir.mkdir()
    tgz = snap_dir / f"{iid}.tgz"
    with tarfile.open(tgz, "w:gz") as tf:
        for name, text in (("./pkg/a.py", A_PY), ("./pkg/b.py", B_PY)):
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return snap_dir


def make_task(iid: str, patch: str) -> dict:
    return {
        "instance_id": iid,
        "repo": "org/pkg",
        "base_commit": "abc123",
        "problem_statement": "Fix the thing.",
        "hints_text": "",
        "patch": patch,
        "test_patch": "",
    }


def run_case(iid: str, patch: str, cap: int, **kw):
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        snap_dir = make_snapshot(tmp, iid)
        return export_task(
            task=make_task(iid, patch),
            snapshots_dir=snap_dir,
            system_md="system {problem_description}",
            budget={},
            graph_ok=False,
            max_patch_chars=cap,
            include_layout=False,
            split="train",
            **kw,
        )


def main() -> None:
    assert TEMPLATE_VERSION == "iter12-sft-v3", TEMPLATE_VERSION
    cap = len(PATCH) - 10  # whole patch oversize, each single file fits
    assert len(PATCH) > cap

    # 1. default behaviour unchanged: oversize still skips
    res = run_case("t1", PATCH, cap)
    assert res["example"] is None and "too large" in res["reason"], res["reason"]
    print("PASS default: oversize patch still skips")

    # 2. chunked: largest-file partial, verified replay
    res = run_case("t2", PATCH, cap, chunk_oversize=True)
    ex = res["example"]
    assert ex is not None, res["reason"]
    partial = ex["meta"]["partial"]
    assert partial["mode"] == "largest-file", partial
    assert partial["file"] == "pkg/a.py", partial  # a.py block is bigger
    assert partial["files_total"] == 2, partial
    assert partial["patch_chars_total"] == len(PATCH), partial
    assert ex["meta"]["verified"] is True
    assert len(ex["meta"]["files"]) == 1
    assert ex["meta"]["gold_patch_chars"] <= cap
    calls = ex["messages"][-1]["tool_calls"]
    assert calls[-1]["function"]["name"] == "submit_patch"
    assert any(c["function"]["name"] == "edit_file" for c in calls)
    print("PASS chunked: largest-file partial emitted and verified")

    # 3. new-file-only oversize: never chunked (would teach a truncated file)
    big_new = "--- a/pkg/c.py\n+++ b/pkg/c.py\n@@ -0,0 +1,3 @@\n+one\n+two\n+three\n"
    res = run_case("t3", big_new, len(big_new) - 1, chunk_oversize=True)
    assert res["example"] is None and "even chunked" in res["reason"], res["reason"]
    print("PASS new-file-only oversize stays skipped")

    # 4. no single file fits: still skipped
    res = run_case("t4", PATCH, 20, chunk_oversize=True)
    assert res["example"] is None and "even chunked" in res["reason"], res["reason"]
    print("PASS oversize-even-chunked stays skipped")

    # 5. serialize round-trips through the parser
    for block in parse_gold_patch(PATCH):
        back = parse_gold_patch(serialize_block(block))
        assert len(back) == 1 and back[0]["new_path"] == block["new_path"]
    picked = pick_chunk_block(parse_gold_patch(PATCH), cap)
    assert picked is not None and picked[0]["new_path"] == "pkg/a.py"
    assert pick_chunk_block(parse_gold_patch(big_new), 10**9) is None
    print("PASS serialize/pick helpers round-trip")

    print("all 5 chunk checks passed")


if __name__ == "__main__":
    main()
