"""Fold guards: happy path appends, tampering refuses, hold-out never leaks.

Copies the real payload (training/data) and mint outputs (.freebuff/sandbox)
into tmp dirs, so the tests never touch the files the dataset publishes.

Run: python tests/test_fold_minted.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_fold():
    spec = importlib.util.spec_from_file_location("fold_minted", ROOT / "training" / "fold_minted.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["fold_minted"] = module
    spec.loader.exec_module(module)
    return module


def stage(tmp: Path) -> dict[str, Path]:
    data = tmp / "data"
    data.mkdir()
    for name in ("sft_holdout.jsonl", "manifest.json"):
        shutil.copy(ROOT / "training" / "data" / name, data / name)
    # Base fixture: the first 105 rows of the live train file (the fold only
    # ever appends, so the prefix is the pre-fold base). Keeps the test green
    # whether or not the live file was already folded.
    live = [l for l in (ROOT / "training" / "data" / "sft_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    (data / "sft_train.jsonl").write_text("\n".join(live[:105]) + "\n", encoding="utf-8")
    mint13 = tmp / "mint_iter13.jsonl"
    mint14 = tmp / "mint_iter14.jsonl"
    shutil.copy(ROOT / ".freebuff" / "sandbox" / "mint_iter13.jsonl", mint13)
    shutil.copy(ROOT / ".freebuff" / "sandbox" / "mint_iter14.jsonl", mint14)
    return {"train": data / "sft_train.jsonl", "holdout": data / "sft_holdout.jsonl",
            "manifest": data / "manifest.json", "mint13": mint13, "mint14": mint14}


def rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    fold = load_fold()
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731

    # 1. happy path: 105 + 55, hold-out bytes untouched, manifest describes mix
    with tempfile.TemporaryDirectory() as td:
        f = stage(Path(td))
        hold_sha = sha(f["holdout"])
        assert fold.main(f["train"], f["holdout"], f["manifest"], [f["mint13"], f["mint14"]]) == 0
        got = rows(f["train"])
        assert len(got) == 160, len(got)
        assert {r["meta"]["template"] for r in got[:105]} == {"iter12-sft-v3"}
        assert {r["meta"]["template"] for r in got[105:]} == {"trajectory-prefix-v1"}
        assert sha(f["holdout"]) == hold_sha, "fold touched the hold-out"
        m = json.loads(f["manifest"].read_text(encoding="utf-8"))
        assert m["template_version"] == "iter14-sft-v4+prefix55", m["template_version"]
        assert m["counts"] == {"train": 160, "holdout": 24, "base_train": 105, "minted": 55}, m["counts"]
    print("PASS happy path: 160 rows, hold-out bytes identical, manifest counts exact")

    # 2. tampered minted template refuses and writes nothing
    with tempfile.TemporaryDirectory() as td:
        f = stage(Path(td))
        before = sha(f["train"])
        bad = [json.loads(l) for l in f["mint13"].read_text(encoding="utf-8").splitlines() if l.strip()]
        bad[0]["meta"]["template"] = "gold"
        f["mint13"].write_text("\n".join(json.dumps(r) for r in bad) + "\n", encoding="utf-8")
        assert fold.main(f["train"], f["holdout"], f["manifest"], [f["mint13"], f["mint14"]]) == 1
        assert sha(f["train"]) == before, "refused fold still wrote"
    print("PASS tampered template refuses, train file untouched")

    # 3. minted row rooted at a hold-out id refuses
    with tempfile.TemporaryDirectory() as td:
        f = stage(Path(td))
        hold_id = rows(f["holdout"])[0]["id"]
        leak = [json.loads(l) for l in f["mint14"].read_text(encoding="utf-8").splitlines() if l.strip()]
        leak[0]["id"] = hold_id + "::step01"
        f["mint14"].write_text("\n".join(json.dumps(r) for r in leak) + "\n", encoding="utf-8")
        assert fold.main(f["train"], f["holdout"], f["manifest"], [f["mint13"], f["mint14"]]) == 1
    print("PASS hold-out-rooted minted id refuses")

    # 4. wrong base size refuses (re-folding an already-folded file)
    with tempfile.TemporaryDirectory() as td:
        f = stage(Path(td))
        assert fold.main(f["train"], f["holdout"], f["manifest"], [f["mint13"], f["mint14"]]) == 0
        assert fold.main(f["train"], f["holdout"], f["manifest"], [f["mint13"], f["mint14"]]) == 1
    print("PASS second fold on folded output refuses (guard is idempotent)")

    print("all 4 fold checks passed")


if __name__ == "__main__":
    main()
