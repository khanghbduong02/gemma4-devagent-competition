"""Fold minted trajectory-prefix rows into the SFT training set.

Explicit export step (approved 2026-10-20): the mint gate proved the loop on
real data (iter13: 21 rows from fastapi_14851; iter14: 34 rows from
fastapi_14873/fastapi_14786), and the 55 prefix rows now join the 105-row
export_sft.py base (template iter12-sft-v3) as the next training set.

Reads training/data/sft_train.jsonl plus .freebuff/sandbox/mint_iter*.jsonl,
validates every minted row, and writes back training/data/sft_train.jsonl
(base lines byte-identical first, minted appended). sft_holdout.jsonl is never
touched; manifest.json is rewritten to describe the mix.

Refuses (nonzero exit, writes nothing) if the base is not exactly the 105-row
iter12-sft-v3 set, any minted row fails schema/verified/split checks, any id
collides, any minted base task is a hold-out id, or the minted system turn
differs from the base set's.

Run: D:/anaconda3/python.exe training/fold_minted.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "training" / "data"
BASE_TRAIN = DATA / "sft_train.jsonl"
HOLDOUT = DATA / "sft_holdout.jsonl"
MANIFEST = DATA / "manifest.json"
MINTED_FILES = [
    ROOT / ".freebuff" / "sandbox" / "mint_iter13.jsonl",
    ROOT / ".freebuff" / "sandbox" / "mint_iter14.jsonl",
]

EXPECTED_BASE_ROWS = 105
EXPECTED_BASE_TEMPLATE = "iter12-sft-v3"
NEW_TEMPLATE = "iter14-sft-v4+prefix55"
EXPECTED_KEYS = {"id", "repo", "base_commit", "split", "messages", "meta"}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    # Bytes on disk, not text-normalized: CRLF/LF must not hide a change.
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fail(reason: str) -> int:
    print(f"REFUSED: {reason}")
    return 1


def main(base_train: Path = BASE_TRAIN, holdout: Path = HOLDOUT,
           manifest_path: Path = MANIFEST, minted_files: list[Path] = MINTED_FILES) -> int:
    base_bytes_sha = sha256_file(base_train)
    base_text = base_train.read_text(encoding="utf-8")
    base_lines = [l for l in base_text.splitlines() if l.strip()]
    base = [json.loads(l) for l in base_lines]
    if len(base) != EXPECTED_BASE_ROWS:
        return fail(f"base has {len(base)} rows, expected {EXPECTED_BASE_ROWS}")
    base_templates = {r["meta"].get("template") for r in base}
    if base_templates != {EXPECTED_BASE_TEMPLATE}:
        return fail(f"base templates {sorted(base_templates)} != [{EXPECTED_BASE_TEMPLATE}]")
    base_ids = {r["id"] for r in base}
    base_system = base[0]["messages"][0]["content"]

    hold = [json.loads(l) for l in holdout.read_text(encoding="utf-8").splitlines() if l.strip()]
    holdout_ids = {r["id"] for r in hold}

    minted_raw: list[str] = []
    minted: list[dict] = []
    for path in minted_files:
        if not path.exists():
            return fail(f"minted file missing: {path}")
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            minted_raw.append(line)
            try:
                row = json.loads(line)
            except ValueError as exc:
                return fail(f"{path.name}:{lineno} bad JSON: {exc}")
            minted.append(row)
    if not minted:
        return fail("no minted rows found")

    seen: set[str] = set()
    for row in minted:
        if set(row.keys()) != EXPECTED_KEYS:
            return fail(f"{row.get('id')}: keys {sorted(row.keys())} != six-key schema")
        meta = row["meta"]
        if meta.get("template") != "trajectory-prefix-v1":
            return fail(f"{row['id']}: template {meta.get('template')!r}")
        if meta.get("verified") is not True:
            return fail(f"{row['id']}: verified is not True")
        if row.get("split") != "train":
            return fail(f"{row['id']}: split {row.get('split')!r}")
        iid = row["id"]
        if iid in seen:
            return fail(f"duplicate minted id: {iid}")
        seen.add(iid)
        if iid in base_ids:
            return fail(f"minted id collides with base: {iid}")
        root_id = iid.split("::")[0]
        if root_id in holdout_ids:
            return fail(f"minted base task is a hold-out id: {root_id}")
        if not (row.get("repo") or "").strip():
            return fail(f"{iid}: empty repo (traces carry none; resolve via eval_details/tasks)")
        if not (row.get("base_commit") or "").strip():
            return fail(f"{iid}: empty base_commit (traces carry none; resolve via tasks.jsonl)")
        roles = [m.get("role") for m in row["messages"]]
        if roles[:2] != ["system", "user"] or "assistant" not in roles:
            return fail(f"{iid}: bad message roles {roles}")
        if row["messages"][0]["content"] != base_system:
            return fail(f"{iid}: system turn differs from base set's")

    new_train_text = base_text if base_text.endswith("\n") else base_text + "\n"
    new_train_text += "\n".join(minted_raw) + "\n"
    base_train.write_text(new_train_text, encoding="utf-8")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["generated_by"] = "training/fold_minted.py"
    manifest["template_version"] = NEW_TEMPLATE
    manifest["inputs"] = {
        "base_sft_train": "training/data/sft_train.jsonl pre-fold (105 rows, iter12-sft-v3)",
        "base_sft_train_sha256": base_bytes_sha,
        "minted": [str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p) for p in minted_files],
        "minted_sha256": [sha256_file(p) for p in MINTED_FILES],
        "holdout_sha256": sha256_file(holdout),
    }
    manifest["counts"] = {"train": len(base) + len(minted), "holdout": len(hold),
                          "base_train": len(base), "minted": len(minted)}
    manifest["prefix_notes"] = (
        "55 trajectory-prefix-v1 rows (verified:true, split=train) minted by "
        "training/mint_trajectory.py from resolved training-pile traces: 21 from "
        "fastapi_14851 (iter13), 34 from fastapi_14873 + fastapi_14786 (iter14). "
        "Row ids are namespaced '<task>::stepNN' (3->43 growing prefixes); the "
        "assistant turn is the agent's real step (content + one tool call), not a "
        "gold replay. Base 105 lines are byte-identical to the iter12-sft-v3 "
        "export; per-row meta.template keeps the two sources distinguishable. "
        "The resume-gate data_id majority template stays iter12-sft-v3 (105/160) "
        "while bytes and count change, so checkpoints from earlier data are "
        "refused and quarantined instead of resumed."
    )
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"folded {len(minted)} minted rows onto {len(base)} base rows")
    print(f"train={len(base) + len(minted)} holdout={len(hold)} "
          f"holdout_sha={sha256_file(holdout)[:12]}...")
    print(f"new sft_train.jsonl sha256={sha256_file(base_train)[:12]}... template={NEW_TEMPLATE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
