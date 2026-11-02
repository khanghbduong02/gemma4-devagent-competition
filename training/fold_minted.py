"""Fold minted trajectory-prefix rows into the SFT training set.

Explicit fold step: the current base is the 160-row iter14-sft-v4+prefix55
set; this update appends the verified candidate-v23 requests_6644 trace.
Later collections may append other verified, resolved training-pile traces
through the same guards.

Reads training/data/sft_train.jsonl plus the configured minted trace files,
validates every minted row, and writes back training/data/sft_train.jsonl
(base lines byte-identical first, minted appended). sft_holdout.jsonl is never
touched; manifest.json is rewritten to describe the mix.

Refuses (nonzero exit, writes nothing) if the base count/template differs from
its configured guard, any minted row fails schema/verified/split checks, any id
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
    ROOT / ".freebuff" / "sandbox" / "mint_candidate-v23.jsonl",
]

EXPECTED_BASE_ROWS = 160
EXPECTED_BASE_TEMPLATE = "iter14-sft-v4+prefix55"
NEW_TEMPLATE = "iter15-sft-v5+prefix21"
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
    current_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    already_folded = current_manifest.get("template_version") == NEW_TEMPLATE
    expected_rows = EXPECTED_BASE_ROWS + (21 if already_folded else 0)
    if len(base) != expected_rows:
        return fail(f"base has {len(base)} rows, expected {expected_rows}")
    if not already_folded and current_manifest.get("template_version") != EXPECTED_BASE_TEMPLATE:
        return fail(
            f"manifest template {current_manifest.get('template_version')!r} "
            f"!= {EXPECTED_BASE_TEMPLATE!r}"
        )
    template_counts = {}
    for row in base:
        template = row["meta"].get("template")
        template_counts[template] = template_counts.get(template, 0) + 1
    expected_counts = ({"iter12-sft-v3": 105, "trajectory-prefix-v1": 76}
                       if already_folded else
                       {"iter12-sft-v3": 105, "trajectory-prefix-v1": 55})
    if template_counts != expected_counts:
        return fail(f"base template counts {template_counts} != {expected_counts}")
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
    if already_folded:
        new_minted_ids = {r.get("id") for r in minted}
        if new_minted_ids.issubset(base_ids):
            print(f"already folded {len(minted)} rows; no changes")
            return 0
        return fail("base is already folded but minted rows are not an exact replay")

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

    manifest = current_manifest
    manifest["generated_by"] = "training/fold_minted.py"
    manifest["template_version"] = NEW_TEMPLATE
    manifest["inputs"] = {
        "base_sft_train": f"training/data/sft_train.jsonl pre-fold ({EXPECTED_BASE_ROWS} rows, {EXPECTED_BASE_TEMPLATE})",
        "base_sft_train_sha256": base_bytes_sha,
        "minted": [str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p) for p in minted_files],
        "minted_sha256": [sha256_file(p) for p in minted_files],
        "holdout_sha256": sha256_file(holdout),
    }
    manifest["counts"] = {"train": len(base) + len(minted), "holdout": len(hold),
                          "base_train": len(base), "minted": len(minted)}
    manifest["prefix_notes"] = (
        "76 trajectory-prefix-v1 rows (verified:true, split=train) minted by "
        "training/mint_trajectory.py from resolved training-pile traces: 21 from "
        "fastapi_14851 (iter13), 34 from fastapi_14873 + fastapi_14786 (iter14), "
        "and 21 from requests_6644 (candidate-v23). Row ids are namespaced "
        "'<task>::stepNN' (3->43 growing prefixes); the assistant turn is the "
        "agent's real step (content + one tool call), not a gold replay. The 160 "
        "row pre-fold base is retained byte-for-byte; per-row meta.template "
        "keeps the sources distinguishable. Data fingerprinting refuses "
        "checkpoints from earlier data rather than resuming them."
    )
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"folded {len(minted)} minted rows onto {len(base)} base rows")
    print(f"train={len(base) + len(minted)} holdout={len(hold)} "
          f"holdout_sha={sha256_file(holdout)[:12]}...")
    print(f"new sft_train.jsonl sha256={sha256_file(base_train)[:12]}... template={NEW_TEMPLATE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
