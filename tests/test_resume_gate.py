"""Resume gate: a same-recipe checkpoint from earlier data must not resume.

On 2026-10-17 a run resumed a v16-lineage checkpoint (same r=8 q/v recipe,
zero steps left) and re-saved its weights as the new run's final_adapter --
byte-identical, REAL verdict, no error anywhere. The gate fingerprints the
data (SFT bytes, example count, template) into resume_meta.json and
quarantines anything from other data, moving it aside instead of deleting it.

Run: python tests/test_resume_gate.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


script = load_module("resume_gate_script", ROOT / "training" / "train_lora_sft.py")
cell = load_module("resume_gate_cell", ROOT / "notebooks" / "cells" / "train_lora_sft.py")

OLD = {"sft_bytes": 41_900_000, "n_examples": 102, "template": "iter11-sft-v2"}
NEW = {"sft_bytes": 43_100_000, "n_examples": 105, "template": "iter12-sft-v3"}


def stamp(root: Path, name: str, config: dict, meta: dict | None = None) -> Path:
    d = root / name
    d.mkdir()
    (d / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")
    if meta is not None:
        (root / "resume_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return d


def read_meta(root: Path) -> dict | None:
    p = root / "resume_meta.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main() -> None:
    checks: list[tuple[str, bool]] = []
    for label, module in (("script", script), ("cell", cell)):
        rank = getattr(module, "RANK", 8)
        mine = {"r": rank, "lora_alpha": rank * 2,
                "target_modules": sorted(module.TARGET_MODULES)}
        other = {"r": 16, "lora_alpha": 32, "target_modules": ["o_proj"]}

        # Same data, same recipe: crash recovery still resumes the newest.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good = stamp(root, "checkpoint-9", mine, NEW)
            picked, refused = module.resumable_checkpoint(root, mine, NEW)
            checks.append((f"{label}: matching data resumes the newest checkpoint",
                           picked is not None and Path(picked) == good
                           and refused == [] and read_meta(root) == NEW))

        # Same recipe, earlier data: refuse, quarantine, re-fingerprint.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stamp(root, "checkpoint-13", mine, OLD)
            picked, refused = module.resumable_checkpoint(root, mine, NEW)
            moved = root / "stale_checkpoints" / "checkpoint-13"
            checks.append((f"{label}: earlier data is refused and moved aside",
                           picked is None and len(refused) == 1
                           and "checkpoint-13" in refused[0]
                           and not (root / "checkpoint-13").exists()
                           and (moved / "adapter_config.json").exists()
                           and read_meta(root) == NEW))
            again, quiet = module.resumable_checkpoint(root, mine, NEW)
            checks.append((f"{label}: a second call finds nothing left to refuse",
                           again is None and quiet == []))

        # Legacy lineage (checkpoints predate the fingerprint): unknown, so out.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stamp(root, "checkpoint-7", mine)
            picked, refused = module.resumable_checkpoint(root, mine, NEW)
            checks.append((f"{label}: pre-fingerprint checkpoints are quarantined",
                           picked is None and len(refused) == 1
                           and "no data fingerprint" in refused[0]
                           and (root / "stale_checkpoints" / "checkpoint-7").exists()
                           and read_meta(root) == NEW))

        # Data matches but the newest is a foreign recipe: recipe gate composes.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stamp(root, "checkpoint-40", other, NEW)
            older = stamp(root, "checkpoint-27", mine)
            picked, refused = module.resumable_checkpoint(root, mine, NEW)
            checks.append((f"{label}: recipe refusal still applies under matching data",
                           picked is not None and Path(picked) == older
                           and len(refused) == 1
                           and (root / "stale_checkpoints" / "checkpoint-40").exists()))

    # data_id reads the fingerprint the gate compares.
    with tempfile.TemporaryDirectory() as tmp:
        sft = Path(tmp) / "sft_train.jsonl"
        sft.write_bytes(b"x" * 2048)
        examples = [{"meta": {"template": "iter12-sft-v3"}} for _ in range(3)]
        examples.append({"meta": {"template": "iter11-sft-v2"}})
        for label, module in (("script", script), ("cell", cell)):
            got = module.data_id(examples, sft)
            checks.append((f"{label}: data_id reports bytes, count and majority template",
                           got == {"sft_bytes": 2048, "n_examples": 4,
                                   "template": "iter12-sft-v3"}))

    failures = [name for name, passed in checks if not passed]
    for name, passed in checks:
        print(("PASS " if passed else "FAIL ") + name)
    if failures:
        raise SystemExit(f"{len(failures)} failed: {failures}")
    print(f"all {len(checks)} resume-gate checks passed")


if __name__ == "__main__":
    main()
