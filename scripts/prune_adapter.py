#!/usr/bin/env python3
"""Remove LoRA tensors that vLLM cannot map, so the adapter can be served.

Why this exists
---------------
vLLM 0.19.1 ``LoRAModel.from_local_checkpoint`` inspects every tensor in
``adapter_model.safetensors`` and derives a module base name with
``module_name.rsplit(".", 1)[-1]``.  If that base name is not in the model's
expected target-module set it raises::

    ValueError: While loading <dir>, expected target modules in {'down_proj',
    'embedding_projection', 'gate_proj', 'k_proj', 'o_proj', 'q_proj',
    'up_proj', 'v_proj'} but received ['vision_tower.encoder.layers.0.mlp
    .down_proj.linear', ...]. Please verify that the loaded LoRA module is
    correct

Adapters that Unsloth/peft saves for Gemma4 carry vision-tower LoRA weights
whose module names end in ``.linear`` (the vision tower wraps its Linear layers),
so their base name is the literal string ``"linear"`` and the load aborts.  The
hook that could skip them (``skip_prefixes``) is passed by the model class, not
by the CLI, so there is no server flag to bypass the check.

Dropping those tensors is lossless for a text-only SFT adapter: a LoRA delta is
``B @ A``, and the vision ``B`` matrices were never updated from their zero
initialisation, so their delta is exactly 0.  This script proves that (every
byte of every removed ``lora_B`` tensor must be 0x00) and aborts otherwise.

Usage
-----
    python scripts/prune_adapter.py submission/adapters/main_lora --dry-run
    python scripts/prune_adapter.py submission/adapters/main_lora
    python scripts/prune_adapter.py <adapter_dir> --out <other_dir>

Stdlib only - no torch/numpy/safetensors needed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
from pathlib import Path

# Module base names vLLM accepts for Gemma4 (see the ValueError above).
KEEP_BASE_NAMES = {
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "embedding_projection",
}

LORA_SUFFIXES = (".lora_A.weight", ".lora_B.weight", ".lora_A", ".lora_B")
CHUNK = 8 << 20


def read_header(path: Path):
    with path.open("rb") as fh:
        header_len = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(header_len).decode("utf-8"))
    return header_len, header


def module_name(key: str) -> str:
    for suffix in LORA_SUFFIXES:
        if key.endswith(suffix):
            return key[: -len(suffix)]
    return key


def base_name(key: str) -> str:
    return module_name(key).rsplit(".", 1)[-1]


def tensor_bytes(path: Path, data_start: int, entry) -> bytes:
    start, end = entry["data_offsets"]
    with path.open("rb") as fh:
        fh.seek(data_start + start)
        return fh.read(end - start)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter_dir", type=Path)
    parser.add_argument("--out", type=Path, default=None,
                        help="write here instead of replacing adapter_dir")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true",
                        help="prune even if a removed lora_B tensor is non-zero")
    args = parser.parse_args()

    src_dir = args.adapter_dir
    src = src_dir / "adapter_model.safetensors"
    if not src.is_file():
        print(f"ERROR: {src} not found", file=sys.stderr)
        return 2

    header_len, header = read_header(src)
    data_start = 8 + header_len
    metadata = header.pop("__metadata__", None)
    names = sorted(header)

    kept, dropped, unknown = [], [], []
    for name in names:
        if not name.endswith(LORA_SUFFIXES):
            unknown.append(name)
            kept.append(name)
        elif base_name(name) in KEEP_BASE_NAMES:
            kept.append(name)
        else:
            dropped.append(name)

    print(f"source          : {src}")
    print(f"file bytes      : {src.stat().st_size:,}")
    print(f"tensors         : {len(names)}  (keep {len(kept)}, drop {len(dropped)})")
    print(f"shipped adapter sha256: {sha256_of(src)}")
    if unknown:
        print(f"NOTE: {len(unknown)} tensor(s) with an unrecognised name were kept as-is:")
        for name in unknown[:5]:
            print(f"      {name}")

    if not dropped:
        print("nothing to prune - every module base name is already accepted by vLLM")
        return 0

    dropped_bases = sorted({base_name(n) for n in dropped})
    print(f"dropped base names: {dropped_bases}")

    # --- proof: every removed lora_B must be exactly zero, else B@A != 0 ---
    offenders = []
    removed_b = 0
    nonzero_a = 0
    for name in dropped:
        if not name.endswith(".lora_B.weight"):
            continue
        removed_b += 1
        raw = tensor_bytes(src, data_start, header[name])
        if raw.count(0) != len(raw):
            offenders.append(name)
    for name in dropped:
        if name.endswith(".lora_A.weight"):
            raw = tensor_bytes(src, data_start, header[name])
            if raw.count(0) != len(raw):
                nonzero_a += 1

    print(f"removed lora_B tensors: {removed_b} "
          f"({removed_b - len(offenders)} prove exactly 0.0)")
    print(f"removed lora_A tensors: {nonzero_a} are non-zero "
          "(irrelevant: their B factor is 0, so B@A == 0)")

    if offenders and not args.force:
        print("\nERROR: these removed lora_B tensors are NOT all-zero:", file=sys.stderr)
        for name in offenders[:10]:
            print(f"  {name}", file=sys.stderr)
        print("Pruning would change the model. Refusing to continue.", file=sys.stderr)
        return 1

    if args.dry_run:
        print("\n--dry-run: no file written")
        return 0

    # --- rebuild the safetensors container with only the kept tensors ---
    out_dir = args.out or src_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "adapter_model.safetensors"
    tmp = out.with_suffix(".safetensors.tmp")
    if tmp.exists():
        tmp.unlink()

    kept = sorted(kept)
    new_header: dict = {}
    offset = 0
    for name in kept:
        entry = header[name]
        size = entry["data_offsets"][1] - entry["data_offsets"][0]
        new_header[name] = {
            "dtype": entry["dtype"],
            "shape": entry["shape"],
            "data_offsets": [offset, offset + size],
        }
        offset += size
    if metadata is not None:
        new_header["__metadata__"] = metadata

    blob = json.dumps(new_header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    pad = (-(len(blob) + 8)) % 8          # keep the tensor data 8-byte aligned
    blob += b" " * pad

    with src.open("rb") as fin, tmp.open("wb") as fout:
        fout.write(struct.pack("<Q", len(blob)))
        fout.write(blob)
        for name in kept:
            start, end = header[name]["data_offsets"]
            fin.seek(data_start + start)
            remaining = end - start
            while remaining:
                chunk = fin.read(min(CHUNK, remaining))
                if not chunk:
                    raise RuntimeError(f"short read while copying {name}")
                fout.write(chunk)
                remaining -= len(chunk)

    # --- verify the file we just wrote ---
    v_header_len, v_header = read_header(tmp)
    v_data_start = 8 + v_header_len
    v_metadata = v_header.pop("__metadata__", None)
    problems = []
    if sorted(v_header) != kept:
        problems.append("tensor name set differs from the kept set")
    if v_metadata != metadata:
        problems.append("__metadata__ changed")
    total = sum(e["data_offsets"][1] - e["data_offsets"][0] for e in v_header.values())
    expected_size = 8 + v_header_len + total
    if tmp.stat().st_size != expected_size:
        problems.append(f"size mismatch: {tmp.stat().st_size} != {expected_size}")
    for name in kept:
        if v_header[name]["dtype"] != header[name]["dtype"] or \
                v_header[name]["shape"] != header[name]["shape"]:
            problems.append(f"dtype/shape changed for {name}")
            break
    for name in kept:
        if tensor_bytes(tmp, v_data_start, v_header[name]) != \
                tensor_bytes(src, data_start, header[name]):
            problems.append(f"payload changed for {name}")
            break
    if any(base_name(n) not in KEEP_BASE_NAMES for n in kept):
        problems.append("a kept tensor would still be rejected by vLLM")
    if problems:
        tmp.unlink()
        print("\nERROR: verification failed, nothing replaced:", file=sys.stderr)
        for problem in problems:
            print(f"  {problem}", file=sys.stderr)
        return 1

    os.replace(str(tmp), str(out))

    config_src = src_dir / "adapter_config.json"
    if config_src.is_file() and out_dir != src_dir:
        shutil.copy2(config_src, out_dir / "adapter_config.json")

    print("\n== pruned ==")
    print(f"output          : {out}")
    print(f"tensors         : {len(kept)}")
    print(f"file bytes      : {out.stat().st_size:,} "
          f"(was {src.stat().st_size:,})")
    print(f"sha256          : {sha256_of(out)}")
    print("every kept module base name is in vLLM's expected set: "
          f"{sorted({base_name(n) for n in kept})}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
