"""Cell F/Q adapter report prints a sha256 fingerprint per file.

Same-shaped builds (one recipe, old and new runs) print identical tensor
counts and sizes, so only the fingerprint tells them apart - that is how a
stale download once passed for a fresh train. This pins the sha256 line.

Run: python tests/test_check_adapter_sha.py
"""
from __future__ import annotations

import hashlib
import io
import json
import struct
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "notebooks" / "cells"))

from check_adapter import print_adapter_report, safetensors_lora_b_report  # noqa: E402


def make_adapter(tmp: Path) -> Path:
    """A 3-tensor F32 shard: one live language lora_B, one zeroed vision one."""
    blobs = {
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight": struct.pack("<4f", 0.5, -0.25, 0.125, 1.0),
        "base_model.model.model.vision_tower.layers.0.self_attn.q_proj.lora_B.weight": struct.pack("<4f", 0.0, 0.0, 0.0, 0.0),
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight": struct.pack("<4f", 0.1, 0.2, 0.3, 0.4),
    }
    header, offset, blob = {}, 0, b""
    for name, raw in blobs.items():
        header[name] = {"dtype": "F32", "shape": [4], "data_offsets": [offset, offset + len(raw)]}
        offset += len(raw)
        blob += raw
    head = json.dumps(header).encode()
    path = tmp / "adapter_model.safetensors"
    path.write_bytes(struct.pack("<Q", len(head)) + head + blob)
    return path


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        path = make_adapter(Path(td))
        expected = hashlib.sha256(path.read_bytes()).hexdigest()

        report = safetensors_lora_b_report(path)
        assert report["error"] is None, report["error"]
        assert report["sha256"] == expected, (report["sha256"], expected)
        assert report["bytes"] == path.stat().st_size
        print("PASS report carries the file sha256")

        buf = io.StringIO()
        with redirect_stdout(buf):
            verdict = print_adapter_report(path)
        out = buf.getvalue()
        assert verdict == "REAL", verdict
        assert f"sha256: {expected}" in out, out
        print("PASS printed line carries the full fingerprint")

        other = path.parent / "copy.safetensors"
        other.write_bytes(path.read_bytes())
        buf = io.StringIO()
        with redirect_stdout(buf):
            print_adapter_report(other)
        assert f"sha256: {expected}" in buf.getvalue()
        print("PASS equal hashes, equal files - the confusion this guards")

    print("all 3 adapter-sha checks passed")


if __name__ == "__main__":
    main()
