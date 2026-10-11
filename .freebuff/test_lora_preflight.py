"""No-GPU regression checks for the SFT preflight ladder.

Run: python .freebuff/test_lora_preflight.py
"""
from __future__ import annotations

import ast
import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent


class StubTokenizer:
    BOS = 999

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, **_):
        ids = [self.BOS]
        for message in messages:
            content = message.get("content", "")
            if isinstance(content, str):
                ids.extend(ord(ch) for ch in content)
            else:
                ids.extend(ord(ch) for part in content for ch in part["text"])
        if add_generation_prompt:
            ids.append(888)
        return ids


class FakeTensor:
    def __init__(self, values):
        self.values = values
        self.shape = (len(values), len(values[0])) if values and isinstance(values[0], list) else (len(values),)

    def __len__(self):
        return len(self.values)

    def item(self):
        return self.values[0]

    def __getitem__(self, index):
        return self.values[index]


class FakeCuda:
    def __init__(self, events):
        self.events = events

    def set_device(self, device):
        self.events.append(("set_device", device))

    def current_device(self):
        return 2


class FakeReduceOp:
    MIN = "min"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def fake_torch(events, any_rank_failed=False):
    torch = types.ModuleType("torch")
    torch.__path__ = []
    torch.int32 = "int32"
    torch.long = "long"
    torch.device = lambda *args: ("device", *args)
    torch.tensor = lambda values, **kwargs: FakeTensor(list(values))
    torch.cuda = FakeCuda(events)

    dist = types.ModuleType("torch.distributed")
    dist.ReduceOp = FakeReduceOp
    dist.is_available = lambda: True
    dist.is_initialized = lambda: True
    dist.get_world_size = lambda: 4

    def all_reduce(tensor, op=None):
        events.append(("all_reduce", op))
        if any_rank_failed:
            tensor.values[0] = 0

    dist.all_reduce = all_reduce
    torch.distributed = dist
    return torch, dist


def row(prompt_len=12000, answer="answer-" * 100):
    return {
        "id": "ladder-probe",
        "messages": [
            {"role": "system", "content": "S"},
            {"role": "user", "content": "p" * prompt_len},
            {"role": "assistant", "content": answer},
        ],
    }


def main() -> None:
    script = load_module("preflight_script", ROOT / "training" / "train_lora_sft.py")
    cell = load_module("preflight_cell", ROOT / "notebooks" / "cells" / "train_lora_sft.py")
    tokenizer = StubTokenizer()
    checks = []

    # Each rung must re-tokenize/truncate at that exact length; testing rows
    # filtered from a larger-rung build would leave lower rungs empty.
    for label, module, args in (
        ("script", script, (None,)),
        ("cell", cell, ()),
    ):
        for rung in (8192, 4096, 2048, 1024, 512):
            rows, skipped, _ = module.build_rows([row()], tokenizer, *args, rung)
            checks.append((f"{label}: rebuild at {rung}",
                           len(rows) == 1 and not skipped
                           and len(rows[0]["input_ids"]) == rung
                           and any(value != -100 for value in rows[0]["labels"])))

    # The preflight batch is a one-row batch at the tested sequence width.
    fake, _ = fake_torch([])
    with patch.dict(sys.modules, {"torch": fake}):
        for label, module, args in (
            ("script", script, (None,)),
            ("cell", cell, ()),
        ):
            rows, _, _ = module.build_rows([row()], tokenizer, *args, 1024)
            batch = module.preflight_batch(rows, 0)
            checks.append((f"{label}: preflight batch is 1024", batch["input_ids"].shape == (1, 1024)))

    # DDP initialization binds the local CUDA device before opening NCCL.
    events = []
    fake, dist = fake_torch(events)
    dist.is_initialized = lambda: False
    dist.init_process_group = lambda **kwargs: events.append(("init", kwargs["backend"]))
    with patch.dict(sys.modules, {"torch": fake, "torch.distributed": dist}), \
         patch.dict("os.environ", {"WORLD_SIZE": "4", "LOCAL_RANK": "2"}):
        script.init_distributed()
        checks.append(("NCCL init follows local CUDA binding",
                       events[:2] == [("set_device", 2), ("init", "nccl")]))

    # If any peer failed, a locally successful rank must reject the rung too.
    events = []
    fake, dist = fake_torch(events, any_rank_failed=True)
    with patch.dict(sys.modules, {"torch": fake, "torch.distributed": dist}):
        checks.append(("DDP peer failure rejects local success",
                       script.agree_on_success(None) == "another DDP rank failed this stage"))
        checks.append(("local DDP failure remains visible",
                       script.agree_on_success("CUDA OOM") == "CUDA OOM"))

    # Guard the critical preflight behavior: backward and synchronization are
    # both required before a rung is reported as fitting.
    tree = ast.parse((ROOT / "training" / "train_lora_sft.py").read_text(encoding="utf-8"))
    fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "preflight")
    calls = {node.func.attr for node in ast.walk(fn) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute)}
    checks.append(("preflight includes backward and CUDA synchronization",
                   "backward" in calls and "synchronize" in calls))

    main_fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    main_calls = [node for node in ast.walk(main_fn) if isinstance(node, ast.Call)]
    init_line = next(node.lineno for node in main_calls
                     if isinstance(node.func, ast.Name) and node.func.id == "init_distributed")
    load_line = next(node.lineno for node in main_calls
                     if isinstance(node.func, ast.Name) and node.func.id == "load_torch_model")
    main_agreements = [node for node in main_calls
                       if isinstance(node.func, ast.Name) and node.func.id == "agree_on_success"]
    checks.append(("distributed init precedes model loading", init_line < load_line))
    checks.append(("load and row-building decisions are synchronized",
                   len(main_agreements) >= 2))

    # The 2026-10-11 ladder proved the stock loss OOMs every rung (even 512):
    # ForCausalLMLoss float()s the whole [B, S, 262144] logits. Probe and
    # Trainer must therefore share one chunked loss, and the probe must also
    # cover the optimizer states the first step needs. Pin all of that here.
    for label, module, path in (
        ("script", script, ROOT / "training" / "train_lora_sft.py"),
        ("cell", cell, ROOT / "notebooks" / "cells" / "train_lora_sft.py"),
    ):
        other = ast.parse(path.read_text(encoding="utf-8"))
        defined = {node.name for node in other.body
                   if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
        checks.append((f"{label}: chunked loss helpers defined",
                       {"chunked_causal_loss", "_prove_optimizer_headroom",
                        "make_chunked_trainer"} <= defined))
        checks.append((f"{label}: LOSS_CHUNK bounds the vocab transient",
                       getattr(module, "LOSS_CHUNK", None) == 256))
        probe = next(node for node in other.body
                     if isinstance(node, ast.FunctionDef) and node.name == "preflight")
        probe_calls = {node.func.id for node in ast.walk(probe)
                       if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
        checks.append((f"{label}: preflight probes the chunked loss, not model(**batch)",
                       "chunked_causal_loss" in probe_calls
                       and "_prove_optimizer_headroom" in probe_calls))
        calls = [node for node in ast.walk(other) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Name)
                 and node.func.id == "make_chunked_trainer"]
        checks.append((f"{label}: Trainer built chunked",
                       any(len(node.args) == 1 and isinstance(node.args[0], ast.Name)
                           and node.args[0].id == "Trainer" for node in calls)))
    # The revision marker is the only window into which script a Kaggle
    # session ran (dataset attachments pin a version; a v9 session re-ran
    # after v10 was published and burned GPU hours on stale code). It must
    # exist in both copies, agree, and be printed at startup.
    revs = []
    for label, module, path in (
        ("script", script, ROOT / "training" / "train_lora_sft.py"),
        ("cell", cell, ROOT / "notebooks" / "cells" / "train_lora_sft.py"),
    ):
        rev = getattr(module, "SCRIPT_REVISION", "")
        revs.append(rev)
        checks.append((f"{label}: revision marker printed at startup",
                       bool(rev) and "SCRIPT_REVISION" in path.read_text(encoding="utf-8")))
    checks.append(("revision agrees across script and cell", len(set(revs)) == 1))

    # The v11 ladder died inside the FORWARD with a 122M-param adapter, so v12
    # puts the adapter on a diet (q/v, rank 8), pages the optimizer, and
    # verifies checkpointing engagement in the log. Pin all three.
    for label, module, path in (
        ("script", script, ROOT / "training" / "train_lora_sft.py"),
        ("cell", cell, ROOT / "notebooks" / "cells" / "train_lora_sft.py"),
    ):
        checks.append((f"{label}: LoRA diet q/v only",
                       list(getattr(module, "TARGET_MODULES", [])) == ["q_proj", "v_proj"]))
        src = path.read_text(encoding="utf-8")
        checks.append((f"{label}: paged optimizer",
                       "paged_adamw_8bit" in src and "\"adamw_8bit\"" not in src
                       and "'adamw_8bit'" not in src))
        other = ast.parse(src)
        defined = {node.name for node in other.body
                   if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
        loader = next(node for node in other.body
                      if isinstance(node, ast.FunctionDef) and node.name == "load_torch_model")
        loader_calls = {node.func.id for node in ast.walk(loader)
                        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
        checks.append((f"{label}: checkpointing ensured and reported",
                       "_ensure_checkpointing" in defined
                       and "_ensure_checkpointing" in loader_calls))
    checks.append(("rank default is 8",
                   getattr(cell, "RANK", None) == 8))

    # The stock-loss call must be gone from the probe path: model(**batch)
    # WITH labels is what materialized full fp32 logits inside the forward.
    for label, path in (("script", ROOT / "training" / "train_lora_sft.py"),
                        ("cell", ROOT / "notebooks" / "cells" / "train_lora_sft.py")):
        other = ast.parse(path.read_text(encoding="utf-8"))
        probe = next(node for node in other.body
                     if isinstance(node, ast.FunctionDef) and node.name == "preflight")
        src = ast.get_source_segment(path.read_text(encoding="utf-8"), probe) or ""
        checks.append((f"{label}: preflight forwards without labels",
                       "model(**batch)" not in src))

    failures = []
    for name, passed in checks:
        print(("PASS " if passed else "FAIL ") + name)
        if not passed:
            failures.append(name)
    if failures:
        raise SystemExit(f"{len(failures)} failed: {failures}")
    print(f"all {len(checks)} preflight checks passed")


if __name__ == "__main__":
    main()
