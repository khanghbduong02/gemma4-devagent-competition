"""No-GPU regression checks for the SFT preflight ladder.

Run: python tests/test_lora_preflight.py
"""
from __future__ import annotations

import ast
import importlib.util
import json
import sys
import tempfile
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


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def fake_torch(events):
    torch = types.ModuleType("torch")
    torch.__path__ = []
    torch.int32 = "int32"
    torch.long = "long"
    torch.device = lambda *args: ("device", *args)
    torch.tensor = lambda values, **kwargs: FakeTensor(list(values))
    torch.cuda = FakeCuda(events)
    return torch


def row(prompt_len=12000, answer="answer-" * 100):
    return {
        "id": "ladder-probe",
        "messages": [
            {"role": "system", "content": "S"},
            {"role": "user", "content": "p" * prompt_len},
            {"role": "assistant", "content": answer},
        ],
    }


class _FakeTensor:
    """Just enough tensor for the path-A loss: nested lists plus its ops."""

    def __init__(self, data):
        self.data = data

    @property
    def shape(self):
        shape, node = [], self.data
        while isinstance(node, list):
            shape.append(len(node))
            node = node[0] if node else []
        return tuple(shape)

    def __getitem__(self, idx):
        if not isinstance(idx, tuple):
            return _FakeTensor(self.data[idx])
        node = self.data[idx[0]]
        for key in idx[1:]:
            node = node[key]
        return _FakeTensor(node)

    def view(self, *shape):
        flat = []

        def walk(node):
            if isinstance(node, list):
                for child in node:
                    walk(child)
            else:
                flat.append(node)

        walk(self.data)
        width = shape[-1]
        return _FakeTensor([flat[i:i + width] for i in range(0, len(flat), width)])

    def float(self):
        return self

    def __truediv__(self, other):
        return self

    def __mul__(self, other):
        return self

    def __ne__(self, other):
        if self.data and isinstance(self.data[0], list):
            return _FakeTensor([[value != other for value in row] for row in self.data])
        return _FakeTensor([value != other for value in self.data])

    def sum(self):
        if self.data and isinstance(self.data[0], list):
            return sum(sum(row) for row in self.data)
        return sum(self.data)


def _softmax_ce(scores, target):
    top = max(scores)
    exps = [pow(2.718281828459045, s - top) for s in scores]
    return -(scores[target] - top - __import__("math").log(sum(exps)))


def numeric_loss_checks(module):
    """Compare module.chunked_causal_loss against hand-computed stock semantics."""

    vocab, seq, hidden = 4, 6, 5
    rows = [[[float(p) + 0.5 * h for h in range(hidden)] for p in range(seq)]]
    labels = [[-100, -100, 1, 2, 3, -100]]

    def head(hidden_slice):
        return _FakeTensor([[sum(row) / 10.0 + float(v) for v in range(vocab)]
                            for row in hidden_slice.data])

    fake = types.ModuleType("torch")
    fake.__path__ = []
    fake.float32 = "float32"
    fake.tanh = lambda x: x                      # softcap shrinks the check only
    func = types.ModuleType("torch.nn.functional")

    def cross_entropy(piece, part, reduction=None, ignore_index=None):
        total = 0.0
        for scores, target in zip(piece.data, part.data):
            if target == ignore_index:
                continue
            total += _softmax_ce(scores, int(target))
        return total

    func.cross_entropy = cross_entropy
    fake.nn = types.ModuleType("torch.nn")
    fake.nn.functional = func
    fake.nn.__path__ = []

    class Head:
        def __call__(self, hidden_slice):
            return head(hidden_slice)

    class Model:
        def __init__(self, softcap):
            self.config = {"text_config": {"final_logit_softcapping": softcap}}

        def get_output_embeddings(self):
            return Head()

        def __call__(self, **kwargs):
            raise AssertionError("the chunked head path must not call the full model")

    class Backbone:
        def __call__(self, **kwargs):
            return types.SimpleNamespace(last_hidden_state=_FakeTensor(rows))

    batch = {"input_ids": _FakeTensor([[0] * seq]), "labels": _FakeTensor(labels)}

    # reference: stock semantics -- shift by one, mask, mean over targets
    ref_total, ref_n = 0.0, 0
    for p in range(seq - 1):
        target = labels[0][p + 1]
        if target != -100:
            ref_total += _softmax_ce(head(_FakeTensor([rows[0][p]]))[0].data, target)
            ref_n += 1
    reference = ref_total / ref_n

    # `import torch.nn.functional as F` inside the loss needs all three names
    # registered, not just `torch`.
    with patch.dict(sys.modules, {"torch": fake, "torch.nn": fake.nn,
                                 "torch.nn.functional": func}), \
         patch.object(module, "_logit_head", lambda m: (Backbone(), Head())):
        got = float(module.chunked_causal_loss(Model(0.0), dict(batch)))

    return [
        (f"{module.__name__}: chunked head equals stock cross-entropy ("
         f"{got:.6f} vs {reference:.6f}, {ref_n} targets)",
         abs(got - reference) < 1e-9),
        (f"{module.__name__}: softcap read from config",
         module._final_logit_softcap(Model(30.0)) == 30.0
         and module._final_logit_softcap(Model(None)) == 0.0),
        (f"{module.__name__}: logit head found through the multimodal nesting",
         _logit_head_descent(module)),
        (f"{module.__name__}: the Trainer's wrapper does not hide the backbone",
         _logit_head_through_wrapper(module)),
    ]


def _logit_head_descent(module):
    """The text stack sits at .model.language_model on a multimodal wrapper."""

    class Node:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

        def forward(self, *args, **kwargs):
            pass

    text_stack = Node(layers=[0, 1])
    cond = Node(model=Node(language_model=text_stack))
    wrapper = Node(base_model=Node(model=cond),
                   get_output_embeddings=lambda: "HEAD")
    found, head = module._logit_head(wrapper)
    blind = Node(base_model=Node(model=Node(language_model=text_stack)))
    return found is text_stack and head == "HEAD" and module._logit_head(blind) == (None, None)


def _logit_head_through_wrapper(module):
    """A DDP/compile wrapper must not hide the backbone -- the v18 session's bug.

    That run's probe measured a 2.28 GiB peak at seq 1024 and training OOMed on
    the same rung with 4.63 GiB live, because the Trainer hands the loss a
    wrapped model: the search looked for `base_model`/`model`, found neither on
    the DDP object, and the loss fell back to materializing every [B, S, V]
    logit. Both wrappers below are the ones torch/accelerate really use.
    """

    class Node:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

        def forward(self, *args, **kwargs):
            pass

    text_stack = Node(layers=[0, 1])
    cond = Node(model=Node(language_model=text_stack))
    peft_like = Node(base_model=Node(model=cond),
                     get_output_embeddings=lambda: "HEAD",
                     config={"text_config": {"final_logit_softcapping": 30.0}})
    ddp_like = Node(module=peft_like)
    compiled = Node(module=Node(_orig_mod=peft_like))
    found, head = module._logit_head(ddp_like)
    return (found is text_stack and head == "HEAD"
            and module._logit_head(compiled) == (text_stack, "HEAD")
            and module._unwrap_wrappers(ddp_like) is peft_like
            and module._unwrap_wrappers(peft_like) is peft_like
            and module._final_logit_softcap(ddp_like) == 30.0)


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
    fake = fake_torch([])
    with patch.dict(sys.modules, {"torch": fake}):
        for label, module, args in (
            ("script", script, (None,)),
            ("cell", cell, ()),
        ):
            rows, _, _ = module.build_rows([row(), row()], tokenizer, *args, 1024)
            # The row count is the trainer's per-device batch size, not a fixed
            # 1: the cost is per token in the step, so a probe that measured one
            # row would clear a rung for a step twice as wide.
            one = module.preflight_batch(rows, 0)
            two = module.preflight_batch(rows, 0, 2)
            checks.append((f"{label}: preflight batch is the trainer's shape",
                           one["input_ids"].shape == (1, 1024)
                           and two["input_ids"].shape == (2, 1024)
                           and module.preflight_batch(rows, 0, 0)["input_ids"].shape == (1, 1024)))
    # ...and the ladder has to pass that same knob in, in both copies.
    for label, path, knob in (("script", ROOT / "training" / "train_lora_sft.py",
                               "args.batch_size"),
                              ("cell", ROOT / "notebooks" / "cells" / "train_lora_sft.py",
                               "BATCH_SIZE")):
        other_text = path.read_text(encoding="utf-8")
        checks.append((f"{label}: one batch-size knob feeds probe and Trainer",
                       f"preflight_batch(rows, tokenizer.pad_token_id, {knob})" in other_text
                       and f"per_device_train_batch_size={knob}" in other_text))

    # The only safe way to test setup cheaply is the CPU/no-GPU test suite;
    # a GPU smoke run would load the 31B model again before the full run.
    for label, path in (("script", ROOT / "training" / "train_lora_sft.py"),
                        ("cell", ROOT / "notebooks" / "cells" / "train_lora_sft.py")):
        source = path.read_text(encoding="utf-8")
        other = ast.parse(source)
        definitions = {node.name for node in other.body
                       if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
        names = {node.id for node in ast.walk(other) if isinstance(node, ast.Name)}
        loads = [node for node in ast.walk(other) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Name) and node.func.id == "load_torch_model"]
        examples = [node for node in ast.walk(other) if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name) and node.func.id == "load_examples"]
        checks.append((f"{label}: one model load with no fallback or distributed launcher",
                       "load_torch_model" in definitions and len(loads) == 1
                       and not ({"load_unsloth_model", "load_model", "init_distributed",
                                 "agree_on_success", "share_bytes", "release_gpus"}
                                & definitions)))
        checks.append((f"{label}: no GPU smoke subset or backend switch",
                       not ({"BACKEND", "BACKEND_ORDER", "LIMIT", "SMOKE"} & names)
                       and len(examples) == 1 and len(examples[0].args) == 1))

    # Guard the critical preflight behavior: backward and synchronization are
    # both required before a rung is reported as fitting -- and they must now
    # sit in _probe_rung, whose frame is dead before reclaim_exception() runs.
    # Keeping them in preflight is what made the cleanup impossible: the frame
    # holding `loss` was the one clear_frames() has to skip.
    tree = ast.parse((ROOT / "training" / "train_lora_sft.py").read_text(encoding="utf-8"))
    fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_probe_rung")
    calls = {node.func.attr for node in ast.walk(fn) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute)}
    checks.append(("the probe includes backward and CUDA synchronization",
                   "backward" in calls and "synchronize" in calls))
    pre = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "preflight")
    pre_calls = {node.func.id for node in ast.walk(pre)
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
    pre_assigned = {node.id for node in ast.walk(pre) if isinstance(node, ast.Name)
                    and isinstance(node.ctx, ast.Store)}
    checks.append(("the graph lives in a frame preflight can clear",
                   "_probe_rung" in pre_calls and "loss" not in pre_assigned))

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
        # 64 rows: the v15 ladder missed by 10 MiB at 8192 and 60 MiB at 4096
        # and died on 256/512 MiB allocations, which is this chunk's fp32 form
        # plus the log_softmax cross_entropy builds. Bigger is a regression.
        checks.append((f"{label}: LOSS_CHUNK bounds the vocab transient",
                       getattr(module, "LOSS_CHUNK", None) == 64))
        probe = next(node for node in other.body
                     if isinstance(node, ast.FunctionDef) and node.name == "_probe_rung")
        probe_calls = {node.func.id for node in ast.walk(probe)
                       if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
        checks.append((f"{label}: the probe runs the chunked loss and the headroom check",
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

    # v13: the logits tensor itself was still fatal (the 2.00 GiB alloc at
    # 4096 IS 4096 x 262144 x 2), so the loss must project hidden states
    # chunk by chunk through the output embedding, reapply Gemma 4's logit
    # softcap, bank the unused vision tower on CPU, and print the resident
    # breakdown. Pin every one of those, in both copies.
    for label, module, path in (
        ("script", script, ROOT / "training" / "train_lora_sft.py"),
        ("cell", cell, ROOT / "notebooks" / "cells" / "train_lora_sft.py"),
    ):
        src = path.read_text(encoding="utf-8")
        other = ast.parse(src)
        defined = {node.name for node in other.body
                   if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
        helpers = {"_logit_head", "_backbone_hidden", "_final_logit_softcap",
                   "report_memory", "report_params", "park_vision_tower"}
        checks.append((f"{label}: chunked-head helpers defined", helpers <= defined))

        loss_fn = next(node for node in other.body
                       if isinstance(node, ast.FunctionDef) and node.name == "chunked_causal_loss")
        loss_src = ast.get_source_segment(src, loss_fn) or ""
        loss_calls = {node.func.id for node in ast.walk(loss_fn)
                      if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
        checks.append((f"{label}: loss drives backbone + head directly",
                       "_logit_head" in loss_calls and "_backbone_hidden" in loss_calls))
        checks.append((f"{label}: loss reapplies the logit softcap",
                       "_final_logit_softcap" in loss_calls and "tanh" in loss_src))
        checks.append((f"{label}: loss keeps a correct full-forward fallback",
                       "model(**inputs)" in loss_src))

        loader = next(node for node in other.body
                      if isinstance(node, ast.FunctionDef) and node.name == "load_torch_model")
        loader_calls = {node.func.id for node in ast.walk(loader)
                        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
        checks.append((f"{label}: loader parks the vision tower and reports memory",
                       {"park_vision_tower", "report_params", "report_memory"} <= loader_calls))

    # The v13 ladder's own memory lines proved the leak: the clean 17.31 GiB
    # baseline became 17.31 / 17.31 / 19.90 / 21.18 / 21.18 GiB before the
    # successive rungs, and the last rungs then had no headroom at all. A
    # failed rung must therefore drop its traceback frames (which otherwise
    # pin the autograd graph), the vision tower must be located by dotted
    # name, and the optimizer probe must be sized from the adapter.
    for label, module, path in (
        ("script", script, ROOT / "training" / "train_lora_sft.py"),
        ("cell", cell, ROOT / "notebooks" / "cells" / "train_lora_sft.py"),
    ):
        src = path.read_text(encoding="utf-8")
        other = ast.parse(src)
        probe = next(node for node in other.body
                     if isinstance(node, ast.FunctionDef) and node.name == "preflight")
        probe_calls = {node.func.id for node in ast.walk(probe)
                       if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
        reclaim = next(node for node in other.body
                       if isinstance(node, ast.FunctionDef) and node.name == "reclaim_exception")
        reclaim_src = ast.get_source_segment(src, reclaim) or ""
        checks.append((f"{label}: a failed rung clears its frames",
                       "reclaim_exception" in probe_calls))
        # traceback.clear_frames() is the call that silently did nothing: it
        # skips a still-executing frame, which is the frame that held the graph.
        # Assert on the AST, not the text: the docstring is allowed to name it.
        reclaim_attrs = {node.attr for node in ast.walk(reclaim) if isinstance(node, ast.Attribute)}
        checks.append((f"{label}: frames are cleared directly, not via clear_frames",
                       "clear" in reclaim_attrs and "clear_frames" not in reclaim_attrs
                       and "__context__" in reclaim_src and "__cause__" in reclaim_src))
        # The probe's tensors moved one frame down, so both frames are the
        # probe path for this assertion.
        rung = next(node for node in other.body
                    if isinstance(node, ast.FunctionDef) and node.name == "_probe_rung")
        probe_src = (ast.get_source_segment(src, probe) or "") + \
                    (ast.get_source_segment(src, rung) or "")
        park = next(node for node in other.body
                    if isinstance(node, ast.FunctionDef) and node.name == "park_vision_tower")
        park_src = ast.get_source_segment(src, park) or ""
        checks.append((f"{label}: vision tower found by dotted name",
                       "named_modules" in park_src and "endswith" in park_src))
        defined = {node.name for node in other.body
                   if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
        checks.append((f"{label}: optimizer probe sized from the adapter",
                       "optimizer_headroom_bytes" in defined
                       and "optimizer_headroom_bytes(model)" in probe_src))

    # reclaim_exception() must clear the frame that pins a failed rung's
    # autograd graph -- and must not raise on the one frame it cannot clear,
    # the caller's, which is still executing when the cleanup runs.
    captured: list = []

    def inner_probe():
        blob = {"graph": object()}  # noqa: F841 - stands in for the live graph
        captured.append(sys._getframe())
        raise MemoryError("out of memory")

    def preflight_like():
        problem = None
        try:
            inner_probe()
        except MemoryError as exc:
            problem = f"{type(exc).__name__}: {exc}"
            script.reclaim_exception(exc)
        return problem

    result = preflight_like()
    checks.append(("reclaim_exception survives its own still-executing frame",
                   result == "MemoryError: out of memory"))
    checks.append(("reclaim_exception clears the frame holding the graph",
                   bool(captured) and captured[0].f_locals == {}))

    # A chained exception keeps its inner frames through __cause__, which
    # tb_next does not reach -- the reason a bare traceback.clear_frames()
    # could leave a whole failed rung's graph alive.
    captured.clear()

    def chained():
        try:
            inner_probe()
        except MemoryError as inner:
            raise ValueError("wrapped") from inner

    try:
        chained()
    except ValueError as exc:
        script.reclaim_exception(exc)
    checks.append(("reclaim_exception walks the __cause__ chain",
                   bool(captured) and captured[0].f_locals == {}))

    # The rung ladder must walk SMALLEST FIRST and stop at the first failure.
    # Descending pays a failed rung's un-freeable checkpointed inputs before
    # every lower rung, which is how three ladders failed down to 512 on a
    # 22 MiB allocation with 4.9 GiB free.
    checks.append(("rungs are walked smallest first",
                   script.rung_order(8192) == sorted(script.rung_order(8192))))
    checks.append(("the ladder ends at max_seq_len and dedupes",
                   script.rung_order(8192)[-1] == 8192
                   and script.rung_order(3072)[-1] == 3072
                   and len(set(script.rung_order(8192))) == len(script.rung_order(8192))))
    checks.append(("splitting 2048-4096 costs nothing that fits: rungs bracket the ceiling",
                   {2560, 3072, 3584} <= set(script.LADDER)
                   and set(script.LADDER) == set(cell.LADDER)))
    loop = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    rung_ifs = [node for node in ast.walk(loop) if isinstance(node, ast.If)
                and isinstance(node.test, ast.Compare)
                and any(isinstance(c, ast.Name) and c.id == "problem" for c in ast.walk(node.test))]
    def holds(node, kind):
        return any(isinstance(child, kind) for child in ast.walk(node))

    passing = [node for node in rung_ifs if holds(node, ast.Continue)]
    checks.append(("a passing rung walks up instead of stopping",
                   len(passing) == 1 and not holds(passing[0], ast.Break)))
    failed_prints = [node.lineno for node in ast.walk(loop) if isinstance(node, ast.Call)
                     and isinstance(node.func, ast.Name) and node.func.id == "print"
                     and node.args and isinstance(node.args[0], ast.JoinedStr)
                     and "pre-flight FAILED" in ast.dump(node.args[0])]
    breaks = [node.lineno for node in ast.walk(loop) if isinstance(node, ast.Break)]
    checks.append(("a failing rung still ends the walk",
                   bool(failed_prints)
                   and any(line > min(failed_prints) for line in breaks)))
    # ...and a rung the budget cannot afford must never be probed at all. v17
    # walked INTO 4096 to learn it did not fit, which held 2.58 GiB and left the
    # winner it had already measured (3584) unfit to confirm.
    guard = [node for node in ast.walk(loop) if isinstance(node, ast.If)
             and any(isinstance(child, ast.Call) and isinstance(child.func, ast.Name)
                     and child.func.id == "affordable" for child in ast.walk(node.test))]
    guard_calls = {child.func.id for node in guard for child in ast.walk(node)
                   if isinstance(child, ast.Call) and isinstance(child.func, ast.Name)}
    checks.append(("a rung the budget cannot afford is not probed",
                   len(guard) == 1 and holds(guard[0], ast.Break)
                   and {"predicted_need", "affordable"} <= guard_calls))

    # The guard itself, against the v18 log's two clean measurements -- 1.21 GiB
    # at 512 and 2.28 GiB at 1024, batch 1, i.e. ~2.09 MB per token in the step
    # (the v16 numbers this test used before were deltas between poisoned
    # baselines, 60% low, and believing them is what let the ladder clear 1024
    # for a training step that needed 4.63 GiB). Budget 5.02 GiB is the v30 card's
    # own headroom: 22.03 GiB of L4, 16.78 GiB of loaded weights, and the driver's
    # share. The line calls 2048 at 4.42 GiB, so the guard refuses it.
    gib = 1024 ** 3
    logged = [(512, int(1.21 * gib)), (1024, int(2.28 * gib))]
    budget = int(5.02 * gib)
    checks.append(("the prediction waits for two measured rungs",
                   script.predicted_need([], 4096) is None
                   and script.predicted_need(logged[:1], 4096) is None))
    predicted = script.predicted_need(logged, 2048)
    checks.append(("the measured line extrapolates at ~2.09 MB per token",
                   predicted is not None
                   and abs(predicted - 4.42 * gib) <= 0.05 * gib))
    checks.append(("2048 is refused: prediction plus reserve exceeds the margin",
                   not script.affordable(logged, 2048, budget)))
    # The 2026-11-06 v30 run is the case this pins: the probe cleared 1792 at
    # 4.09 GiB and the first Trainer step needed 5.06. Every rung now carries
    # that measured gap, so both 1792 and 1536 lose to 1280 at this budget.
    checks.append(("the reserve is the measured probe-to-Trainer gap, rounded up",
                   abs(script.TRAINER_STEP_RESERVE - 1.5 * gib) < 1
                   and script.TRAINER_STEP_RESERVE > int(0.97 * gib)))
    checks.append(("the rung the probe cleared but the step did not is refused too",
                   not script.affordable(logged, 1792, budget)
                   and not script.affordable(logged, 1536, budget)))
    checks.append(("1280 is the largest rung that fits with the reserve",
                   script.affordable(logged, 1280, budget)
                   and script.RUNG_SAFETY < 1))
    checks.append(("the rungs resolve the ceiling to 256 tokens above 1024",
                   {1280, 1536, 1792} <= set(script.LADDER)
                   and {1280, 1536, 1792} <= set(cell.LADDER)))
    # 1280 is measured too: the real ladder reaches it, and with the reserve it is
    # the winner that 1792 has to lose to.
    measured_all = logged + [(1280, int(2.91 * gib)), (1792, int(3.89 * gib))]
    checks.append(("the winner counts the reserve, so 1792 loses to 1280",
                   script.pick_rung(measured_all, budget) == 1280))
    checks.append(("a smaller budget still steps down rather than off the ladder",
                   script.pick_rung([(1024, int(2.28 * gib)), (1792, int(3.89 * gib))],
                                    budget - int(0.5 * gib)) == 1024))

    # v31 is why the rehearsal exists: the probe cleared 1280 at 2.91 GiB above
    # baseline and the Trainer's first step needed 4.85, failing on a 64 MiB
    # allocation with the card full. A step is measured by a step, not a probe.
    class FakeArgs:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    real = cell.training_arguments(FakeArgs, Path('/tmp/out'), learning_rate=0.0002)
    rehearsal = cell.training_arguments(FakeArgs, Path('/tmp/out'), learning_rate=0.0,
                                        max_steps=1, save=False)
    differing = {'learning_rate', 'max_steps', 'save_strategy'}
    checks.append(("the rehearsal is the same step as training except for three fields",
                   real.kwargs['learning_rate'] != rehearsal.kwargs['learning_rate']
                   and rehearsal.kwargs['max_steps'] == 1
                   and real.kwargs['max_steps'] == -1
                   and rehearsal.kwargs['save_strategy'] == 'no'
                   and real.kwargs['save_strategy'] == 'steps'
                   and {k: v for k, v in real.kwargs.items() if k not in differing}
                       == {k: v for k, v in rehearsal.kwargs.items() if k not in differing}))
    for path, label in ((ROOT / 'notebooks' / 'cells' / 'train_lora_sft.py', 'cell'),
                        (ROOT / 'training' / 'train_lora_sft.py', 'mirror')):
        src = path.read_text(encoding='utf-8')
        checks.append((f"the Trainer's own step is rehearsed before training ({label})",
                       'learning_rate=0.0, max_steps=1, save=False' in src
                       and 'REHEARSAL OOM' in src
                       and 'stepping down to seq' in src
                       and "'out of memory' not in str(exc).lower()" in src
                       or ('learning_rate=0.0, max_steps=1, save=False' in src
                           and 'REHEARSAL OOM' in src and 'stepping down to seq' in src
                           and '"out of memory" not in str(exc).lower()' in src)))
    cell_src = (ROOT / 'notebooks' / 'cells' / 'train_lora_sft.py').read_text(encoding='utf-8')
    # A failed rehearsal must not step down inside the same process: v16 proved
    # the memory after a partially executed backward is not recoverable in Python,
    # so the retry has to be a fresh process with a clean card, one rung lower.
    for label, path in (('cell', ROOT / 'notebooks' / 'cells' / 'train_lora_sft.py'),
                        ('mirror', ROOT / 'training' / 'train_lora_sft.py')):
        text = path.read_text(encoding='utf-8')
        checks.append((f'{label}: a failed rehearsal caps the next process, not the next rung',
                       'read_rehearsal_cap(' in text
                       and 'write_rehearsal_cap(' in text
                       and 'clear_rehearsal_cap(' in text))
    checks.append(("a finished run cannot be lost to a missing adapter: line",
                   '(appended)' in cell_src and 'no commented `adapter:' not in cell_src))
    checks.append(("the real run and the rehearsal share one argument builder",
                   'args=TrainingArguments(' not in cell_src
                   and cell_src.count('args=training_arguments(TrainingArguments') == 2))
    # The log has to say which loss path ran, and both copies have to run the
    # same one: the wrapper fix above is only worth anything if a session can
    # read it out of the log.
    for label, path in (("script", ROOT / "training" / "train_lora_sft.py"),
                        ("cell", ROOT / "notebooks" / "cells" / "train_lora_sft.py")):
        other = ast.parse(path.read_text(encoding="utf-8"))
        loss_fn = next(node for node in other.body
                       if isinstance(node, ast.FunctionDef) and node.name == "chunked_causal_loss")
        reports = [node for node in ast.walk(loss_fn) if isinstance(node, ast.Call)
                   and isinstance(node.func, ast.Name) and node.func.id == "print"]
        checks.append((f"{label}: the loss announces which path it took",
                       any("loss path" in ast.dump(node) for node in reports)
                       and "_LOSS_PATHS_REPORTED" in path.read_text(encoding="utf-8")))
    # Both copies must carry the same single-device memory guard.
    for label, module in (("script", script), ("cell", cell)):
        checks.append((f"{label}: the guard helpers exist",
                       all(callable(getattr(module, name, None)) for name in
                           ("budget_bytes", "predicted_need", "affordable",
                            "pick_rung", "probe_and_measure"))))

    # The 2026-11-06 OOM asked for 336 MiB while 746 MiB sat reserved-but-
    # unallocated, so two things have to stay true of both copies: the allocator
    # is told to grow cached segments instead of leaving holes, and a rung's
    # peak counts what the allocator RESERVED, not only what it handed out.
    for label, path in (("script", ROOT / "training" / "train_lora_sft.py"),
                        ("cell", ROOT / "notebooks" / "cells" / "train_lora_sft.py")):
        text = path.read_text(encoding="utf-8")
        checks.append((f"{label}: expandable segments are requested before any CUDA init",
                       "PYTORCH_CUDA_ALLOC_CONF" in text
                       and "expandable_segments:True" in text
                       and text.index("PYTORCH_CUDA_ALLOC_CONF") < text.index("import torch")))
        checks.append((f"{label}: a rung's peak is measured in reserved bytes too",
                       "max_memory_reserved()" in text))

    # The probe must be proportional, and far below the 1 GiB blanket that
    # rejected good rungs.
    class Adapter:
        def __init__(self, n):
            self.p = types.SimpleNamespace(numel=lambda: n, requires_grad=True)

        def parameters(self):
            return [self.p]

    # This adapter's real need is ~110 MB (10 bytes/param), so the 256 MiB
    # floor is what applies -- 2.3x margin, versus the 1 GiB blanket that
    # rejected good rungs. Above the floor it must scale with the adapter.
    checks.append(("optimizer headroom floors at 256 MiB for this adapter",
                   script.optimizer_headroom_bytes(Adapter(10_956_800)) == 256 * 1024 ** 2))
    checks.append(("optimizer headroom scales above the floor",
                   script.optimizer_headroom_bytes(Adapter(50_000_000)) == 500_000_000
                   and script.optimizer_headroom_bytes(Adapter(50_000_000)) < 1024 ** 3))

    # The stock-loss call must be gone from the probe path: model(**batch)
    # WITH labels is what materialized full fp32 logits inside the forward.
    for label, path in (("script", ROOT / "training" / "train_lora_sft.py"),
                        ("cell", ROOT / "notebooks" / "cells" / "train_lora_sft.py")):
        other = ast.parse(path.read_text(encoding="utf-8"))
        text = path.read_text(encoding="utf-8")
        probe_src_all = "".join(
            ast.get_source_segment(text, node) or "" for node in other.body
            if isinstance(node, ast.FunctionDef) and node.name in ("preflight", "_probe_rung"))
        checks.append((f"{label}: the probe path forwards without labels",
                       "model(**batch)" not in probe_src_all))

    # v14's ladder failed EVERY rung with "index is on cpu, different from
    # other tensors on cuda:N": the parking step had put the vision tower on
    # CPU, and model.device (peft reports a parameter's device -- the tower's,
    # which is first) then staged the batch on CPU while embed_tokens sat on
    # cuda. The batch device must come from the input embedding, so it cannot
    # be reordered out from under us by an offload.
    cuda3 = types.SimpleNamespace(type="cuda", index=3)

    class TowerFirstModel:
        """peft-shaped: `device` reports the parked tower, hence cpu."""

        device = types.SimpleNamespace(type="cpu")

        def __init__(self, embedding_device):
            self.emb = types.SimpleNamespace(weight=types.SimpleNamespace(device=embedding_device))

        def get_input_embeddings(self):
            return self.emb

        def parameters(self):
            return iter([])

    class NoEmbeddingGetter:
        def __init__(self, devices):
            self._devices = devices

        def parameters(self):
            return iter([types.SimpleNamespace(device=d) for d in self._devices])

    fake = fake_torch([])
    fake.cuda.is_available = lambda: True
    with patch.dict(sys.modules, {"torch": fake}):
        checks.append(("staging device ignores the parked tower's cpu device",
                       script.staging_device(TowerFirstModel(cuda3)) is cuda3))
        checks.append(("staging device falls back to a cuda parameter",
                       script.staging_device(NoEmbeddingGetter(
                           [types.SimpleNamespace(type="cpu"), cuda3])) is cuda3))
        # The old `or torch.device('cuda:0')` fallback would have pinned every
        # rank but the first to GPU 0; it must follow the local rank instead.
        checks.append(("staging device fallback follows the local rank",
                       script.staging_device(NoEmbeddingGetter([]))
                       == ("device", "cuda", 2)))

    for label, path in (("script", ROOT / "training" / "train_lora_sft.py"),
                        ("cell", ROOT / "notebooks" / "cells" / "train_lora_sft.py")):
        src = path.read_text(encoding="utf-8")
        checks.append((f"{label}: preflight asks the embedding for the device",
                       "staging_device(model)" in src and 'model, \"device\"' not in src
                       and "model, 'device'" not in src))

    # Numeric proof of the chunked head path: the loss must equal stock
    # semantics (shift by one, ignore_index -100, mean over the masked
    # tokens). A wrong shift still prints a plausible loss on Kaggle, so this
    # is the only place it can be caught.
    checks.extend(numeric_loss_checks(script))
    checks.extend(numeric_loss_checks(cell))

    # A checkpoint from an earlier recipe must never reach Trainer.train(). The
    # 2026-10-11 Cell F run resumed checkpoint-13 -- the pre-diet rank-16,
    # 7-projection adapter a previous session left in /kaggle/working -- into
    # the rank-8 q/v model, and died inside peft's load_state_dict with ~400
    # "size mismatch for ... lora_A.default.weight" lines, after the ladder had
    # already spent its probes and a full model load.
    other_recipe = {
        "r": 16,
        "lora_alpha": 32,
        "target_modules": sorted(["q_proj", "k_proj", "v_proj", "o_proj",
                                  "gate_proj", "up_proj", "down_proj"]),
    }
    for label, module in (("script", script), ("cell", cell)):
        rank = getattr(module, "RANK", 8)   # the script's equivalent is arg --rank, default 8
        recipe = module.lora_recipe(rank)
        checks.append((f"{label}: the recipe is what peft records for this run",
                       recipe == {"r": rank, "lora_alpha": rank * 2,
                                  "target_modules": ["q_proj", "v_proj"]}))
        def stamp(checkpoint: Path, config: dict) -> None:
            checkpoint.mkdir()
            (checkpoint / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")

        mine = {"r": rank, "lora_alpha": rank * 2,
                "target_modules": sorted(module.TARGET_MODULES)}

        # The session that died: the NEWEST checkpoint is from another recipe.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stale = root / "checkpoint-40"
            stamp(stale, other_recipe)
            better = root / "checkpoint-27"
            stamp(better, mine)
            picked, refused = module.resumable_checkpoint(root, recipe)
            checks.append((f"{label}: a checkpoint from another recipe is refused",
                           Path(picked or "") == better and len(refused) == 1
                           and "r=16" in refused[0]))
            checks.append((f"{label}: the refused checkpoint is moved, not deleted",
                           not stale.exists()
                           and (root / "stale_checkpoints" / "checkpoint-40"
                                / "adapter_config.json").exists()))
            again, nothing_refused = module.resumable_checkpoint(root, recipe)
            checks.append((f"{label}: the newest usable checkpoint is the resume point",
                           Path(again or "") == better and nothing_refused == []))

        # A usable checkpoint older than a stale one: pick it and touch nothing.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            newest = root / "checkpoint-40"
            stamp(newest, mine)
            older_stale = root / "checkpoint-13"
            stamp(older_stale, other_recipe)
            picked, refused = module.resumable_checkpoint(root, recipe)
            checks.append((f"{label}: a stale checkpoint below the winner is left alone",
                           Path(picked or "") == newest and refused == []
                           and older_stale.exists()))

        # Nothing usable: no config at all, a different alpha, an unparsable one.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "checkpoint-5").mkdir()          # no adapter_config.json at all
            nine = root / "checkpoint-9"
            stamp(nine, {"r": rank, "lora_alpha": rank * 4,
                         "target_modules": sorted(module.TARGET_MODULES)})
            reason = module.lora_config_mismatch(nine, recipe)
            broken = root / "checkpoint-11"
            broken.mkdir()
            (broken / "adapter_config.json").write_text("not json", encoding="utf-8")
            checks.append((f"{label}: a missing or unreadable config is refused, not raised",
                           module.lora_config_mismatch(root / "checkpoint-99", recipe) is not None
                           and module.lora_config_mismatch(broken, recipe) is not None))
            picked, refused = module.resumable_checkpoint(root, recipe)
            checks.append((f"{label}: another alpha is refused too",
                           picked is None and len(refused) == 3
                           and any("lora_alpha" in line for line in refused)
                           and "lora_alpha" in (reason or "")))
    # ...and both copies must actually route the resume through it, with the
    # recipe printed so the log states which adapter a session trains.
    for label, path, call, alpha in (
        ("script", ROOT / "training" / "train_lora_sft.py",
         "resumable_checkpoint(out_dir, recipe, fingerprint)", "lora_alpha=rank * 2"),
        ("cell", ROOT / "notebooks" / "cells" / "train_lora_sft.py",
         "resumable_checkpoint(checkpoint_dir, lora_recipe(RANK), fingerprint)", "lora_alpha=RANK * 2"),
    ):
        src = path.read_text(encoding="utf-8")
        checks.append((f"{label}: the resume goes through the recipe check",
                       call in src and "checkpoint = newest_checkpoint(" not in src))
        checks.append((f"{label}: the recipe is printed and matches the loader",
                       "lora recipe" in src and alpha in src))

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
