#!/usr/bin/env python3
"""Stage 1 (SFT): train a LoRA adapter on the gold patches in sft_train.jsonl.

Why this file exists
--------------------
The competition's shipped checkpoint is `gemma-4-31b-it-qat-w4a16-ct`, a
compressed-tensors W4A16 file that no peft/QLoRA loader accepts. That blocks
*training on that file*, not shipping: vLLM loads a LoRA adapter on top of the
quantized base at serving time, so the adapter may be trained against the
normal (non-quantized) sibling of the same model, which has identical layer
names and dimensions.

Training uses one supported base: the attached 4-bit
`mitahi1810/gemma-4-31b-it-unsloth-bnb-4bit` Kaggle dataset. It matches the
served model's layer shapes and the SFT data's chat template; on an offline L4
session it must be attached, not downloaded into `/kaggle/working` (19.08 GB
of model shards versus a 19.5 GB cap). The loader and data finders are fixed to
this local base so a fallback cannot trigger an extra remote download.


Hardware: 31B QLoRA needs about 22 GB of VRAM. A single Kaggle L4 (24 GB, the
accelerator this competition hands out) fits it; an RTX 5070 Ti (16 GB) does
not. Small Gemma variants (E2B/E4B/12B) train on 16 GB but produce an adapter
whose matrix shapes do not match the 31B base, so those are learning exercises,
not shippable artifacts.

Checkpointing / resume
----------------------
Kaggle caps a session (about 9-12 h) and the weekly GPU quota (about 30 h), and
a new session starts from scratch, so progress must live on disk:

    --out-dir /kaggle/working/lora_out   # persists as notebook output (<=20 GB)
    --save-steps 25 --resume             # continue in a later session

`--resume` continues from the newest `checkpoint-*` directory under `--out-dir`
whose own `adapter_config.json` matches the recipe this run trains. A checkpoint
# Kaggle L4 sessions expose four GPUs; this cell trains on one. The Trainer
# divided its step math by the visible devices: 181 rows over 1 x 8 x 4 is 6
# optimizer steps per epoch, and v36's four-epoch run stopped after 24 updates
# where the cell printed 92. Pin the device before torch initialises CUDA, so
# the step count and the cosine schedule are the ones the cell planned.
import os

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')

from an earlier revision is not resumable at all - peft's load_state_dict raises
on every mismatched lora_A/lora_B shape - which is how the 2026-10-11 Cell F run
died AFTER the ladder had spent its probes and a model load: checkpoint-13 in
that session's `/kaggle/working` held the pre-diet rank-16, 7-projection adapter
while the run trained rank 8 over q/v. Such a checkpoint is moved to
`<out-dir>/stale_checkpoints/` (the bytes are usually the only copy) and the run
starts fresh, out loud. For the current 181 examples at one epoch,
checkpointing is usually unnecessary - the whole job should finish well inside a
single session.

Usage
-----
    python training/train_lora_sft.py                  # train all examples (GPU)
    python training/train_lora_sft.py --resume         # continue after a restart

Output: `<out-dir>/final_adapter/` containing `adapter_model.safetensors` and
`adapter_config.json`, i.e. exactly what `submission/adapters/<slot>/` needs.

Sequence budget
---------------
With the default 8192-token sequence budget, `build_sequence` left-truncates
the prompt when needed, keeping BOS and the full assistant turn (the loss
target). The run log reports how many examples needed prompt truncation. The
L4 preflight chooses the largest rung that fits; do not raise the limit
speculatively, since longer sequences increase memory use.

One training backend
--------------------
The Gemma 4 QLoRA run uses plain transformers + peft + bitsandbytes, loading the
attached 4-bit base once. The retired four-process DDP route loaded several
copies and spent about 3h20 for roughly 9 minutes of training, so it is gone.
Checkpoints live under `<out-dir>/torch`.

This script mirrors `notebooks/cells/train_lora_sft.py` (Cell F of the Kaggle
notebook); keep the two in step.

NOT VERIFIED IN THIS REPO: this machine has no torch, so the script is
syntax-checked only. The one genuinely uncertain piece is how the harness's
`gemma4` tool-call parser spells an assistant tool call; `--tools-json` can
supply the real tool schema once a trace log shows it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

# Fragmentation is memory this run cannot use: the 2026-11-06 OOM died asking
# for 336 MiB while 746 MiB sat reserved-but-unallocated on the card -- enough
# bytes in total, none of them in a block torch could reuse. expandable_segments
# lets a cached block grow into its neighbours instead. It only counts if it is
# set before the first CUDA allocation, which is why it lives here at module
# scope rather than next to the trainer; setdefault leaves an image that
# already exports its own value alone.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = REPO_ROOT / "training" / "data" / "sft_train.jsonl"
DEFAULT_OUT = REPO_ROOT / "training" / "out"
MODEL_DATASET = "mitahi1810/gemma-4-31b-it-unsloth-bnb-4bit"
# sha256 of chat_template.jinja in the served competition checkpoint
# (gemma-4-31b-it-qat-w4a16-ct) - and, byte for byte, in the Kaggle dataset this
# cell is meant to load. The template fixes the tokenization and the loss mask,
# so a mount carrying a different one deserves a warning.
SERVED_TEMPLATE_SHA256 = "94899c0f917d93f6fe81c95744d1e8ddab2d21d39228d2e4aec1fb2a25bff413"

# Overridable so the input finders can be exercised off-Kaggle.
INPUT_DIR = Path(os.environ.get("SFT_INPUT_DIR", "/kaggle/input"))

# Rungs the preflight descends when a full-length forward does not fit. The
# cross-entropy loss is the memory wall at this vocab size: stock transformers
# (4.x through 5.19) never chunks it -- ForCausalLMLoss does logits.float()
# on the whole [B, S, V] tensor (src/transformers/loss/loss_utils.py), a
# ~V*seq*4*3-byte transient that OOMs a 22 GiB L4 at EVERY rung once the
# loaded baseline is ~21.6 GiB (log 2026-10-11: even seq 512 died trying to
# allocate 22 MiB). So neither preflight nor training uses the stock loss:
# chunked_causal_loss forwards without labels (bf16 logits, no float upcast)
# and runs float cross-entropy 256 rows at a time. The remaining wall is the
# bf16 logits themselves (~V*seq*2 bytes: 4.3 GiB at 8192), which is what the
# ladder now probes. Each OOM rung aborts seconds in, so the ladder costs
# seconds per rung -- not a 15-minute session per guess.
# Rungs, walked SMALLEST FIRST and never probed above what the budget can hold
# (see rung_order). The spacing is the point: the v18 log measured the cost
# directly, and it is per TOKEN in the step, ~2.09 MB, at batch 1:
#
#   seq 512 -> 1024 meant 1.21 GiB -> 2.28 GiB of peak above the 16.77 GiB base
#
# That is three bf16 [seq, 5376] tensors per position -- the checkpointed block
# inputs, the embedding output and the text backbone's last hidden state, each
# 63 x 5376 x 2 = 661 KiB -- plus the fp32 [seq, 5376] every RMSNorm builds
# inside each recomputed block (transformers' GemmaRMSNorm upcasts, and that
# cast is kept for backward). ~2.05 MB/token predicted, 2.09 measured.
#
# The budget is one number: 22.03 GiB card, 16.75 model, ~0.43 CUDA/NCCL
# context, leaving 4.85 GiB -- about 2 200 tokens per step, however they are
# split: batch 2 at 1024 costs what batch 1 at 2048 does.
#
#   rung   need (batch 1)   verdict
#   512    1.2G             fits
#   1024   2.3G             fits
#   1280   2.8G             fits
#   1536   3.3G             fits
#   1792   3.9G             fits   <- the largest rung inside 90% of the budget
#   2048   4.4G             the guard refuses it: 0.4 GiB left is not a margin
#   4096   8.7G             no
#   8192  17.1G             no
#
# The v16 log's numbers (0.94 / 2.21 / 4.85 GiB at 1024 / 2048 / 4096, read as
# "1.29 MB per token") were an artifact of the descending ladder: every one of
# those rungs started on a card the previous failure had already poisoned, so
# the deltas were the leak, not the rung's peak. The clean measurement is 60%
# higher, which is why 2048 has to be refused too -- and why no memory trick
# reaches 8192 on this card at 2 MB per token.
LADDER = [512, 1024, 1280, 1536, 1792, 2048, 2560, 3072, 3584, 4096, 6144, 8192]

# Fraction of the free budget a rung's predicted peak may use. The prediction is
# a two-point line through rungs this session measured itself, so it carries the
# batch size, the loss path and the dtype of what is really being run; 10%
# covers the line's error (2%) plus what a probe cannot see -- the optimizer's
# persistent state and Trainer overhead, ~0.16 GiB. Being wrong is asymmetric: a
# probe that fails holds its graph and shrinks the budget every later rung is
# measured against.
RUNG_SAFETY = 0.90

# The probe measures a forward+backward. Trainer's step allocates more than that,
# and the 2026-11-06 v30 run measured both at the same rung: probe 4.09 GiB above
# baseline at seq 1792, then the first real step holding 21.36 GiB with a 448 MiB
# request failing -- 5.06 GiB, 0.97 more than the probe ever touched. Optimizer
# state, the accumulation window and the backward's recompute buffers are inside
# Trainer and cannot exist before Trainer does, so no probe can see them. The gap
# is therefore carried as a reserve: a rung is affordable only if its MEASURED
# peak plus this fits the budget. 1.5 GiB is the measured 0.97 with margin.
TRAINER_STEP_RESERVE = int(1.5 * 1024 ** 3)

# What the Trainer's own step costs ABOVE this ladder's probe, measured once:
# v31 probed 1280 at 2.91 GiB and its first real step reached 4.85 before
# dying on a 64 MiB request with the card full. The probe cannot see the
# accumulation window, the optimizer or the Trainer's input staging, so the
# gap is a constant here and a measurement in the rehearsal below. It decides
# one thing only: whether a rehearsal is worth spending a step on.
# v34 measured the real cost instead of trusting a constant: the rehearsal at
# seq 1024 reached 4.92 GiB above its baseline before a 64 MiB request failed,
# against a probe that cleared 2.35 GiB - so the step's overhead there is at
# least 2.57 GiB, not the 1.94 GiB v31 measured at 1280. Budgeting the larger
# figure is what lets a fresh session skip 1024 by arithmetic instead of
# discovering it with an OOM, and rehearse the rung whose step really fits.
TRAINER_STEP_OVERHEAD = int(2.60 * 1024 ** 3)

# Room a predicted step must leave before the rehearsal is attempted. The
# 1280 attempt predicted 4.85 GiB against 4.88 GiB free and died, which is
# what a knife edge looks like from the inside.
REHEARSAL_MARGIN = int(0.5 * 1024 ** 3)

# Logits rows per cross-entropy chunk. The v15 ladder failed by 10 MiB at 8192
# and 60 MiB at 4096, and the allocations it died on were 256 and 512 MiB --
# this chunk's float32 form plus the log_softmax cross_entropy builds from it.
# 64 rows makes that transient ~64 MiB instead of ~256 MiB, which is the whole
# miss plus margin; the cost is 4x more head calls against the 2.6 GiB tied
# embedding, a few minutes over a 100-sequence run. Memory is the binding
# constraint here, so it wins over time.
LOSS_CHUNK = 64

# Bumped on every behavior change and printed at startup: the Kaggle log is
# the only window into which script revision a session actually ran (dataset
# attachments pin a version, so a re-run can silently execute stale code -
# exactly what happened when a v9 session re-ran after v10 was published).
SCRIPT_REVISION = "v37-one-device"

# q_proj+v_proj only (the original LoRA recipe): the v11 ladder died inside
# the FORWARD at every rung with the full 7-projection rank-16 adapter
# (122M fp32 params+grads ≈ 1 GiB on a ~21.6 GiB baseline), so the static
# footprint itself must shrink. q/v at rank 8 is ~17M params; every name is
# still inside the served base, so the adapter loads at inference unchanged.
TARGET_MODULES = ["q_proj", "v_proj"]

# TARGET_MODULES as bare suffixes also match the vision tower's attention/MLP
# projections (1152x1152, wrapped in Gemma4ClippableLinear around a Linear4bit).
# Stock peft dispatches on the wrapper instance and raises ValueError:
# "Target module Gemma4ClippableLinear(...) is not supported" before any training
# step (first live DDP attempt 2, log 2026-10-10 22:38). The SFT data is text-only,
# so the vision tower has no gradients to train anyway - exclude it at injection
# time instead of pruning its zeroed tensors out of the adapter afterwards
# (scripts/prune_adapter.py was the post-hoc fix for the Unsloth path's same
# byproduct, and vLLM 0.19.1 rejects all its keys outright). peft >= 0.14 checks
# exclude_modules BEFORE target matching (tuners/tuners_utils.py
# check_target_module_exists), and a string is a regex matched with re.fullmatch
# against the full module name, which is what catches the tower's descendants.
EXCLUDE_MODULES = r".*\b(vision_tower|multi_modal_projector)\b.*"


def load_examples(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_tools(path: Path | None) -> list[dict] | None:
    """Tool schema for apply_chat_template; None leaves the template default."""
    if path is None:
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "tools" in payload:
        payload = payload["tools"]
    return payload


def find_local_model() -> Path | None:
    """Find the attached base; never silently download an 18 GB fallback.

    L4 sessions have Internet disabled, so the supported base must be mounted
    in INPUT_DIR (Cell F in the notebook follows the same rule).
    """
    override = os.environ.get("SFT_MODEL_DIR")
    if override and (Path(override) / "config.json").exists():
        return Path(override)
    for config in sorted(INPUT_DIR.glob("**/config.json")):
        parent = config.parent
        if not (parent / "tokenizer_config.json").exists():
            continue
        if not any(parent.glob("*.safetensors")):
            continue
        try:
            meta = json.loads(config.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if "Gemma" in " ".join(meta.get("architectures") or []):
            return parent
    return None


# ---------------------------------------------------------------------------
# sequence building
# ---------------------------------------------------------------------------


def report_base_dir(model_dir: Path) -> None:
    """Print the staged shards and the chat template digest for the run log.

    Cheap stdlib check, no torch. A truncated mount and a template that is not
    the one the SFT data was rendered with are the two ways an attached base
    silently trains the wrong thing, so say what was mounted out loud.
    """
    index = model_dir / "model.safetensors.index.json"
    if index.exists():
        try:
            weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        except (OSError, ValueError, KeyError):
            weight_map = {}
        for name in sorted(set(weight_map.values())):
            shard = model_dir / name
            size = f"{shard.stat().st_size / 2**30:.2f} GiB" if shard.exists() else "MISSING"
            print(f"    shard {name}: {size}")
    template = model_dir / "chat_template.jinja"
    if not template.exists():
        print("    note: no chat_template.jinja here; the tokenizer supplies the template")
        return
    digest = hashlib.sha256(template.read_bytes()).hexdigest()
    print(f"    chat_template.jinja: {template.stat().st_size} B sha256 {digest}")
    if digest == SERVED_TEMPLATE_SHA256:
        print("    template matches the served competition checkpoint")
    else:
        print("    WARNING: template differs from the served competition checkpoint;")
        print("             tokenization and loss mask may not match what gets scored")


def _assistant_span(prompt_ids: list[int], full_ids: list[int]) -> int:
    """Length of the shared prefix; the assistant turn starts right after it.

    apply_chat_template is deterministic, so rendering the conversation with
    and without the final assistant turn must agree on the prompt prefix.
    """
    n = 0
    for a, b in zip(prompt_ids, full_ids):
        if a != b:
            break
        n += 1
    return n


def _as_parts(value):
    """Wrap a plain-string message body as a single text content part.

    FastModel.from_pretrained hands back Gemma 4's *processor*, and its
    apply_chat_template pre-scans every message for visual content:

        visuals = [c for c in message["content"] if c["type"] in ("image", "video")]

    A string body makes that loop walk the characters and index each one with
    "type", which is the `TypeError: string indices must be integers` a Kaggle
    run hit. The Gemma 4 chat template takes both shapes (it branches on
    `content is string` and `content is sequence`), so one text part renders the
    same prompt.

    Measured against the real chat_template.jinja over all training examples: the
    parts form is identical except for ONE extra space after the system turn,
    because the template's sequence branch does `item['text'] | trim + ' '`.
    That space sits in the masked prompt, so it never touches the loss.
    """
    return [{"type": "text", "text": value}] if isinstance(value, str) else value


def _chat_messages(messages: list[dict]) -> list[dict]:
    """Copy `messages`, rewriting every string body as a text part."""
    out = []
    for message in messages:
        message = dict(message)
        if "content" in message:
            message["content"] = _as_parts(message["content"])
        out.append(message)
    return out


def _ids(result) -> list[int]:
    """apply_chat_template returns a plain list here, or a BatchEncoding elsewhere.

    Why this exists: transformers' BatchEncoding IS a dict, so bare `list(x)`
    then yields the KEYs ('input_ids', 'attention_mask'), not token ids. With
    those 2-element "sequences" the prompt render and the full render compare
    equal over their entire shared prefix, build_sequence() raised "empty
    assistant continuation" on every example and the fourth
    Cell D attempt died with 'no trainable sequences with this tokenizer'
    (log 2026-10-10 23:19). The notebook cell has normalized via this helper
    since that same mode was first hit; the standalone script never got it
    because no session had reached sequence building until the model-loading
    bugs were fixed first.
    """
    if isinstance(result, dict):
        return list(result["input_ids"])
    if hasattr(result, "input_ids"):
        return list(result.input_ids)
    return list(result)


def _render(tokenizer, messages: list[dict], add_generation_prompt: bool,
            tools: list[dict] | None = None) -> list[int]:
    """apply_chat_template that works for a processor and for a bare tokenizer."""
    kwargs = {"tokenize": True, "add_generation_prompt": add_generation_prompt}
    if tools:
        kwargs["tools"] = tools
    try:
        return _ids(tokenizer.apply_chat_template(_chat_messages(messages), **kwargs))
    except (TypeError, KeyError):
        # No parts-based renderer: retry on the text tokenizer behind the
        # processor, which renders the same template without the visual pass.
        engine = getattr(tokenizer, "tokenizer", None)
        if engine is None or engine is tokenizer:
            raise
        return _ids(engine.apply_chat_template(messages, **kwargs))


def build_sequence(example: dict, tokenizer, tools: list[dict] | None, max_len: int):
    """Tokenise one example into input_ids plus labels masked to the answer.

    Only the assistant turn contributes to the loss: the system/user prompt is
    context (labels -100), which is what an agent policy actually needs to learn
    (the shape of the tool calls), not a restatement of the task.

    When the rendered sequence exceeds max_len the PROMPT is cut at the front,
    not the assistant turn at the tail. The old right-truncation heroically ate
    exactly the tokens the loss falls on: measured over the exported set the
    tail was the assistant turn, and it was cut (fully or partly) on the long
    examples - the same ones, the big gold patches, that carry most of the
    signal. Left-truncation keeps BOS at index 0 and the whole tail instead, so
    the loss target survives every example. The returned row carries
    `prompt_truncated` so the run log can count how often it fired; nothing is
    skipped for length unless the assistant turn itself is empty.
    """
    messages = example["messages"]
    if not messages or messages[-1].get("role") != "assistant":
        raise ValueError(f"{example.get('id')}: last message is not the assistant turn")

    prompt_ids = _render(tokenizer, messages[:-1], add_generation_prompt=True, tools=tools)
    full_ids = _render(tokenizer, messages, add_generation_prompt=False, tools=tools)

    start = _assistant_span(prompt_ids, full_ids)
    if start >= len(full_ids):
        raise ValueError(f"{example.get('id')}: empty assistant continuation")

    n = len(full_ids)
    if n <= max_len:
        input_ids, assistant_start, truncated = full_ids, start, False
    else:
        # Drop the head of the prompt: keep index 0 (BOS) and the entire tail.
        # Element full_ids[j] for j >= drop+1 moves to j - drop, so the assistant
        # turn that started at `start` now starts at max(start - drop, 1)
        # (index 0 is BOS and stays masked whatever happened to the prompt).
        drop = n - max_len
        input_ids = [full_ids[0]] + full_ids[drop + 1:]
        assistant_start = max(start - drop, 1)
        truncated = True

    labels = list(input_ids)
    for i in range(min(assistant_start, len(labels))):
        labels[i] = -100
    if all(l == -100 for l in labels):
        raise ValueError(f"{example.get('id')}: no assistant tokens fit max_seq_len={max_len}")
    return {"input_ids": input_ids, "labels": labels, "id": example.get("id"),
            "prompt_truncated": truncated}


class SequenceDataset:
    """Minimal torch Dataset wrapper (kept dependency-free for py_compile)."""

    def __init__(self, rows: list[dict]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        return self.rows[idx]


def make_collator(pad_token_id: int):
    """Right-pad input_ids and labels (-100 for padding) to the batch max."""
    import torch

    def collate(batch: list[dict]) -> dict:
        width = max(len(row["input_ids"]) for row in batch)
        input_ids, labels, attn = [], [], []
        for row in batch:
            pad = width - len(row["input_ids"])
            input_ids.append(row["input_ids"] + [pad_token_id] * pad)
            labels.append(row["labels"] + [-100] * pad)
            attn.append([1] * len(row["input_ids"]) + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
        }

    return collate


# ---------------------------------------------------------------------------
# model loading
# ---------------------------------------------------------------------------


def load_tokenizer(model_path: Path):
    """Load the attached tokenizer and apply its explicit chat template."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    template = model_path / "chat_template.jinja"
    if template is not None and template.exists():
        raw = template.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        tokenizer.chat_template = raw.decode("utf-8")
        print(f"chat template: {len(raw)} B sha256 {digest}")
        if digest != SERVED_TEMPLATE_SHA256:
            print("  WARNING: template differs from the served competition checkpoint")
    elif getattr(tokenizer, "chat_template", None) is None:
        print("WARNING: no chat template available, so the SFT data cannot be reproduced")
    return tokenizer


def prepare_light(model):
    """Freeze + gradient-checkpoint prep WITHOUT peft's blanket fp32 upcast.

    prepare_model_for_kbit_training() casts EVERY fp16/bf16 parameter to
    fp32 (peft/src/peft/utils/other.py; no argument skips it). On this base
    the unquantized embed_tokens + lm_head are 262144 x 2560 each (~1.3 GiB
    bf16 -> 2.6 GiB fp32, plus the bf16 original still live during the
    cast): the first live DDP attempt died exactly there on every rank -
    'OutOfMemoryError: Tried to allocate 5.25 GiB' on a 22 GiB L4 with
    17.5 GiB resident (log 2026-10-10 20:54). Nothing LoRA trains is among
    those weights, so the cast bought nothing but the OOM.

    What QLoRA actually needs for numerical stability - frozen base
    (requires_grad=False everywhere) and fp32 NORM weights - is done here,
    the way the peft authors patch it back by hand elsewhere:

        model.gradient_checkpointing_enable(...)
        model.enable_input_require_grads()
        get_peft_model(model, LoraConfig(...))          # freezes + adds adapters

    Norm weights are tiny (~100 MB all layers), so upcasting only those
    keeps the base within the single-L4 budget the header promises.
    """
    import torch

    for param in model.parameters():
        param.requires_grad = False
    norms = [n for n, p in model.named_parameters()
             if p.dtype in (torch.float16, torch.bfloat16) and "norm" in n.lower()
             and p.__class__.__name__ != "Params4bit"]
    for name in norms:
        model.get_parameter(name).data = model.get_parameter(name).data.to(torch.float32)
    print(f"prepare_light: upcast {len(norms)} norm weights to fp32; frozen everything "
          "else untouched (peft's blanket fp32 cast of the frozen embeddings is "
          "what OOMed the first DDP attempt)")
    return model


def _ensure_checkpointing(model):
    """Enable gradient checkpointing on the model and its text submodules.

    The v11 ladder died inside the FORWARD with the same allocs as the stock
    run, which should not happen with checkpointing active -- so either it
    never engaged on this multimodal model or the peak is elsewhere. Enabling
    is idempotent and every call below is a guarded, documented transformers
    API; the printed flag tells the log which case this session is in.
    """
    for candidate in (model, getattr(model, "base_model", model)):
        enable = getattr(candidate, "gradient_checkpointing_enable", None)
        if callable(enable):
            enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    holder = getattr(model, "base_model", model)
    for name in ("language_model", "model", "text_model"):
        enable = getattr(getattr(holder, name, None), "gradient_checkpointing_enable", None)
        if callable(enable):
            try:
                enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except Exception:  # noqa: BLE001 - best effort; the print reports
                pass
    print(f"gradient checkpointing: {getattr(model, 'is_gradient_checkpointing', 'unknown')}")
    return model


def load_torch_model(model_path: Path, rank: int):
    """Load the attached 4-bit base once through transformers + peft + bitsandbytes."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    source = str(model_path)
    meta = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    quant = dict(meta.get("quantization_config") or {})
    if quant.get("load_in_4bit") is not True:
        raise RuntimeError(
            f"the attached base has no 4-bit quantization_config (keys: {sorted(quant)}); "
            "refusing to download or load a different model")
    # fp16 compute overflows on Gemma 4 activations, so force bf16. Everything
    # else comes from this attached checkpoint's quantisation config.
    quant["bnb_4bit_compute_dtype"] = "bfloat16"
    quant.pop("quant_method", None)
    print(f"quantisation from the mount: {quant}")
    quant = BitsAndBytesConfig(**quant)

    # One GPU, not four: the 4-bit model is ~16.9 GiB and fits a single 22 GiB
    # L4, so device_map="auto" sharded it "across 4 device(s)" for no capacity
    # gain and paid a hand-off per layer per step (638 s/step, 2026-10-27).
    device_map = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(
        source, quantization_config=quant, device_map=device_map)
    devices = {str(p.device) for p in model.parameters()}
    print(f"loaded as {type(model).__name__} across {len(devices)} device(s)")
    model = prepare_light(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=rank,
        lora_alpha=rank * 2,
        lora_dropout=0.0,
        bias="none",
        target_modules=TARGET_MODULES,
        exclude_modules=EXCLUDE_MODULES,
        task_type="CAUSAL_LM",
    ))
    model = _ensure_checkpointing(model)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable parameters: {trainable:,}")
    print(f"lora recipe: r={rank} alpha={rank * 2} targets={sorted(TARGET_MODULES)}"
          "  -> a checkpoint-* is only resumable by this same recipe")
    # Table first (everything the loader installed), then the park (what is
    # actually left on the GPU), so the two lines cannot be read as agreeing.
    report_params(model, "after load")
    park_vision_tower(model)
    report_memory("after load")
    print(f"batch staging device: {staging_device(model)}")
    backbone, _ = _logit_head(model)
    print("chunked-head loss path (load-time check): "
          + ("available" if backbone is not None else
             "UNAVAILABLE - the full forward will materialize all logits"))
    return model, load_tokenizer(model_path)



def rung_order(max_len: int) -> list[int]:
    """The rungs to try, smallest first, ending at max_len.

    Ascending, because a rung that fails AFTER its forward completes keeps that
    forward's checkpointed saved inputs and nothing frees them. v13 cleared
    frames with traceback.clear_frames() -- which skips a frame that is still
    executing -- and v16 cleared every frame in the chain directly, walked
    __cause__/__context__, zeroed grads and collected. The v16 log's memory
    lines came back bit-identical to v15 (16.75 / 16.76 / 19.34 / 20.63 / 21.27),
    so the holder is not a Python frame at all: it is the autograd graph of a
    partially executed backward, which lives below Python. Cleanup is therefore
    not a fix, it is a hope.

    Order is the fix. Descending pays that cost before every lower rung, which
    is exactly how three ladders "failed" all the way down to 512 on a 22 MiB
    allocation while the card had 4.9 GiB free. Ascending pays it at most once,
    on the LARGEST rung, and a failure there happens inside the forward -- at
    8192 the v16 log leaked ~10 MiB, versus 2.58 GiB when the forward had
    completed -- so every rung that could actually be used is measured against a
    large rung it probes -- and the guard (affordable/pick_rung) is what decides
    whether it probes at all. v17 walked into the 4096 rung to discover it did
    not fit, held 2.58 GiB for it, and then re-probed the winner into a budget
    that could no longer hold it, so a ladder that had already measured 3584
    ended at "no rung passed". A failure is only cheap inside the forward (~10
    MiB at 8192, versus the rung's whole saved set when the forward completed),
    so the ladder must not spend one to find its ceiling.
    """
    return sorted({rung for rung in LADDER if rung <= max_len} | {max_len})


def step_down_rung(measured: list[tuple[int, int]], current: int,
                   tried: list[str]) -> int | None:
    """The next rung worth trying, or None when the ladder is exhausted.

    None is also the answer after three attempts: each one costs a
    forward+backward on a card that is already ~96% full, and a fourth would
    only spend the session proving the same thing.
    """
    lower = [rung for rung, _ in measured if rung < current]
    if not lower or len(tried) >= 3:
        return None
    return max(lower)


def rehearsal_cap_path(out_dir: Path) -> Path:
    return Path(out_dir) / 'rehearsal_cap.txt'


def read_rehearsal_cap(out_dir: Path, fingerprint: str) -> int | None:
    """The rung a previous failed rehearsal capped this run to, when it applies.

    A rehearsal that dies mid-step can leave memory Python cannot return: v16
    cleared every frame in the exception chain and the allocator's numbers came
    back bit-identical, so the holder is the autograd graph of a partially
    executed backward, below Python. That is why a failure cannot step down in
    the same process - the next rung would be measured on a card that is already
    full, which is exactly how v32 blamed 1024 and 512 for one failure at 1280.
    A cap makes the retry a fresh process: re-running the cell costs one model
    load, a new session costs the session. The fingerprint keeps a cap written
    for another dataset from quietly shrinking a later run.
    """
    try:
        key, _, rung = rehearsal_cap_path(out_dir).read_text(
            encoding='utf-8').strip().partition(' ')
        return int(rung) if key == fingerprint else None
    except (OSError, ValueError):
        return None


def write_rehearsal_cap(out_dir: Path, fingerprint: str, rung: int) -> None:
    path = rehearsal_cap_path(out_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'{fingerprint} {rung}\n', encoding='utf-8')


def clear_rehearsal_cap(out_dir: Path) -> None:
    """A rehearsal that worked must not leave a cap behind for the next run."""
    try:
        rehearsal_cap_path(out_dir).unlink()
    except OSError:
        pass


def budget_bytes() -> int:
    """Bytes this rank can still allocate on its GPU.

    `mem_get_info` reports what the driver has free, which already excludes the
    blocks torch is caching, so those are added back: they are reusable without
    asking the driver for anything.
    """
    import torch

    free, _ = torch.cuda.mem_get_info()
    cached = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    return int(free) + int(max(0, cached))


def predicted_need(measured: list[tuple[int, int]], seq: int) -> int | None:
    """Extrapolate a rung's peak from the two largest rungs already measured.

    The cost is a line, not a step. The 2026-10-11 log's clean runs measured
    0.94 GiB at 1024, 2.21 at 2048 and 4.85 at 4096 -- ~1.29 MB per token -- so
    `saved + constant` over-reports 2048 by 1.3 GiB and calls 4096 a dead heat
    when it is 19 MiB short. The line predicts 4096 to within 2%, which is what
    the guard needs. None until two rungs are in: below that there is nothing to
    fit the line to.
    """
    if len(measured) < 2 or seq <= measured[-1][0]:
        return None
    (seq_a, need_a), (seq_b, need_b) = measured[-2], measured[-1]
    slope = (need_b - need_a) / (seq_b - seq_a)
    return int(need_b + slope * (seq - seq_b))


def affordable(measured: list[tuple[int, int]], seq: int, budget: int) -> bool:
    """Whether a forward+backward at `seq` can be attempted with `budget` bytes.

    A probe that fails holds its graph, so the ladder pays for the mistake in
    the memory it was trying to measure; RUNG_SAFETY is what keeps the decision
    off the knife edge (4096 misses by 19 MiB, which no margin can distinguish
    from fitting).
    """
    need = predicted_need(measured, seq)
    if need is None:
        return True  # nothing measured yet: the first rung is always worth probing
    return need + TRAINER_STEP_RESERVE <= RUNG_SAFETY * budget


def pick_rung(measured: list[tuple[int, int]], budget: int) -> int | None:
    """The largest rung a real forward+backward fit AND the budget still covers.

    No re-probing: every entry is a measurement already paid for, and a probe
    run now would change the memory it is being measured against.
    """
    for seq, need in reversed(measured):
        if need + TRAINER_STEP_RESERVE <= RUNG_SAFETY * budget:
            return seq
    return None


def staging_device(model):
    """Where this batch must live: the text embedding's device, never model.device.

    The v14 ladder died on EVERY rung with "Expected all tensors to be on the
    same device, but got index is on cpu, different from other tensors on
    cuda:N". park_vision_tower had just moved the tower to CPU, and peft's
    `device` property reports a parameter's device -- the tower's, because it
    is first in parameter order. So the batch was staged on CPU while
    embed_tokens sat on cuda, and the embedding's index_select rejected it.
    Ask the embedding instead: it is the module the failing op belongs to, and
    it cannot be reordered out from under us. The old `or cuda:0` fallback was
    wrong too -- it pinned every rank but the first to GPU 0.
    """
    import torch

    getter = getattr(model, "get_input_embeddings", None)
    if callable(getter):
        try:
            weight = getattr(getter(), "weight", None)
        except Exception:  # noqa: BLE001 - an exotic wrapper: fall through
            weight = None
        if weight is not None and weight.device.type != "cpu":
            return weight.device
    for param in model.parameters():
        if param.device.type == "cuda":
            return param.device
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def reclaim_exception(exc) -> None:
    """Drop every frame an exception chain keeps alive, so the graph dies with it.

    v14 called traceback.clear_frames() here and it could not work: clear_frames
    skips a frame that is still executing (it raises RuntimeError and swallows
    it), and the frame that held the autograd graph was the one calling it.
    preflight had `loss` among its locals, `loss.grad_fn` reached every
    checkpointed block, and each of those holds its block's saved input --
    measured, exactly one [seq, hidden] bf16 tensor per layer: +2.58 GiB after
    the 4096 rung (4096 x 5376 x 2 x 61 layers), +1.29 after 2048, +0.64 after
    1024. So a failed rung permanently ate the memory every later rung needed,
    and the ladder failed all the way down to 512 on a 22 MiB allocation.

    v14's log looked clean only because every rung died at batch.to(device)
    with a device error, before `loss` existed to pin anything.

    The frames are clearable now that the tensors live in _probe_rung(), which
    has returned by the time we get here. __cause__/__context__ frames are
    walked too: they are not reachable through tb_next.
    """
    seen: set[int] = set()
    pending = [exc]
    while pending:
        node = pending.pop()
        tb = getattr(node, "__traceback__", None)
        while tb is not None:
            frame = tb.tb_frame
            if id(frame) not in seen:
                seen.add(id(frame))
                try:
                    frame.clear()
                except (RuntimeError, ValueError):
                    pass  # still executing: only its caller can drop those refs
            tb = tb.tb_next
        for link in ("__cause__", "__context__"):
            nxt = getattr(node, link, None)
            if nxt is not None and nxt is not node:
                pending.append(nxt)


def _probe_rung(model, batch: dict) -> float:
    """One real training forward+backward, returning the loss.

    A separate function on purpose: its frame holds `loss`, the hidden states
    and the chunked loss's temporaries, so after it returns (or raises) those
    locals are no longer in a frame that reclaim_exception() has to skip.
    """
    import torch

    device = staging_device(model)
    batch = {k: v.to(device) for k, v in batch.items()}
    model.train()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = chunked_causal_loss(model, batch)
    value = float(loss.detach())
    if not torch.isfinite(loss.detach()):
        raise RuntimeError(f"the first-batch loss is {value}")
    loss.backward()
    torch.cuda.synchronize()
    if not any(p.grad is not None for p in model.parameters() if p.requires_grad):
        raise RuntimeError("backward produced no trainable gradients")
    _prove_optimizer_headroom(device, optimizer_headroom_bytes(model))
    return value


def preflight(model, batch: dict | None):
    """Run one real forward+backward before Trainer exists."""
    import gc

    import torch

    problem = None
    if batch is not None:
        report_memory("before forward")
        try:
            value = _probe_rung(model, batch)
            print(f"pre-flight: forward+backward loss {value:.4f}")
            report_memory("after backward + optimizer headroom")
        except Exception as exc:  # OOM and model-specific failures both reject this rung
            problem = f"{type(exc).__name__}: {exc}"
            reclaim_exception(exc)
    if model is not None:
        model.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()
    return problem


def probe_and_measure(model, batch: dict) -> tuple[str | None, int]:
    """preflight(), plus the peak this rung really needed, in bytes.

    That peak is what the guard predicts for every rung above this one, so it is
    measured around the real forward+backward, including optimizer headroom.

    RESERVED, not allocated. The 2026-11-06 OOM is why: training died asking for
    336 MiB with 746 MiB reserved-but-unallocated, and a peak read from
    memory_allocated() scores those fragments as free budget. Cached bytes are
    only free if a later allocation happens to fit one of the holes, which is
    exactly what that allocation just failed to do -- so peak reserved is the
    honest "what this rung costs". The allocated figure stays as a floor because
    preflight()'s empty_cache() is allowed to touch the accumulated stats.
    """
    import torch

    torch.cuda.reset_peak_memory_stats()
    allocated_baseline = int(torch.cuda.memory_allocated())
    reserved_baseline = int(torch.cuda.memory_reserved())
    problem = preflight(model, batch)
    allocated_need = int(torch.cuda.max_memory_allocated()) - allocated_baseline
    reserved_need = int(torch.cuda.max_memory_reserved()) - reserved_baseline
    return problem, max(0, allocated_need, reserved_need)


def step_memory_callback(TrainerCallback, steps: int = 2):
    """A Trainer callback that prints the allocator peak of its first steps.

    The ladder's number is a probe; this one is the Trainer's, and the difference
    between them is what TRAINER_STEP_RESERVE pays for. Printing it on every run
    makes the reserve checkable against a log instead of a remembered figure: the
    v30 run could only measure its gap because it died, and a run that survives
    should still say what it cost.
    """
    class _StepMemory(TrainerCallback):
        def __init__(self):
            self.baseline = None
            self.seen = 0

        def on_train_begin(self, args, state, control, **kwargs):
            import torch
            self.baseline = int(torch.cuda.memory_reserved())
            torch.cuda.reset_peak_memory_stats()
            return control

        def on_step_end(self, args, state, control, **kwargs):
            import torch
            self.seen += 1
            if self.baseline is not None and self.seen <= steps:
                peak = int(torch.cuda.max_memory_reserved()) - self.baseline
                print(f'  trainer step {state.global_step}: peak {peak / 1024 ** 3:.2f} GiB '
                      f'above baseline (the ladder reserved '
                      f'{TRAINER_STEP_RESERVE / 1024 ** 3:.2f} GiB for it)')
            return control

    return _StepMemory()


def build_rows(examples: list[dict], tokenizer, tools: list[dict] | None,
               max_len: int) -> tuple[list[dict], list[str], int]:
    """Build the rows at this exact rung; probe and Trainer use the same data."""
    rows, skipped, truncated = [], [], 0
    for example in examples:
        try:
            row = build_sequence(example, tokenizer, tools, max_len)
            truncated += bool(row.pop("prompt_truncated", False))
            rows.append(row)
        except ValueError as exc:
            skipped.append(str(exc))
    return rows, skipped, truncated


def preflight_batch(rows: list[dict], pad_token_id: int, batch_size: int = 1) -> dict:
    """The longest `batch_size` rows, so the probe IS the shape training runs.

    Every row is built at exactly this rung's length, so the batch's sequence
    length is the rung either way; the row COUNT is the part that has to match,
    because the cost is per token in the step. --batch-size is a documented
    knob, and a probe that kept measuring one row would under-report a step
    twice that wide by exactly the amount that fills the card.
    """
    ordered = sorted(rows, key=lambda row: len(row["input_ids"]), reverse=True)
    return make_collator(pad_token_id)(ordered[:max(1, int(batch_size))])


# Paths chunked_causal_loss has announced in this process, so each one is
# printed once -- including the one the Trainer's wrapped model turns out to
# take, which is the line the v18 log was missing.
_LOSS_PATHS_REPORTED: set[str] = set()


def chunked_causal_loss(model, batch: dict):
    """Causal-LM loss that never materializes full-sequence fp32 logits.

    The stock loss upcasts the whole [B, S, V] logits to float at once; at
    V=262144 that transient alone exceeds a loaded L4's headroom at every
    rung. This forwards WITHOUT labels -- the model returns bf16 logits with
    no loss attached -- shifts, then runs float cross-entropy LOSS_CHUNK rows
    at a time and returns the masked mean over exactly the tokens the stock
    loss would average over (sum reduction per chunk is order-independent, so
    chunking changes nothing but the peak). Both preflight and
    ChunkedCausalTrainer call this, so a rung the ladder accepts is a rung
    training fits -- not a rung whose probe passed on a cheaper code path.

    That last sentence was false until v19, and it cost a session: the probe
    runs before the Trainer exists, so it sees the bare peft model and takes
    Path A, while training's `model` is DDP-wrapped and _logit_head could not
    find the backbone through it -- Path B, ~1 GiB more at S=1024. The wrapper
    is now unwrapped in _logit_head, and this function prints which path it
    actually used so the log states it instead of implying it.
    """
    import torch
    import torch.nn.functional as F

    labels = batch["labels"]
    inputs = {k: v for k, v in batch.items() if k != "labels"}
    rows = labels.shape[0]
    cols = labels.shape[1] - 1
    total = None
    denom = 0
    unwrapped = _unwrap_wrappers(model)
    backbone, head = _logit_head(unwrapped)
    # Which path ran is not a detail: Path B materializes the whole [B, S, V]
    # logits, ~1 GiB at S=1024, and the v18 run OOMed in training on a rung the
    # probe had cleared because the Trainer's DDP wrapper hid the backbone --
    # from this call, not from the probe's. So the report is keyed by the path
    # AND whether a wrapper was in the way, which is what makes the log prove
    # the two runs agree instead of implying it.
    path = ("chunked head (no [B, S, V] logits)" if backbone is not None else
            "FULL FORWARD - the text backbone was not reachable, so every logit "
            "materializes here")
    key = f"{path}|wrapped={unwrapped is not model}"
    if key not in _LOSS_PATHS_REPORTED:
        _LOSS_PATHS_REPORTED.add(key)
        suffix = " (through the Trainer wrapper)" if unwrapped is not model else ""
        print(f"loss path: {path}{suffix}")
    if backbone is not None:
        # Path A: no [B, S, V] tensor is ever built. The stock full-model
        # forward allocates ALL logits before any loss code runs -- 2.15 GiB
        # at S=4096, 4.29 GiB at 8192 -- which is precisely the 2.00 GiB alloc
        # the v12 ladder died on at 4096 (log 2026-10-11 02:19). Projecting
        # LOSS_CHUNK positions at a time through the (tied) output embedding
        # holds the peak at ~268 MB whatever the sequence length.
        hidden = _backbone_hidden(backbone, inputs)
        softcap = _final_logit_softcap(model)
        for b in range(rows):
            targets = labels[b, 1:]
            for start in range(0, cols, LOSS_CHUNK):
                stop = min(start + LOSS_CHUNK, cols)
                piece = head(hidden[b, start:stop, :])
                if softcap:
                    # Gemma 4 caps logits at 30.0; dropping this would change
                    # the loss and so the adapter that gets trained.
                    piece = torch.tanh(piece / softcap) * softcap
                piece = piece.float()
                part = targets[start:stop]
                term = F.cross_entropy(piece.view(-1, piece.shape[-1]), part,
                                       reduction="sum", ignore_index=-100)
                total = term if total is None else total + term
                denom += int((part != -100).sum())
                del piece
    else:
        # Path B: this wrapper does not expose a separable text backbone and
        # output head, so fall back to the full forward. Correct, just bigger
        # -- and the log says which path ran, so a passing rung is never
        # mistaken for one that took the cheap route.
        outputs = model(**inputs)
        logits = getattr(outputs, "logits", None)
        if logits is None:
            raise RuntimeError("the forward returned no logits, so no loss can be built")
        vocab = logits.shape[-1]
        shifted = logits[:, :-1, :]  # view, no copy; the per-chunk copy is below
        for b in range(rows):
            targets = labels[b, 1:]
            for start in range(0, cols, LOSS_CHUNK):
                stop = min(start + LOSS_CHUNK, cols)
                piece = shifted[b, start:stop, :].contiguous().float()
                part = targets[start:stop]
                term = F.cross_entropy(piece.view(-1, vocab), part,
                                       reduction="sum", ignore_index=-100)
                total = term if total is None else total + term
                denom += int((part != -100).sum())
                del piece
    if denom == 0 or total is None:
        raise RuntimeError("no unmasked label tokens in this batch")
    return total / denom


def _unwrap_wrappers(node):
    """Peel a training wrapper off the model tree.

    The v18 log proved this matters: the probe measured a 2.28 GiB peak at seq
    1024, and training then OOMed on the same rung, the same batch size and the
    same script with 4.63 GiB live -- because the Trainer wraps the model in
    DDP before any forward, and _logit_head searched `base_model`/`model`, found
    neither on the wrapper, and gave up. The training loss silently took the
    full-logits path the probe had avoided, so the ladder's verdict was about a
    code path training never runs. Unwrapping first keeps them identical.
    """
    seen: set[int] = set()
    while id(node) not in seen:
        seen.add(id(node))
        child = None
        for name in ("module", "_orig_mod"):
            candidate = getattr(node, name, None)
            if candidate is not None and candidate is not node:
                child = candidate
                break
        if child is None:
            return node
        node = child
    return node


def _logit_head(model):
    """(text backbone, output embedding) when they can be driven separately.

    Returning them lets the loss project a chunk of positions at a time
    instead of accepting a fully materialized [B, S, V] logits tensor from the
    wrapper's own head. (None, None) means this wrapper does not expose both;
    the caller then uses the plain forward.

    Wrappers come off FIRST (see _unwrap_wrappers): under DDP the model the
    Trainer hands to the loss is not the model the probe saw, and the first live
    DDP run paid for that difference -- 4.63 GiB in training against the 2.28
    GiB the ladder had just measured at the same rung.
    """
    model = _unwrap_wrappers(model)
    head = None
    getter = getattr(model, "get_output_embeddings", None)
    if callable(getter):
        try:
            head = getter()
        except Exception:  # noqa: BLE001 - an exotic wrapper: use the fallback
            head = None
    if head is None:
        return None, None
    # The text stack sits at a different depth on each wrapper: a plain
    # CausalLM exposes it at `.model`, while a multimodal
    # Gemma4ForConditionalGeneration hides it at `.model.language_model`
    # (the checkpoint's own keys read model.language_model.layers.*). A
    # one-level lookup would miss that and silently fall back to the
    # memory-hungry full forward, so descend a few levels and take the
    # first module that really has a `layers` stack.
    base = getattr(model, "base_model", model)
    found: list = []

    def collect(node, depth: int) -> None:
        if node is None or depth > 3:
            return
        found.append(node)
        for name in ("language_model", "text_model", "model"):
            collect(getattr(node, name, None), depth + 1)

    collect(getattr(base, "model", base), 0)
    for node in found:
        if hasattr(node, "layers") and callable(getattr(node, "forward", None)):
            return node, head
    return None, None


def _backbone_hidden(backbone, inputs: dict):
    """Last hidden state from the text stack, ignoring vision-only inputs."""
    taken = {k: v for k, v in inputs.items()
             if k in ("input_ids", "attention_mask", "position_ids")}
    out = backbone(**taken, use_cache=False, return_dict=True)
    hidden = getattr(out, "last_hidden_state", None)
    if hidden is None:
        states = getattr(out, "hidden_states", None)
        hidden = states[-1] if states else None
    if hidden is None:
        raise RuntimeError("the text backbone returned no hidden states")
    return hidden


def _final_logit_softcap(model) -> float:
    """The checkpoint's final logit softcap (Gemma 4: 30.0), else 0.0.

    Bypassing the ForCausalLM head would silently drop this, and softcapping
    changes the loss -- so it has to be reapplied by hand. The config is the
    source of truth; it may be an attribute or a nested mapping.

    Unwrapped first for the same reason _logit_head is: a DDP wrapper has no
    `.config`, so under training this returned 0.0 while the probe applied the
    real 30.0 -- two different losses, and the adapter would have been trained
    against the wrong one.
    """
    config = getattr(_unwrap_wrappers(model), "config", None)
    inner = (config.get("text_config") if isinstance(config, dict)
             else getattr(config, "text_config", None))
    for holder in (config, inner):
        if holder is None:
            continue
        if isinstance(holder, dict):
            value = holder.get("final_logit_softcapping")
        else:
            value = getattr(holder, "final_logit_softcapping", None)
        if value:
            return float(value)
    return 0.0


def report_memory(tag: str) -> None:
    """Print the resident GPU bytes so a log can be read without guessing.

    The v12 ladder held ~21.5 GiB resident while the checkpoint's own headers
    account for 17.77 GiB of weights; nothing in the log could say where the
    rest sat. These lines can.
    """
    import torch

    if not torch.cuda.is_available():
        return
    gib = 1024 ** 3
    print(f"memory [{tag}]: allocated {torch.cuda.memory_allocated() / gib:.2f} GiB, "
          f"reserved {torch.cuda.memory_reserved() / gib:.2f} GiB")


def report_params(model, tag: str) -> None:
    """Parameter bytes by module area and dtype, largest first."""
    import collections

    gib = 1024 ** 3
    totals = collections.Counter()
    areas = ("vision_tower", "audio_tower", "embed_tokens", "lm_head",
             "multi_modal_projector", "per_layer", "layers")
    for name, param in model.named_parameters():
        low = name.lower()
        area = next((a for a in areas if a in low), name.split(".")[0] if "." in name else name)
        dtype = str(param.dtype).replace("torch.", "")
        totals[(area, dtype)] += param.numel() * param.element_size()
    print(f"parameters [{tag}] by area/dtype:")
    for (area, dtype), size in totals.most_common(8):
        print(f"    {area:22} {dtype:8} {size / gib:7.3f} GiB")
    print(f"    {'TOTAL':22} {'':8} {sum(totals.values()) / gib:7.3f} GiB")


def park_vision_tower(model) -> None:
    """Move the image tower to CPU: the SFT data is text-only, so it is dead weight.

    Measured from the staged checkpoint's own safetensors headers (read with
    HTTP range requests, 2026-10-11): 355 bf16 tensors = 1.06 GiB, sitting
    resident on a 22.03 GiB L4 that is already ~96% full. Moving rather than
    deleting keeps the module callable, so no wrapper can trip over a None.
    """
    import gc

    import torch

    # Walk by dotted name: the tower sits at different depths per wrapper
    # (the v13 run printed "none found" for a lookup that only checked one),
    # and the checkpoint's own keys read model.vision_tower.encoder.*.
    tower = None
    for name, module in model.named_modules():
        if name.endswith("vision_tower"):
            tower = module
            break
    if tower is None:
        print("vision tower: none found; nothing parked")
        return
    gib = 1024 ** 3
    before = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
    try:
        tower.to("cpu")
    except Exception as exc:  # noqa: BLE001 - parking is an optimization, never fatal
        print(f"vision tower: could not park ({type(exc).__name__}: {exc}); left in place")
        return
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        after = torch.cuda.memory_allocated()
        print(f"vision tower parked on CPU: {before / gib:.2f} -> {after / gib:.2f} GiB allocated")


def optimizer_headroom_bytes(model) -> int:
    """What the first optimizer step really needs, in bytes.

    paged_adamw_8bit keeps two 8-bit moment states (2 bytes/param), and the
    Trainer holds fp32 master weights plus the fp32 grads already counted
    (8 bytes/param). For this adapter (11.0M trainable) that is ~110 MB. The
    old flat 1 GiB probe was ~10x too large and rejected rungs that would
    have trained fine, so it is now derived from the adapter itself with a
    safety factor.
    """
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return max(256 * 1024 ** 2, trainable * 10)


def _prove_optimizer_headroom(device, nbytes: int) -> None:
    """Allocate the optimizer's real footprint so a rung that fits backward
    also fits the first training step -- and no more than that."""
    import torch

    probe = torch.empty(int(nbytes), dtype=torch.uint8, device=device)
    probe.zero_()
    del probe


def make_chunked_trainer(base):
    """Trainer subclass whose loss is chunked_causal_loss (see above).

    A factory because Trainer is imported inside main() -- so --help and the
    offline checks work without torch -- and main() calls
    make_chunked_trainer(Trainer) at the single Trainer(...) call site.
    """

    class ChunkedCausalTrainer(base):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            loss = chunked_causal_loss(model, dict(inputs))
            if return_outputs:
                return loss, {}
            return loss

    return ChunkedCausalTrainer


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------


def newest_checkpoint(out_dir: Path) -> str | None:
    best, best_step = None, -1
    for path in out_dir.glob("checkpoint-*"):
        m = re.search(r"checkpoint-(\d+)$", path.name)
        if m and path.is_dir() and int(m.group(1)) > best_step:
            best, best_step = str(path), int(m.group(1))
    return best


def parse_target_modules(spec: str) -> list[str]:
    """Comma-separated projection names -> sorted unique list (validated)."""
    names = sorted({p.strip() for p in spec.split(",") if p.strip()})
    allowed = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    unknown = [n for n in names if n not in allowed]
    if not names:
        raise ValueError("--target-modules is empty")
    if unknown:
        raise ValueError(f"unknown target modules: {unknown} (allowed: {sorted(allowed)})")
    return names


def lora_recipe(rank: int, targets: list[str] | None = None) -> dict:
    """The adapter this run trains, as peft records it in adapter_config.json."""
    return {"r": rank, "lora_alpha": rank * 2,
            "target_modules": sorted(targets if targets is not None else TARGET_MODULES)}


def lora_config_mismatch(checkpoint, recipe: dict) -> str | None:
    """Why this checkpoint cannot be resumed into this run, or None when it can.

    `/kaggle/working` survives a restart, so a checkpoint an earlier revision
    left in OUT_DIR is whatever newest_checkpoint() finds -- and the 2026-10-11
    Cell F run died exactly there, in peft's load_state_dict, with ~400 "size
    mismatch for ... lora_A.default.weight" lines, after the ladder had already
    spent its probes and a model load. It resumed checkpoint-13, which held the
    pre-diet rank-16 7-projection adapter, into the rank-8 q/v model. peft
    writes its own config next to every checkpoint, so the verdict is readable
    before Trainer is constructed instead of after it dies.

    Only the shape-defining keys are compared. r and target_modules decide which
    tensors have to match; lora_alpha decides the scale they were trained with,
    and silently resuming across a changed alpha would keep the optimizer state
    that belongs to the other one.
    """
    try:
        saved = json.loads((Path(checkpoint) / "adapter_config.json")
                           .read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return f"{type(exc).__name__} reading adapter_config.json"
    for key, want in recipe.items():
        got = saved.get(key)
        if key == "target_modules" and got is not None:
            got = sorted(got)
        if got != want:
            return f"{key}={got!r} there, {want!r} here"
    return None


RESUME_META = "resume_meta.json"


def data_id(examples: list[dict], sft_path: Path) -> dict:
    """What this run trains on, for the resume gate below.

    The output directory survives a restart, so newest_checkpoint() can hand
    back a checkpoint from an earlier *dataset*: same recipe, fully trained,
    zero steps left to run. Resuming it re-saves its weights as this run's
    output -- on 2026-10-17 final_adapter came back byte-identical to the v16
    adapter it had resumed, with a REAL verdict and no error anywhere. The
    recipe check alone cannot catch that, so the gate also compares the
    training data itself: exact SFT bytes, example count, and template tag.
    """
    templates: dict = {}
    for ex in examples:
        tag = (ex.get("meta") or {}).get("template")
        templates[tag] = templates.get(tag, 0) + 1
    template = max(templates, key=templates.get) if templates else None
    return {"sft_bytes": sft_path.stat().st_size,
            "n_examples": len(examples),
            "template": template}


def _quarantine(out_dir: Path, names: list[str], reason: str, refused: list[str]) -> None:
    stale = out_dir / "stale_checkpoints"
    for name in names:
        candidate = out_dir / name
        if not candidate.is_dir():
            continue
        stale.mkdir(parents=True, exist_ok=True)
        moved = stale / name
        counter = 2
        while moved.exists():
            moved = stale / f"{name}-{counter}"
            counter += 1
        candidate.rename(moved)
        refused.append(f"{name}: {reason}; moved to {moved}")


def resumable_checkpoint(out_dir: Path, recipe: dict, data: dict | None = None) -> tuple[str | None, list[str]]:
    """The newest checkpoint this run can load, plus the ones it cannot.

    The incompatible ones are MOVED into `<out_dir>/stale_checkpoints/` rather
    than deleted: they are a trained adapter from an earlier recipe and this
    directory is often the only copy. Leaving them in place would also keep
    newest_checkpoint() -- and Trainer's own save_total_limit rotation, which
    globs `checkpoint-*` in the same directory -- reporting a checkpoint that no
    run can use.

    With `data` (see data_id), a checkpoint also has to come from this same
    training data: a same-recipe checkpoint from an earlier dataset resumes at
    zero steps left and silently re-saves the OLD weights. A missing or
    unreadable fingerprint counts as unknown lineage and is quarantined too --
    never resume what cannot be proven. Without `data` only the recipe is
    checked, which is how the standing tests exercise it.
    """
    refused: list[str] = []
    if data is not None:
        meta_path = out_dir / RESUME_META
        try:
            saved = (json.loads(meta_path.read_text(encoding="utf-8"))
                     if meta_path.exists() else None)
        except ValueError:
            saved = {"unreadable": True}
        if saved != data:
            if saved is None:
                reason = ("no data fingerprint on file (checkpoints predate it); "
                          f"this run trains {data!r}")
            else:
                reason = f"data {saved!r} there, {data!r} here"
            names = sorted(p.name for p in out_dir.glob("checkpoint-*")
                           if p.is_dir())
            _quarantine(out_dir, names, reason, refused)
            meta_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n",
                                 encoding="utf-8")
            return None, refused
    while True:
        candidate = newest_checkpoint(out_dir)
        if candidate is None:
            return None, refused
        reason = lora_config_mismatch(candidate, recipe)
        if reason is None:
            return candidate, refused
        _quarantine(out_dir, [Path(candidate).name], reason, refused)


def training_arguments(TrainingArguments, out_dir: Path, args, *,
                       learning_rate: float, max_steps: int = -1,
                       save: bool = True):
    """The one TrainingArguments the rehearsal and the real run both use.

    Identical except for three fields, and the identity is the point: a rehearsal
    that differed in batch shape, accumulation, optimizer or scheduler would
    measure a different step than the one that runs out of memory. `max_steps=1`
    with `learning_rate=0.0` makes it one real step that leaves the weights
    untouched; `save=False` keeps it from spending a checkpoint slot.
    """
    return TrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        max_steps=max_steps,
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",
        # Transformers v5 removed `warmup_ratio`; `warmup_steps` absorbed it,
        # and a float there now means that fraction of the total steps.
        warmup_steps=0.03,
        logging_steps=1,
        save_strategy="steps" if save else "no",
        save_steps=args.save_steps,
        save_total_limit=2,
        optim="paged_adamw_8bit",
        # The probe and the step must checkpoint identically. _ensure_checkpointing
        # turns it on at load, but the Trainer is what runs the step, and v35's log
        # shows a step that cost 3.7 GiB more than the probe on the same rung - so
        # the Trainer owns this setting now instead of inheriting it.
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False},
        bf16=True,
        report_to="none",
        seed=3407,
    )


def main() -> None:
    # A process that still holds a failed rehearsal's graph cannot load the model
    # again: v34's teardown left 3.11 GiB live, and a re-run spends four minutes
    # loading before it dies. Say it in two seconds instead.
    try:
        import torch as _torch
        held_now = int(_torch.cuda.memory_allocated())
    except Exception:  # no torch, no CUDA: an offline check is not a kernel
        held_now = 0
    if held_now > 1024 ** 3:
        sys.exit(f"ERROR: this process already holds {held_now / 1024 ** 3:.2f} GiB "
                 "of CUDA memory, so the model cannot load into what is left. "
                 "Restart the process and run this script again; the rehearsal cap "
                 "file survives a restart and starts the ladder at the measured rung.")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=None,
                    help="local directory for the attached 4-bit base; default: find it under "
                         "/kaggle/input (or use SFT_MODEL_DIR)")
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--tools-json", type=Path, default=None,
                    help="JSON tool schema for apply_chat_template (capture from a trace)")
    # 2048, not 8192: the binding constraint is CLOCK, not card memory (638 s
    # per optimizer step at 8192 measured 2026-10-27 -> 92 steps is ~16 h).
    # The cap is also the OOM fix: the 2026-11-06 run OOM'd inside a decoder
    # MLP at 8192 asking for 336 MiB (= 8192 x 21504 x 2 B of down_proj input)
    # with 97 MiB free and 746 MiB reserved-but-unallocated. At 2048 that
    # tensor is 84 MiB.
    ap.add_argument("--max-seq-len", type=int, default=1536)
    ap.add_argument("--rank", type=int, default=8, help="must be <= the server's max_lora_rank (128)")
    ap.add_argument("--target-modules", default=",".join(TARGET_MODULES),
                    help="comma-separated LoRA targets; default q_proj,v_proj")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--save-steps", type=int, default=25)
    ap.add_argument("--resume", action="store_true", help="continue from the newest checkpoint-*")
    args = ap.parse_args()
    try:
        _targets = parse_target_modules(args.target_modules)
    except ValueError as exc:
        ap.error(str(exc))
    TARGET_MODULES[:] = _targets
    print(f"lora targets: {sorted(TARGET_MODULES)}")

    model_path = args.model or find_local_model()
    if model_path is None:
        ap.error(f"base dataset {MODEL_DATASET} not attached; attach it under /kaggle/input")
    print(f"base: {model_path}")
    report_base_dir(model_path)

    print(f"trainer script revision: {SCRIPT_REVISION}")
    print(f"allocator: {os.environ.get('PYTORCH_CUDA_ALLOC_CONF', '(default)')}")
    from transformers import Trainer, TrainerCallback, TrainingArguments

    examples = load_examples(args.data)
    if not examples:
        sys.exit(f"no examples in {args.data}")
    tools = load_tools(args.tools_json)

    model = tokenizer = None
    try:
        model, tokenizer = load_torch_model(model_path, args.rank)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model.config.use_cache = False  # required for gradient checkpointing training

        ladder = rung_order(args.max_seq_len)
        measured: list[tuple[int, int]] = []  # rung -> real peak above the baseline
        rows_rung = None
        for rung in ladder:
            # Ask before spending. A rung that fails keeps its checkpointed
            # inputs, so the cheapest way to learn that seq N does not fit is to
            # never run it: predict the peak from the rungs already measured and
            # stop here instead (see affordable).
            budget = budget_bytes()
            if not affordable(measured, rung, budget):
                print(f"  rung {rung} needs ~{predicted_need(measured, rung) / 1024 ** 3:.2f} GiB "
                      f"+ {TRAINER_STEP_RESERVE / 1024 ** 3:.2f} GiB trainer reserve "
                      f"of the {budget / 1024 ** 3:.2f} GiB left; not probing it")
                break
            rows, skipped, truncated = build_rows(examples, tokenizer, tools, rung)
            batch = preflight_batch(rows, tokenizer.pad_token_id, args.batch_size)
            print(f"sequences at {rung}: {len(rows)} built, {len(skipped)} skipped, "
                  f"{truncated} prompt-left-truncated")
            problem, need = probe_and_measure(model, batch)
            if problem is None:
                print(f"  rung {rung} peak {need / 1024 ** 3:.2f} GiB above baseline")
                measured.append((rung, need))
                rows_rung = rung
                continue  # walk up: the best rung is the last one that fit
            print(f"  pre-flight FAILED at seq {rung}: {problem}")
            break  # nothing above this fits either, and a failure costs memory
        # Chosen from measurements, never by re-probing: the winner is the
        # largest rung a real forward+backward already fit AND that the budget
        # still covers. v16/v17 re-probed the winner here instead, which is how a
        # measured winner became "no rung passed" -- a failed probe holds its
        # graph, so every attempt shrank the budget it was checking against.
        chosen_rung = pick_rung(measured, budget_bytes())
        if chosen_rung is not None and rows_rung != chosen_rung:
            # Only reachable after a higher rung failed, which leaves that rung's
            # rows behind: training one rung's rows at another rung's length is
            # how a working ladder would still produce a wrong run.
            rows, skipped, truncated = build_rows(examples, tokenizer, tools, chosen_rung)
            print(f"sequences at {chosen_rung}: {len(rows)} built, {len(skipped)} skipped, "
                  f"{truncated} prompt-left-truncated")
        if chosen_rung is None:
            sys.exit("no sequence length passed the training forward+backward preflight")
        if rows_rung != chosen_rung:
            rows, skipped, truncated = build_rows(examples, tokenizer, tools, chosen_rung)
            print(f"sequences at {chosen_rung}: {len(rows)} built, {len(skipped)} skipped, "
                  f"{truncated} prompt-left-truncated")
        args.max_seq_len = chosen_rung
        print(f"pre-flight PASSED at seq {chosen_rung}; training {len(rows)} sequences")
        # 181 rows / (1 x 8) = 23 steps per epoch, so EPOCHS = 1.0 was a single
        # pass and looked like a schedule in the log. State the arithmetic.
        steps_per_epoch = max(1, -(-len(rows) // (args.batch_size * args.grad_accum)))
        print(f"optimizer steps: {steps_per_epoch}/epoch x {args.epochs:g} epochs = "
              f"{int(steps_per_epoch * args.epochs)} total")
        report_memory(f"chosen rung {chosen_rung}")
    except Exception as exc:
        sys.exit(f"training setup/preflight failed before Trainer: {type(exc).__name__}: {exc}")

    out_dir = args.out_dir / "torch"
    out_dir.mkdir(parents=True, exist_ok=True)
    import gc  # noqa: E402 - the rehearsal loop needs it
    import torch  # noqa: E402

    # v31 measured what a probe cannot see: it cleared 1280 at 2.91 GiB above
    # baseline and the Trainer's first step reached 4.85, dying on a 64 MiB
    # allocation with the card full. The reserve is a floor for the ladder's
    # arithmetic; the authority is the Trainer's own first step, rehearsed here
    # at learning_rate=0.0 on the same rows, seed and accumulation window so it
    # replays the step that would have died, and stepped down a rung on OOM.
    rehearsal_failures: list[str] = []
    # The baseline a clean rung has to start from, and not an assumption: v32's
    # rehearsal at 1280 OOMed from 16.77 GiB, the caught exception kept the
    # half-built step's graph alive, and the rung below started at 20.53 GiB.
    # 1024 and 512 were then measured against a card that was already full.
    clean_baseline = int(torch.cuda.memory_allocated())
    while True:
        steps_per_epoch = max(1, -(-len(rows) // (args.batch_size * args.grad_accum)))
        print(f"optimizer steps: {steps_per_epoch}/epoch x {args.epochs:g} epochs = "
              f"{int(steps_per_epoch * args.epochs)} total")
        probe_need = dict(measured).get(args.max_seq_len, 0)
        predicted = probe_need + TRAINER_STEP_OVERHEAD
        available = budget_bytes()
        if predicted + REHEARSAL_MARGIN > available:
            print(f"  not rehearsing seq {args.max_seq_len}: probe "
                  f"{probe_need / 1024 ** 3:.2f} + Trainer "
                  f"~{TRAINER_STEP_OVERHEAD / 1024 ** 3:.2f} GiB = "
                  f"{predicted / 1024 ** 3:.2f} GiB, and "
                  f"{REHEARSAL_MARGIN / 1024 ** 3:.2f} GiB spare is required of the "
                  f"{available / 1024 ** 3:.2f} GiB free")
            rehearsal_failures.append(
                f"seq {args.max_seq_len} (predicted {predicted / 1024 ** 3:.2f} GiB vs "
                f"{available / 1024 ** 3:.2f} GiB free: not attempted)")
            nxt = step_down_rung(measured, args.max_seq_len, rehearsal_failures)
            if nxt is None:
                sys.exit("ERROR: no rung the ladder measured can hold a real Trainer "
                         "step (" + "; ".join(rehearsal_failures) + "); nothing trained")
            args.max_seq_len = nxt
            rows, skipped, truncated = build_rows(examples, tokenizer, tools, args.max_seq_len)
            print(f"  stepping down to seq {args.max_seq_len}: {len(rows)} sequences, "
                  f"{len(skipped)} skipped")
            report_memory(f"stepped down to seq {args.max_seq_len}")
            continue
        print(f"  rehearsing one real step at seq {args.max_seq_len} "
              f"(learning_rate=0.0, max_steps=1, save=False)")
        trainer = make_chunked_trainer(Trainer)(
            model=model,
            train_dataset=SequenceDataset(rows),
            data_collator=make_collator(tokenizer.pad_token_id),
            callbacks=[step_memory_callback(TrainerCallback)],
            args=training_arguments(TrainingArguments, out_dir, args,
                                    learning_rate=0.0, max_steps=1, save=False),
        )
        park_vision_tower(model)
        report_memory(f"rehearsal at seq {args.max_seq_len}")
        baseline = int(torch.cuda.memory_allocated())
        torch.cuda.reset_peak_memory_stats()
        worked = True
        _LOSS_PATHS_REPORTED.clear()  # the Trainer's own path must print
        try:
            trainer.train()
        except Exception as exc:  # only an OOM is a rung problem, never a bug
            if "out of memory" not in str(exc).lower():
                raise
            worked = False
            reached = int(torch.cuda.max_memory_allocated()) - baseline
            rehearsal_failures.append(
                f"seq {args.max_seq_len} (probe {probe_need / 1024 ** 3:.2f} GiB)")
            print(f"  REHEARSAL OOM at seq {args.max_seq_len}: {str(exc).splitlines()[0][:200]}")
            print(f"    the step reached {reached / 1024 ** 3:.2f} GiB above its "
                  f"{baseline / 1024 ** 3:.2f} GiB baseline before it died - a floor, "
                  f"the request that failed is not in it; the probe cleared "
                  f"{probe_need / 1024 ** 3:.2f} GiB")
            print(f"    Trainer overhead measured: {max(0, reached) / 1024 ** 3:.2f} GiB "
                  f"above the probe (TRAINER_STEP_OVERHEAD is "
                  f"{TRAINER_STEP_OVERHEAD / 1024 ** 3:.2f} GiB)")
            reclaim_exception(exc)
        del trainer
        model.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        if worked:
            clear_rehearsal_cap(out_dir)
            break
        held = int(torch.cuda.memory_allocated()) - clean_baseline
        print(f"  teardown: {torch.cuda.memory_allocated() / 1024 ** 3:.2f} GiB allocated "
              f"({held / 1024 ** 3:+.2f} GiB against the "
              f"{clean_baseline / 1024 ** 3:.2f} GiB clean baseline)")
        if held > int(0.25 * 1024 ** 3):
            cap = step_down_rung(measured, args.max_seq_len, rehearsal_failures)
            where = (f"Restart the process, then run this script again: this one "
                     "still holds the failed step and cannot reload it. The restart "
                     f"starts at seq {cap} on a clean card." if cap is not None
                     else "Restart the process: no rung below this one is measured.")
            if cap is not None:
                write_rehearsal_cap(out_dir, fingerprint, cap)
            sys.exit(f"ERROR: the failed rehearsal at seq {args.max_seq_len} left "
                     f"{held / 1024 ** 3:.2f} GiB allocated after teardown, so every "
                     "lower rung would be measured against a card that is already full. "
                     + where)
        nxt = step_down_rung(measured, args.max_seq_len, rehearsal_failures)
        if nxt is None:
            sys.exit("ERROR: the Trainer OOMed in rehearsal at every rung the ladder "
                     "measured (" + "; ".join(rehearsal_failures) + "); nothing trained")
        args.max_seq_len = nxt
        rows, skipped, truncated = build_rows(examples, tokenizer, tools, args.max_seq_len)
        print(f"  stepping down to seq {args.max_seq_len}: {len(rows)} sequences, "
              f"{len(skipped)} skipped")
        report_memory(f"stepped down to seq {args.max_seq_len}")

    trainer = make_chunked_trainer(Trainer)(
        model=model,
        train_dataset=SequenceDataset(rows),
        data_collator=make_collator(tokenizer.pad_token_id),
        callbacks=[step_memory_callback(TrainerCallback)],
        args=training_arguments(TrainingArguments, out_dir, args, learning_rate=args.lr),
    )
    recipe = lora_recipe(args.rank, sorted(TARGET_MODULES))
    checkpoint = None
    fingerprint = data_id(examples, Path(args.data))
    print(f"  data fingerprint: {fingerprint}")
    cap = read_rehearsal_cap(out_dir, fingerprint)
    if cap is not None and cap < args.max_seq_len:
        print(f"  the previous failed rehearsal capped this run at seq {cap} "
              f"(was {args.max_seq_len}): one rung per process, so the card starts clean")
        args.max_seq_len = cap
        rows, skipped, truncated = build_rows(examples, tokenizer, tools, args.max_seq_len)
        print(f"    {len(rows)} sequences at {args.max_seq_len}, {len(skipped)} skipped, "
              f"{truncated} prompt-left-truncated")
        report_memory(f"capped to seq {args.max_seq_len}")
    if args.resume:
        checkpoint, refused = resumable_checkpoint(out_dir, recipe, fingerprint)
        for line in refused:
            print(f"  NOT resuming -- {line}")
        if checkpoint is None:
            print("--resume given but no resumable checkpoint-* found; starting fresh")
        else:
            print(f"  resuming {checkpoint} (recipe r={recipe['r']} "
                  f"targets={recipe['target_modules']})")
    # The ladder parked the tower before Trainer existed, and a wrapper is free
    # to have moved it back. Re-parking here is a no-op when it is still on CPU
    # and reclaims it when it is not (both cases are printed), so the footprint
    # the ladder approved is the footprint training starts with.
    park_vision_tower(model)
    report_memory("before trainer.train")
    trainer.train(resume_from_checkpoint=checkpoint)

    final = args.out_dir / "final_adapter"
    model.save_pretrained(str(final))
    tokenizer.save_pretrained(str(final))
    print(f"\nwrote adapter to {final}")
    print(f"  -> copy adapter_model.safetensors + adapter_config.json into submission/adapters/main_lora/")
    print(f"  -> then uncomment the `adapter:` line in submission/agent.yaml")


if __name__ == "__main__":
    main()
