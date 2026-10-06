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

Train base (must match the served architecture):

    unsloth/gemma-4-31B-it-unsloth-bnb-4bit   ~17-18 GB, QLoRA-ready (default)
    google/gemma-4-31B-it                     ~62 GB, BF16 (full/LoRA 16-bit)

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

`--resume` picks the newest `checkpoint-*` directory under `--out-dir` and
continues from the optimizer/scheduler state saved there. For a run this small
(about 102 examples, one epoch) checkpointing is usually unnecessary - the whole
job should finish well inside a single session.

Usage
-----
    python training/train_lora_sft.py --smoke          # 1 example, 1 step, lowest-memory
    python training/train_lora_sft.py                  # the real run (GPU)
    python training/train_lora_sft.py --resume         # continue after a restart

Output: `<out-dir>/final_adapter/` containing `adapter_model.safetensors` and
`adapter_config.json`, i.e. exactly what `submission/adapters/<slot>/` needs.

NOT VERIFIED IN THIS REPO: this machine has no torch, so the script is
syntax-checked only. The one genuinely uncertain piece is how the harness's
`gemma4` tool-call parser spells an assistant tool call; `--tools-json` lets you
supply the real tool schema once a trace log shows it.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = REPO_ROOT / "training" / "data" / "sft_train.jsonl"
DEFAULT_OUT = REPO_ROOT / "training" / "out"
DEFAULT_MODEL = "unsloth/gemma-4-31B-it-unsloth-bnb-4bit"
# Overridable so the input finders can be exercised off-Kaggle.
INPUT_DIR = Path(os.environ.get("SFT_INPUT_DIR", "/kaggle/input"))

# Projections present in Gemma-family decoder layers; all are inside the
# served base, so an adapter on these names loads at inference.
TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]


def load_examples(path: Path, limit: int = 0) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows[:limit] if limit else rows


def load_tools(path: Path | None) -> list[dict] | None:
    """Tool schema for apply_chat_template; None leaves the template default."""
    if path is None:
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "tools" in payload:
        payload = payload["tools"]
    return payload


def find_local_model() -> Path | None:
    """A staged copy of the training base under INPUT_DIR, if one is attached.

    An L4 session - the only bf16 accelerator in this competition - is only
    offered with the competition attached, and those sessions have Internet
    disabled, so the base cannot be pulled from Hugging Face in the session that
    trains. Stage it once and attach it instead (Cell F in the notebook does the
    same; keep the two in step).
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

    Measured against the real chat_template.jinja over all 102 examples: the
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


def _render(tokenizer, messages: list[dict], add_generation_prompt: bool,
            tools: list[dict] | None = None) -> list[int]:
    """apply_chat_template that works for a processor and for a bare tokenizer."""
    kwargs = {"tokenize": True, "add_generation_prompt": add_generation_prompt}
    if tools:
        kwargs["tools"] = tools
    try:
        return list(tokenizer.apply_chat_template(_chat_messages(messages), **kwargs))
    except (TypeError, KeyError):
        # No parts-based renderer: retry on the text tokenizer behind the
        # processor, which renders the same template without the visual pass.
        engine = getattr(tokenizer, "tokenizer", None)
        if engine is None or engine is tokenizer:
            raise
        return list(engine.apply_chat_template(messages, **kwargs))


def build_sequence(example: dict, tokenizer, tools: list[dict] | None, max_len: int):
    """Tokenise one example into input_ids plus labels masked to the answer.

    Only the assistant turn contributes to the loss: the system/user prompt is
    context (labels -100), which is what an agent policy actually needs to learn
    (the shape of the tool calls), not a restatement of the task.
    """
    messages = example["messages"]
    if not messages or messages[-1].get("role") != "assistant":
        raise ValueError(f"{example.get('id')}: last message is not the assistant turn")

    prompt_ids = _render(tokenizer, messages[:-1], add_generation_prompt=True, tools=tools)
    full_ids = _render(tokenizer, messages, add_generation_prompt=False, tools=tools)

    start = _assistant_span(prompt_ids, full_ids)
    if start >= len(full_ids):
        raise ValueError(f"{example.get('id')}: empty assistant continuation")

    input_ids = full_ids[:max_len]
    labels = list(input_ids)
    for i in range(min(start, len(labels))):
        labels[i] = -100
    if all(l == -100 for l in labels):
        raise ValueError(f"{example.get('id')}: prompt alone exceeds max_seq_len={max_len}")
    return {"input_ids": input_ids, "labels": labels, "id": example.get("id")}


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
# training
# ---------------------------------------------------------------------------


def newest_checkpoint(out_dir: Path) -> str | None:
    best, best_step = None, -1
    for path in out_dir.glob("checkpoint-*"):
        m = re.search(r"checkpoint-(\d+)$", path.name)
        if m and path.is_dir() and int(m.group(1)) > best_step:
            best, best_step = str(path), int(m.group(1))
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None,
                    help="an HF id or a local directory; default: the staged base under "
                         f"/kaggle/input, else {DEFAULT_MODEL}")
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--tools-json", type=Path, default=None,
                    help="JSON tool schema for apply_chat_template (capture from a trace)")
    ap.add_argument("--max-seq-len", type=int, default=8192)
    ap.add_argument("--rank", type=int, default=16, help="must be <= the server's max_lora_rank (128)")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--save-steps", type=int, default=25)
    ap.add_argument("--resume", action="store_true", help="continue from the newest checkpoint-*")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="1 example, 1 short step (still needs a GPU)")
    args = ap.parse_args()

    if args.smoke:
        # Still needs a GPU: Unsloth and bitsandbytes 4-bit loading have no CPU
        # path. This just makes the run a single short step on that GPU.
        args.limit, args.max_seq_len, args.epochs = 1, 1024, 1.0

    model_path = Path(args.model) if args.model else find_local_model()
    print(f"base: {model_path or DEFAULT_MODEL}")

    # Imported here so --help and py_compile work without torch/unsloth.
    from unsloth import FastModel
    from transformers import Trainer, TrainingArguments

    examples = load_examples(args.data, args.limit)
    if not examples:
        sys.exit(f"no examples in {args.data}")
    tools = load_tools(args.tools_json)

    model, tokenizer = FastModel.from_pretrained(
        model_name=str(model_path) if model_path else DEFAULT_MODEL,
        max_seq_length=args.max_seq_len,
        load_in_4bit=True,
        full_finetuning=False,
    )
    model = FastModel.get_peft_model(
        model,
        r=args.rank,
        lora_alpha=args.rank * 2,
        lora_dropout=0.0,
        bias="none",
        target_modules=TARGET_MODULES,
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    rows, skipped = [], []
    for example in examples:
        try:
            rows.append(build_sequence(example, tokenizer, tools, args.max_seq_len))
        except ValueError as exc:
            skipped.append(str(exc))
    print(f"sequences: {len(rows)} built, {len(skipped)} skipped")
    for reason in skipped:
        print(f"  SKIP {reason}")
    if not rows:
        sys.exit("no trainable sequences")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    trainer = Trainer(
        model=model,
        train_dataset=SequenceDataset(rows),
        data_collator=make_collator(tokenizer.pad_token_id),
        args=TrainingArguments(
            output_dir=str(args.out_dir),
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_ratio=0.03,
            logging_steps=1,
            save_strategy="steps",
            save_steps=args.save_steps,
            save_total_limit=2,
            optim="adamw_8bit",
            bf16=True,
            report_to="none",
            seed=3407,
        ),
    )
    checkpoint = newest_checkpoint(args.out_dir) if args.resume else None
    if args.resume and checkpoint is None:
        print("--resume given but no checkpoint-* found; starting fresh")
    trainer.train(resume_from_checkpoint=checkpoint)

    final = args.out_dir / "final_adapter"
    model.save_pretrained(str(final))
    tokenizer.save_pretrained(str(final))
    print(f"\nwrote adapter to {final}")
    print(f"  -> copy adapter_model.safetensors + adapter_config.json into submission/adapters/main_lora/")
    print(f"  -> then uncomment the `adapter:` line in submission/agent.yaml")


if __name__ == "__main__":
    main()
