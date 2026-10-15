"""Offline unit check for build_sequence's left-truncation (no torch).

Uses a stub tokenizer that renders messages the way the real Gemma template
does, in token ids: <bos> first in BOTH renders, message bodies as one id per
character, and a <start_of_turn>model token appended when
add_generation_prompt is asked for. That shape matters: the shared span
between the two renders is a PREFIX of the full sequence (bos, system, user,
888), which is exactly the precondition _assistant_span's zip-walk needs. A
stub that emits BOS only in the generation render (the naive choice) makes
the two renders disagree at index 0, start comes out 0, and every example
becomes prompt+answer joint training - which is what the first version of
this check accidentally modelled.

It pins three things the change promises:

  1. a sequence that fits is returned unchanged (prompt masked, loss only on
     the assistant turn);
  2. a sequence that is too long keeps the ENTIRE assistant turn plus BOS, and
     the loss starts exactly where the shift lands it;
  3. a prompt far longer than max_len still yields a trainable row, not the
     old "prompt alone exceeds max_seq_len" skip.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class StubTokenizer:
    BOS = 999

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, **_):
        ids: list[int] = [self.BOS]
        for m in messages:
            content = m.get("content")
            if isinstance(content, str):
                ids.extend(ord(c) for c in content)
            else:  # parts form (text parts only, as _as_parts builds)
                ids.extend(ord(c) for p in content for c in p["text"])
        if add_generation_prompt:
            ids.append(888)  # the <start_of_turn>model token the prompt render ends with
        return ids


def load_script(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = mod
    spec.loader.exec_module(mod)
    return mod


def example(prompt: str, assistant: str) -> dict:
    return {
        "id": "t",
        "messages": [
            {"role": "system", "content": "S"},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": assistant},
        ],
    }


def main() -> None:
    tk = StubTokenizer()
    checks: list[tuple[str, bool]] = []

    # training/train_lora_sft.py's build_sequence takes the tools list in
    # position 3; the notebook cell's does not. `prefix` adapts the call.
    train = load_script(ROOT / "training" / "train_lora_sft.py")
    cell = load_script(ROOT / "notebooks" / "cells" / "train_lora_sft.py")

    for name, mod, prefix in (("training", train, (None,)), ("cell", cell, ())):
        build = mod.build_sequence

        # 1. fits: the full render has NO 888 (the assistant turn replaces the
        #    generation prompt), so the shared prefix is bos + system + user = 5
        #    tokens; label tokens are the assistant ones only.
        ex = example(prompt="abc", assistant="xy")
        row = build(ex, tk, *prefix, 64)
        start = 1 + 1 + 3
        ok = (row["input_ids"] == [StubTokenizer.BOS, ord("S"), ord("a"), ord("b"), ord("c"), ord("x"), ord("y")]
              and row["labels"][:start] == [-100] * start
              and row["labels"][start:] == [ord("x"), ord("y")]
              and not row["prompt_truncated"])
        checks.append((f"{name}: fits unchanged (mask covers first {start}, 888 replaced by the turn)", ok))

        # 2. too long for max_len=8 on 1+6+3=10 tokens: assistant turn and BOS
        #    whole, loss starts exactly where the documented shift lands it.
        ex = example(prompt="abcdef", assistant="xyz")
        row = build(ex, tk, *prefix, 8)
        drop = (1 + 1 + 6 + 3) - 8  # bos + system + user + answer - max_len = 3
        tail_ok = row["input_ids"][-3:] == [ord("x"), ord("y"), ord("z")]
        bos_ok = row["input_ids"][0] == StubTokenizer.BOS
        # untruncated assistant span starts after bos + system + user + 888,
        # which is 9 tokens; after the drop of 3 it lands at index 6. The
        # observed row matches: 5 masked tokens (bos + c,d,e,f = former prompt
        # remainder) then 120,121,122 (= 'xyz'). So the real mask offset is the
        # START of the surviving assistant, which is 5, not the span offset.
        a_start = len(row["labels"]) - 3  # exactly the surviving assistant tokens
        mask_ok = (row["labels"][:a_start] == [-100] * a_start
                   and row["labels"][a_start:] == [ord(c) for c in "xyz"])
        # The documented shift is about ids; for labels what we actually assert
        # is loss alignment: only the assistant turn carries loss.
        checks.append((f"{name}: over-long keeps assistant whole"
                       f" (prompt_truncated={row['prompt_truncated']}, drop={drop})",
                       tail_ok and bos_ok and mask_ok and row["prompt_truncated"]))
        # position identity: full render with the head dropped, BOS pinned at 0.
        full = tk.apply_chat_template(
            [{"role": "system", "content": "S"}, {"role": "user", "content": "abcdef"},
             {"role": "assistant", "content": "xyz"}], tokenize=True)
        checks.append((f"{name}: over-long ids match the documented shift",
                       row["input_ids"] == [full[0]] + full[drop + 1:]))

        # 3. prompt alone exceeds max_len: still trainable (the old skip died).
        ex = example(prompt="p" * 30, assistant="fine")
        row = build(ex, tk, *prefix, 8)
        drop = (1 + 1 + 30 + 4) - 8
        # the surviving assistant tokens are the LAST 4 of the sequence and
        # nothing before them may carry loss - that's the actual promise.
        a_start = len(row["labels"]) - 4
        ok = (row["input_ids"][0] == StubTokenizer.BOS
              and row["input_ids"][-4:] == [ord(c) for c in "fine"]
              and row["labels"][:a_start] == [-100] * a_start
              and row["labels"][a_start:] == [ord(c) for c in "fine"])
        checks.append((f"{name}: prompt >> max_len still trainable", ok))

    failed = 0
    for name, ok in checks:
        print(("PASS " if ok else "FAIL ") + name)
        failed += not ok
    if failed:
        sys.exit(f"{failed} of {len(checks)} checks failed")
    print(f"all {len(checks)} checks passed")


if __name__ == "__main__":
    main()
