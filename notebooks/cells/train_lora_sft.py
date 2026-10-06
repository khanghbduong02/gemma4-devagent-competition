# Cell F - Stage 1 SFT: train a LoRA adapter on the gold patches, then install
# it into the submission layout.
#
# Run this in a GPU session (Accelerator: nvidiaL4 for this competition). It
# downloads the 4-bit Gemma 4 31B, trains a rank-16 LoRA on the assistant turn
# of sft_train.jsonl, checkpoints to /kaggle/working so a later session can
# resume, and copies the finished adapter into
# <submission>/adapters/main_lora/ with the `adapter:` line enabled.
#
# RUN THIS IN ITS OWN SESSION, NOT THE SCORED ONE. `pip install unsloth` can
# change torch/transformers, and the vLLM server cell needs the versions the
# competition wheelhouse pinned. Train here, then start a fresh session for the
# A/B eval.
#
# Needs from the Kaggle side (one-time setup):
#   1. Upload `training/data/` as a Kaggle Dataset (it holds sft_train.jsonl,
#      sft_holdout.jsonl, manifest.json). This cell finds sft_train.jsonl under
#      /kaggle/input automatically.
#   2. A Hugging Face token with the Gemma license accepted, in the notebook
#      secret `HF_TOKEN` (Add-ons -> Secrets). Gemma is a gated repo.
#   3. On the accelerator that can actually do this (nvidiaL4), two staged
#      inputs, because the competition only offers L4s on notebooks ATTACHED to
#      it, and those sessions have Internet DISABLED. Build both in one
#      throwaway session - a plain notebook, not attached to the competition,
#      Internet ON, CPU only; no accelerator, because staging is pure network
#      and disk and must not spend GPU hours - by running:
#
#          !pip download -q unsloth -d /kaggle/working/wheelhouse
#          import os
#          from kaggle_secrets import UserSecretsClient
#          from huggingface_hub import snapshot_download
#          os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')
#          snapshot_download('unsloth/gemma-4-31B-it-unsloth-bnb-4bit',
#                            local_dir='/kaggle/working/model')
#
#      The UserSecretsClient line matters: a Kaggle secret is not an environment
#      variable, and Gemma is gated, so without it the download 401s.
#
#      then Save Version -> Save & Run All (Commit) and attach that version's
#      output to this notebook. Save & Run All is the right choice for THAT
#      notebook: it re-runs it in a fresh session, and Kaggle keeps
#      /kaggle/working (up to 20 GB) as the version output. That run keeps the
#      notebook's own Internet setting and can read attached secrets, and the
#      competition is NOT attached there, so neither gets forced off. If the
#      commit fails, run the cells interactively and use Save Version ->
#      Quick Save with the advanced "save output files" option instead.
#      'pip download' resolves against the session's installed packages, so the
#      wheelhouse is only what unsloth adds (~150 MB), not a second copy of
#      torch. This cell finds both under /kaggle/input by itself, and with them
#      attached it needs no network at all. The model alone is ~17.4 GiB, close
#      to the 20 GB output cap, so stage it in a session of its own if saving
#      the version complains.
#
# Why this model: the competition ships gemma-4-31b-it-qat-w4a16-ct, a
# compressed-tensors W4A16 file that no peft/QLoRA loader accepts, so the
# adapter is trained against the normal (non-quantized) sibling of the same
# model - identical layer names and dimensions, which is what makes vLLM able
# to load the adapter back onto the quantized base at serving time.
#
# This cell mirrors `training/train_lora_sft.py`; keep the two in step.
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

WORKING_DIR = Path('/kaggle/working')
# INPUT_DIR is overridable so the input finders can be exercised off-Kaggle.
INPUT_DIR = Path(os.environ.get('SFT_INPUT_DIR', '/kaggle/input'))
AGENT_DIR = Path(globals().get('AGENT_DIR', WORKING_DIR / 'submission'))

OUT_DIR = WORKING_DIR / 'lora_out'          # checkpoints + final adapter
MODEL_NAME = 'unsloth/gemma-4-31B-it-unsloth-bnb-4bit'
MAX_SEQ_LEN = 8192
RANK = 16                                   # must be <= the server's max_lora_rank (128)
EPOCHS = 1.0
BATCH_SIZE = 1
GRAD_ACCUM = 8
LR = 2e-4
SAVE_STEPS = 25
LIMIT = 0                                   # >0 trains on only the first N examples

# True edits /kaggle/working/submission in place (the bundle the eval cell
# uses). False writes a separate copy so the scored bundle stays untouched -
# flip this to True once you have decided the adapter should ship.
INSTALL_IN_PLACE = False
ADAPTER_DIR_NAME = 'main_lora'

# The only two files the harness looks for in adapters/<slot>/. peft also writes
# tokenizer files next to them; they are skipped (they would ship as dead weight).
ADAPTER_FILES = ('adapter_model.safetensors', 'adapter_config.json')
# Must match scripts/package_submission.py ALLOWED_EXTENSIONS.
ALLOWED_ADAPTER_EXTENSIONS = {'.json', '.safetensors'}
TARGET_MODULES = [
    'q_proj', 'k_proj', 'v_proj', 'o_proj',
    'gate_proj', 'up_proj', 'down_proj',
]


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

def find_sft_data() -> Path:
    """Locate sft_train.jsonl anywhere under /kaggle/input."""
    override = os.environ.get('SFT_TRAIN_JSONL')
    if override and Path(override).exists():
        return Path(override)
    direct = INPUT_DIR / 'sft_train.jsonl'
    if direct.exists():
        return direct
    hits = sorted(INPUT_DIR.rglob('sft_train.jsonl'))
    if not hits:
        sys.exit(
            'ERROR: sft_train.jsonl not found under /kaggle/input.\n'
            '  Fix: upload training/data/ from the repo as a Kaggle Dataset and\n'
            '  attach it to this notebook, then re-run this cell.'
        )
    if len(hits) > 1:
        print(f'  note: {len(hits)} copies found, using {hits[0]}')
    return hits[0]


def find_local_model() -> Path | None:
    """A staged copy of the training base under INPUT_DIR, if one is attached.

    An L4 session is only offered with the competition attached, and those
    sessions have Internet disabled, so the base cannot be pulled from Hugging
    Face in the session that trains. Stage it once and attach it instead.
    """
    override = os.environ.get('SFT_MODEL_DIR')
    if override and (Path(override) / 'config.json').exists():
        return Path(override)
    for config in sorted(INPUT_DIR.glob('**/config.json')):
        parent = config.parent
        if not (parent / 'tokenizer_config.json').exists():
            continue
        if not any(parent.glob('*.safetensors')):
            continue
        try:
            meta = json.loads(config.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        if 'Gemma' in ' '.join(meta.get('architectures') or []):
            return parent
    return None


def find_wheelhouse() -> Path | None:
    """A directory of `.whl` files under INPUT_DIR to install unsloth from."""
    override = os.environ.get('SFT_WHEELHOUSE')
    if override and Path(override).is_dir():
        return Path(override)
    for path in sorted(INPUT_DIR.glob('**/wheelhouse')):
        if path.is_dir() and any(path.glob('*.whl')):
            return path
    return None


def install_unsloth(wheelhouse: Path | None) -> None:
    """Install unsloth, preferring an attached wheelhouse over PyPI.

    `--no-index` is what makes this work offline: it forbids PyPI entirely, so
    the install either comes out of the wheelhouse or fails loudly. Rebuild the
    wheelhouse in an Internet session if it fails.
    """
    if wheelhouse is None:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'unsloth'], check=True)
        return
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index',
                    '--find-links', str(wheelhouse), 'unsloth'], check=True)


def load_examples(path: Path, limit: int = 0) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    return rows[:limit] if limit else rows


def safetensors_lora_b_report(path: Path) -> dict:
    """Check that the trained adapter is not an all-zero no-op.

    The wheelhouse's sample adapters are no-ops (every lora_B is zero), so a
    trained adapter must clear this or the submission would change nothing.
    Pure stdlib - reads the safetensors header, no torch needed.
    """
    out = {}
    try:
        data = path.read_bytes()
        header_len = struct.unpack('<Q', data[:8])[0]
        header = json.loads(data[8:8 + header_len])
        blob = data[8 + header_len:]
        for name, info in header.items():
            if 'lora_B' not in name:
                continue
            start, end = info['data_offsets']
            raw = blob[start:end]
            if info['dtype'] == 'BF16':
                words = struct.unpack(f'<{len(raw) // 2}H', raw)
                vals = [struct.unpack('<f', struct.pack('<I', w << 16))[0] for w in words]
                out[name] = 'ALL ZERO' if not any(vals) else f'NONZERO (max {max(abs(v) for v in vals):.4g})'
            else:
                out[name] = f"{info['dtype']} (not checked)"
    except Exception as exc:  # noqa: BLE001 - diagnostic
        out[str(path)] = f'could not read: {exc!r}'
    return out


# ---------------------------------------------------------------------------
# sequences
# ---------------------------------------------------------------------------

def _ids(result) -> list[int]:
    """apply_chat_template returns a list, or a BatchEncoding on some versions."""
    if isinstance(result, dict):
        return list(result['input_ids'])
    if hasattr(result, 'input_ids'):
        return list(result.input_ids)
    return list(result)


def _as_parts(value):
    """Wrap a plain-string message body as a single text content part.

    FastModel.from_pretrained hands back Gemma 4's *processor*, and its
    apply_chat_template pre-scans every message for visual content:

        visuals = [c for c in message["content"] if c["type"] in ("image", "video")]

    A string body makes that loop walk the characters and index each one with
    "type", which is the `TypeError: string indices must be integers` this cell
    used to die on. The Gemma 4 chat template takes both shapes (it branches on
    `content is string` and `content is sequence`), so one text part renders the
    same prompt.

    Measured against the real chat_template.jinja over all 102 examples: the
    parts form is identical except for ONE extra space after the system turn,
    because the template's sequence branch does `item['text'] | trim + ' '`.
    That space sits in the masked prompt, so it never touches the loss.
    """
    return [{'type': 'text', 'text': value}] if isinstance(value, str) else value


def _chat_messages(messages: list[dict]) -> list[dict]:
    """Copy `messages`, rewriting every string body as a text part."""
    out = []
    for message in messages:
        message = dict(message)
        if 'content' in message:
            message['content'] = _as_parts(message['content'])
        out.append(message)
    return out


def _render(tokenizer, messages: list[dict], add_generation_prompt: bool) -> list[int]:
    """apply_chat_template that works for a processor and for a bare tokenizer."""
    kwargs = {'tokenize': True, 'add_generation_prompt': add_generation_prompt}
    try:
        return _ids(tokenizer.apply_chat_template(_chat_messages(messages), **kwargs))
    except (TypeError, KeyError):
        # No parts-based renderer: retry on the text tokenizer behind the
        # processor, which renders the same template without the visual pass.
        engine = getattr(tokenizer, 'tokenizer', None)
        if engine is None or engine is tokenizer:
            raise
        return _ids(engine.apply_chat_template(messages, **kwargs))


def build_sequence(example: dict, tokenizer, max_len: int):
    """Tokenise one example; only the assistant turn contributes to the loss.

    The system and user turns are context (labels -100). Rendering the
    conversation with and without the final assistant turn must agree on the
    prompt prefix, because apply_chat_template is deterministic.
    """
    messages = example['messages']
    if not messages or messages[-1].get('role') != 'assistant':
        raise ValueError(f"{example.get('id')}: last message is not the assistant turn")

    prompt_ids = _render(tokenizer, messages[:-1], add_generation_prompt=True)
    full_ids = _render(tokenizer, messages, add_generation_prompt=False)

    start = 0
    for a, b in zip(prompt_ids, full_ids):
        if a != b:
            break
        start += 1
    if start >= len(full_ids):
        raise ValueError(f"{example.get('id')}: empty assistant continuation")

    input_ids = full_ids[:max_len]
    labels = list(input_ids)
    for i in range(min(start, len(labels))):
        labels[i] = -100
    if all(l == -100 for l in labels):
        raise ValueError(f"{example.get('id')}: prompt alone exceeds max_seq_len={max_len}")
    return {'input_ids': input_ids, 'labels': labels, 'id': example.get('id')}


def make_collator(pad_token_id: int):
    import torch

    def collate(batch: list[dict]) -> dict:
        width = max(len(r['input_ids']) for r in batch)
        ids, labels, attn = [], [], []
        for r in batch:
            pad = width - len(r['input_ids'])
            ids.append(r['input_ids'] + [pad_token_id] * pad)
            labels.append(r['labels'] + [-100] * pad)
            attn.append([1] * len(r['input_ids']) + [0] * pad)
        return {
            'input_ids': torch.tensor(ids, dtype=torch.long),
            'labels': torch.tensor(labels, dtype=torch.long),
            'attention_mask': torch.tensor(attn, dtype=torch.long),
        }

    return collate


# ---------------------------------------------------------------------------
# environment
# ---------------------------------------------------------------------------

def ensure_gpu() -> None:
    import torch
    if not torch.cuda.is_available():
        sys.exit('ERROR: no GPU. Set Settings -> Accelerator to nvidiaL4 and restart the session.')
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        gib = props.total_memory / 1024 ** 3
        print(f'  GPU {i}: {props.name} ({gib:.1f} GiB)')
        if gib < 22:
            print(f'    WARNING: 31B QLoRA wants about 22 GiB; {gib:.1f} GiB may OOM. '
                  'Lower MAX_SEQ_LEN or use a bigger accelerator.')
    if not torch.cuda.is_bf16_supported():
        sys.exit(
            f'ERROR: {torch.cuda.get_device_name(0)} has no bf16 (compute capability 7.5).\n'
            '  Gemma 4 QLoRA needs bf16: without it Unsloth falls back to float32,\n'
            '  which does not fit the model and is ~4x slower. This is the T4 trap.\n'
            '  Fix: Settings -> Accelerator -> GPU nvidiaL4, then restart the session.'
        )


def hf_token() -> str | None:
    token = os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN')
    if token:
        return token
    try:  # Kaggle secret: Add-ons -> Secrets -> HF_TOKEN
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret('HF_TOKEN')
    except Exception:
        return None


def point_cache_away_from_output() -> None:
    """Keep the ~18 GB model cache out of /kaggle/working (20 GB output cap)."""
    for candidate in (Path('/kaggle/temp/hf_cache'), Path('/root/.cache/huggingface')):
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            probe = candidate / '.writable'
            probe.write_text('ok', encoding='utf-8')
            probe.unlink()
            os.environ['HF_HOME'] = str(candidate)
            print(f'  HF_HOME -> {candidate}')
            return
        except Exception:
            continue
    print('  WARNING: no writable cache dir found; the model cache may count toward the output cap')


def newest_checkpoint(out_dir: Path) -> str | None:
    best, best_step = None, -1
    for path in out_dir.glob('checkpoint-*'):
        m = re.search(r'checkpoint-(\d+)$', path.name)
        if m and path.is_dir() and int(m.group(1)) > best_step:
            best, best_step = str(path), int(m.group(1))
    return best


# ---------------------------------------------------------------------------
# install the adapter into the submission layout
# ---------------------------------------------------------------------------

def install_adapter(final_adapter: Path) -> Path:
    """Copy the adapter into <submission>/adapters/<slot>/ and enable the line.

    Returns (submission_root, adapter_dir, [(filename, bytes)], agent_yaml_line).
    """
    if INSTALL_IN_PLACE:
        target_root = AGENT_DIR
    else:
        target_root = WORKING_DIR / 'submission_with_adapter'
        if target_root.exists():
            shutil.rmtree(target_root)
        shutil.copytree(AGENT_DIR, target_root)

    dest = target_root / 'adapters' / ADAPTER_DIR_NAME
    dest.mkdir(parents=True, exist_ok=True)
    written, skipped = [], []
    for f in sorted(final_adapter.glob('*')):
        if f.name not in ADAPTER_FILES or f.suffix.lower() not in ALLOWED_ADAPTER_EXTENSIONS:
            skipped.append(f.name)  # the zip validator would reject other extensions
            continue
        shutil.copy2(f, dest / f.name)
        written.append((f.name, f.stat().st_size))
    if len(written) != len(ADAPTER_FILES):
        sys.exit(f'ERROR: expected {list(ADAPTER_FILES)} in {final_adapter}, found {[n for n, _ in written]};'
                 f' skipped {skipped}')
    if skipped:
        print(f'  skipped non-adapter files: {sorted(skipped)}')

    yml = target_root / 'agent.yaml'
    text = yml.read_text(encoding='utf-8')
    if re.search(r'(?m)^\s*adapter:\s*' + ADAPTER_DIR_NAME, text):
        line = f'adapter: {ADAPTER_DIR_NAME}'
    else:
        text, n = re.subn(r'(?m)^\s*#\s*adapter:\s*' + ADAPTER_DIR_NAME + r'.*$',
                          f'adapter: {ADAPTER_DIR_NAME}', text, count=1)
        if not n:
            sys.exit(f'ERROR: no commented `adapter: {ADAPTER_DIR_NAME}` line in {yml}')
        yml.write_text(text, encoding='utf-8')
        line = f'adapter: {ADAPTER_DIR_NAME} (uncommented)'
    return target_root, dest, written, line


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------
if __name__ == '__main__':  # True in a Kaggle cell, False when imported for testing

    print('== Cell F: LoRA SFT (stage 1) ==')
    print('\n[1/6] environment')
    ensure_gpu()
    point_cache_away_from_output()
    TOKEN = hf_token()
    print('  HF token:', 'found' if TOKEN else 'MISSING - a gated Gemma repo will 401. Add secret HF_TOKEN.')
    LOCAL_MODEL = find_local_model()
    WHEELHOUSE = find_wheelhouse()
    print('  base model:', f'staged at {LOCAL_MODEL}' if LOCAL_MODEL
          else f'{MODEL_NAME} from Hugging Face (needs Internet ON)')
    print('  unsloth:   ', f'offline wheelhouse at {WHEELHOUSE}' if WHEELHOUSE
          else 'PyPI (needs Internet ON)')
    if LOCAL_MODEL is None or WHEELHOUSE is None:
        print('    note: an L4 session (the only bf16 accelerator here) runs with Internet OFF,\n'
              '          so anything not staged above will fail. See the setup notes at the top.')

    print('\n[2/6] install unsloth')
    install_unsloth(WHEELHOUSE)

    print('\n[3/6] data')
    sft_path = find_sft_data()
    examples = load_examples(sft_path, LIMIT)
    print(f'  {sft_path} -> {len(examples)} examples')

    print('\n[4/6] model + LoRA')
    from unsloth import FastModel  # noqa: E402 - after the pip install above
    from transformers import Trainer, TrainingArguments  # noqa: E402

    model, tokenizer = FastModel.from_pretrained(
        model_name=str(LOCAL_MODEL) if LOCAL_MODEL else MODEL_NAME,
        max_seq_length=MAX_SEQ_LEN,
        load_in_4bit=True,
        full_finetuning=False,
        token=TOKEN,
    )
    model = FastModel.get_peft_model(
        model,
        r=RANK,
        lora_alpha=RANK * 2,
        lora_dropout=0.0,
        bias='none',
        target_modules=TARGET_MODULES,
        use_gradient_checkpointing='unsloth',
        random_state=3407,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    rows, skipped = [], []
    for example in examples:
        try:
            rows.append(build_sequence(example, tokenizer, MAX_SEQ_LEN))
        except ValueError as exc:
            skipped.append(str(exc))
    print(f'  {len(rows)} sequences built, {len(skipped)} skipped')
    for reason in skipped[:5]:
        print(f'    SKIP {reason}')
    if not rows:
        sys.exit('ERROR: no trainable sequences')

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint = newest_checkpoint(OUT_DIR)
    print(f'  resume point: {checkpoint or "none (fresh run)"}')

    print('\n[5/6] train')
    started = time.time()
    trainer = Trainer(
        model=model,
        train_dataset=rows,
        data_collator=make_collator(tokenizer.pad_token_id),
        args=TrainingArguments(
            output_dir=str(OUT_DIR),
            per_device_train_batch_size=BATCH_SIZE,
            gradient_accumulation_steps=GRAD_ACCUM,
            num_train_epochs=EPOCHS,
            learning_rate=LR,
            lr_scheduler_type='cosine',
            warmup_ratio=0.03,
            logging_steps=1,
            save_strategy='steps',
            save_steps=SAVE_STEPS,
            save_total_limit=2,
            optim='adamw_8bit',
            bf16=True,
            report_to='none',
            seed=3407,
        ),
    )
    trainer.train(resume_from_checkpoint=checkpoint)
    print(f'  trained in {time.time() - started:.0f}s ({trainer.state.global_step} steps)')

    final_adapter = OUT_DIR / 'final_adapter'
    if final_adapter.exists():
        shutil.rmtree(final_adapter)
    model.save_pretrained(str(final_adapter))
    tokenizer.save_pretrained(str(final_adapter))
    print(f'  saved {final_adapter}')

    print('\n[6/6] install into the submission layout')
    root, dest, written, line = install_adapter(final_adapter)
    print(f'  {root}')
    for name, size in written:
        print(f'    adapters/{ADAPTER_DIR_NAME}/{name}  ({size / 1024 ** 2:.1f} MiB)')
    print(f'  agent.yaml: {line}')

    print('\n== no-op check (the wheelhouse sample adapters fail this) ==')
    for f in sorted(dest.glob('*.safetensors')):
        for name, verdict in safetensors_lora_b_report(f).items():
            print(f'  {name}: {verdict}')

    print('\n== done ==')
    print(f'  adapter at:      {dest}')
    print(f'  submission root: {root}' + ('' if INSTALL_IN_PLACE else '  (a COPY; set INSTALL_IN_PLACE=True to edit the real bundle)'))
    if not INSTALL_IN_PLACE:
        print('  to test or ship this bundle, put this line BEFORE the packaging cell')
        print(f"  (it reads AGENT_DIR):  AGENT_DIR = Path('{root}')")
        print('  the packaging cell then writes /kaggle/working/submission.zip from it.')
    print('  next: start a FRESH session, start vLLM with this bundle, and A/B it')
    print('        against the base on training/data/sft_holdout.jsonl tasks.')
    print('  resume: re-run this cell; it picks up the newest checkpoint under')
    print(f'          {OUT_DIR}')
