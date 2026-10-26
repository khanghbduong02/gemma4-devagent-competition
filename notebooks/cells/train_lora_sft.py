# Cell F - Stage 1 SFT: train a LoRA adapter on the gold patches, then install
# it into the submission layout.
#
# Run this in a GPU session (Accelerator: nvidiaL4 for this competition). It
# loads the 4-bit Gemma 4 31B from the attached dataset, trains a rank-8 q/v LoRA
# of sft_train.jsonl, checkpoints to /kaggle/working so a later session can
# resume - but ONLY from a checkpoint this same recipe AND this same data wrote
# (see resumable_checkpoint: a leftover checkpoint from an earlier recipe used
# to take the run down inside peft's load_state_dict, after the ladder had
# already spent its probes; and a same-recipe checkpoint from an earlier dataset
# is worse - it resumes at zero steps left and re-saves the OLD weights as the
# new run's output, with a REAL verdict and no error anywhere) - and copies the
# finished adapter into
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
#   2. Attach the public dataset `mitahi1810/gemma-4-31b-it-unsloth-bnb-4bit`
#      (Add Input -> Datasets). Do NOT download the base model: see below.
#   3. Attach a wheelhouse built in an Internet session - a `**/wheelhouse`
#      directory of `.whl` files, about 150 MB - because an L4 session has no
#      network and PyPI is unreachable there.
#
#   No Hugging Face token is needed anywhere. `unsloth/gemma-4-31B-it-unsloth-
#   bnb-4bit` is NOT gated - the hub API answers "gated": false for it - so
#   there is no licence to accept and nothing to 401. Create the `HF_TOKEN`
#   secret only if the staging recipe at the bottom of this header ever
#   reports a real 401.
#
# Why not download the base model into the training session?
#
#   Because an offline L4 session cannot persist it. The 4-bit repo is
#   19,081,791,721 B = 19.08 GB (17.77 GiB) of shards, and Kaggle caps
#   /kaggle/working at 19.5 GB while measuring nearer 18 GB free. Two
#   attempts died on exactly that: first `os error 28` inside xet_get (Xet
#   keeps a second copy of the file under local_dir), then `os error 28`
#   inside http_get once Xet was off, with the 4,161 MB shard refused at
#   3,065 MB free. No setting makes 19.08 GB of payload fit a 19.5 GB cap.
#
#   The base is already on Kaggle as a dataset, so this cell never downloads
#   it. `mitahi1810/gemma-4-31b-it-unsloth-bnb-4bit` was checked file by file
#   against the hub on 2026-10-06 and every size matches:
#
#     model-00001-of-00004.safetensors    4,955,672,168   (same at the hub)
#     model-00002-of-00004.safetensors    4,968,118,751   (same at the hub)
#     model-00003-of-00004.safetensors    4,996,516,483   (same at the hub)
#     model-00004-of-00004.safetensors    4,161,484,319   (same at the hub)
#     model.safetensors.index.json              349,481
#     tokenizer.json                         32,169,626
#     config.json                                 5,586
#     processor_config.json                       1,688
#     generation_config.json                        208
#     README.md / .gitattributes         27,903 / 1,570
#
#   That is unsloth/gemma-4-31B-it-unsloth-bnb-4bit at revision
#   8e256fc6d63003fc0ca8c91b976e6dcc38433385. Its chat_template.jinja is
#   16,934 B, sha256
#   94899c0f917d93f6fe81c95744d1e8ddab2d21d39228d2e4aec1fb2a25bff413 - which
#   is byte-identical to the chat template of the SERVED competition
#   checkpoint (gemma-4-31b-it-qat-w4a16-ct). That matters more than the
#   weights: the template decides the tokenization and where the loss mask
#   falls, and sft_train.jsonl was rendered with exactly this template. The
#   hub copy of that file is a DIFFERENT, larger template, so the dataset is
#   the more faithful choice here, not a compromise. Its
#   tokenizer_config.json differs from the hub copy only inside the embedded
#   chat_template string - <pad>, <eos>, padding_side=left and
#   response_schema are identical - and tokenizer.json matches byte for byte.
#
#   `find_local_model()` finds the mount by itself (a Gemma config.json with
#   tokenizer_config.json and *.safetensors beside it) and report_base_dir()
#   prints the shard sizes and the template digest, so the log proves which
#   bytes this run trained on. SFT_MODEL_DIR overrides the choice.
#
# Staging your own copy instead? Download OUTSIDE /kaggle/working and publish
# it as a DATASET, not as a notebook output: a dataset is not subject to the
# 19.5 GB cap, and the publish step runs server-side. In a session that is
# NOT attached to the competition, Internet ON and NO GPU (staging is pure
# network and disk, so it must not spend GPU hours):
#
#     !df -h /kaggle/temp                     # confirm more than 20 GB free
#     !pip uninstall -y hf-xet                # the reliable way to turn Xet off
#     import os
#     os.environ['HF_HUB_DISABLE_XET'] = '1'  # some versions ignore the flag
#     from huggingface_hub import snapshot_download
#     snapshot_download('unsloth/gemma-4-31B-it-unsloth-bnb-4bit',
#                       local_dir='/kaggle/temp/model', max_workers=1)
#
#   Then publish it from that same session - Kaggle own recipe for datasets
#   larger than 20 GB is their notebook "How to create very large datasets
#   from a notebook": put the Kaggle username and key in the notebook secrets
#   KAGGLE_USERNAME and KAGGLE_KEY, write a dataset-metadata.json into the
#   directory, and run
#
#     !kaggle datasets create -p /kaggle/temp/model -r zip
#
#   Two catches: a private dataset is capped at 20 GB and this one is
#   19.08 GB, and /kaggle/temp is scratch that dies with the session, so the
#   upload has to succeed in that session. The wheelhouse has neither problem
#   (about 150 MB - `pip download` resolves against the installed packages, so
#   it is only what unsloth adds, not a second copy of torch) and can still be
#   saved as that notebook version output with Save Version -> Save & Run All
#   (Commit), which re-runs it in a fresh session and keeps /kaggle/working.
#   Do NOT use Save & Run All on THIS notebook: it would retrain from scratch
#   and spend another L4 slot.
#
# Why this model: the competition ships gemma-4-31b-it-qat-w4a16-ct, a
# compressed-tensors W4A16 file that no peft/QLoRA loader accepts, so the
# adapter is trained against the normal (non-quantized) sibling of the same
# model - identical layer names and dimensions, which is what makes vLLM able
# to load the adapter back onto the quantized base at serving time.
#
# Two loaders, one cell.
#
# BACKEND='auto' (the default) tries Unsloth first and, if its training
# forward+backward preflight fails at every length rung, tears that model down
# and reloads the SAME 4-bit weights with plain transformers + peft + bitsandbytes. That fallback exists
# because Unsloth 2026.10.1 with transformers 5.16.1 is broken for Gemma 4 here:
# it rewrites ALL_ATTENTION_FUNCTIONS['sdpa'] and generates its own copy of the
# attention into unsloth_compiled_cache, and the first training step raises
#
#   ValueError: too many values to unpack (expected 4)
#
# from repeat_kv() in transformers/integrations/sdpa_attention.py, because the
# key that reaches SDPA has more than 4 dims. UNSLOTH_GEMMA4_FLASH_SLIDING=0
# does not help: that flag only gates the fast kernel, never the wrapper, and
# the failure happens in the original SDPA the router falls back to anyway.
# (Both facts come from the Unsloth sources: the router installs itself into
# ALL_ATTENTION_FUNCTIONS['sdpa'] unconditionally and passes query/key/value
# through untouched, and the 31B has num_kv_shared_layers = 0, so its KV-sharing
# patches are no-ops.) BACKEND='unsloth' reproduces the breakage on purpose;
# BACKEND='torch' skips the Unsloth load entirely, which saves a few minutes.
#
# The decision is made by preflight(): real forward+backward in training mode,
# bf16 autocast and `mm_token_type_ids` (the Unsloth Trainer patch injects it).
# It tries 8192->512, rebuilding rows at each exact rung, with ranks agreeing
# before proceeding. It runs BEFORE Trainer exists. Checkpoints are written per
# backend (lora_out/unsloth, lora_out/torch) so a resume can never mix the two.
#
# [2/6] runs for both backends, not just the Unsloth one: the same command
# resolves bitsandbytes, peft and accelerate, and that command is the one
# already proven to work in this session. The stock backend simply never imports
# unsloth, so none of its patches are installed.
#
# This cell mirrors `training/train_lora_sft.py`; keep the two in step.
import array
import hashlib
import json
import math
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
# sha256 of chat_template.jinja in the served competition checkpoint
# (gemma-4-31b-it-qat-w4a16-ct) - and, byte for byte, in the Kaggle dataset this
# cell is meant to load. The template fixes the tokenization and the loss mask,
# so a mount carrying a different one deserves a warning.
SERVED_TEMPLATE_SHA256 = '94899c0f917d93f6fe81c95744d1e8ddab2d21d39228d2e4aec1fb2a25bff413'
MAX_SEQ_LEN = 8192
# Rungs the preflight descends when a full-length forward does not fit. The
# cross-entropy loss is the memory wall at this vocab size: stock transformers
# (4.x through 5.19) never chunks it -- ForCausalLMLoss does logits.float()
# on the whole [B, S, V] tensor, a ~V*seq*4*3-byte transient that OOMs a 22 GiB
# L4 at EVERY rung once the loaded baseline is ~21.6 GiB (log 2026-10-11:
# even seq 512 died trying to allocate 22 MiB). So neither preflight nor
# training uses the stock loss: chunked_causal_loss forwards without labels
# (bf16 logits, no float upcast) and runs float cross-entropy 256 rows at a
# time. The remaining wall is the bf16 logits themselves (~V*seq*2 bytes:
# 4.3 GiB at 8192), which is what the ladder now probes. Each OOM rung aborts
# seconds in, so the ladder costs seconds per rung -- not a 15-minute session
# per guess.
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
# persistent state and DDP's buckets, ~0.16 GiB. Being wrong is asymmetric: a
# probe that fails holds its graph and shrinks the budget every later rung is
# measured against.
RUNG_SAFETY = 0.90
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
SCRIPT_REVISION = 'v22-target-modules'
RANK = 8                                    # must be <= the server's max_lora_rank (128)
EPOCHS = 1.0
BATCH_SIZE = 1
GRAD_ACCUM = 8
LR = 2e-4
SAVE_STEPS = 25
LIMIT = 0                                   # >0 trains on only the first N examples
SMOKE = False                               # True tests one example at 1024 then 512

# Which loader trains. 'auto' tries unsloth, verifies forward+backward at descending
# sequence lengths, and falls back to plain transformers + peft + bitsandbytes when that check
# fails - which is what happens on this image (see the header). 'torch' skips
# the unsloth load altogether and saves a few minutes.
BACKEND = 'auto'                            # 'auto' | 'unsloth' | 'torch'
BACKEND_ORDER = {
    'auto': ('unsloth', 'torch'),
    'unsloth': ('unsloth',),
    'torch': ('torch',),
}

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
# q_proj+v_proj only (the original LoRA recipe): the v11 ladder died inside
# the FORWARD at every rung with the full 7-projection rank-16 adapter
# (122M fp32 params+grads ~= 1 GiB on a ~21.6 GiB baseline), so the static
# footprint itself must shrink. q/v at rank 8 is ~17M params; every name is
# still inside the served base, so the adapter loads at inference unchanged.
TARGET_MODULES = ['q_proj', 'v_proj']
# TARGET_MODULES as bare suffixes also match the vision tower's attention/MLP
# projections (1152x1152, wrapped in Gemma4ClippableLinear around a Linear4bit).
# Stock peft dispatches on the wrapper instance and raises ValueError:
# "Target module Gemma4ClippableLinear(...) is not supported" (DDP attempt 2,
# log 2026-10-10 22:38). The SFT data is text-only, so the vision tower has no
# gradients to train anyway - exclude it at injection time instead of pruning
# its zeroed tensors out of the adapter afterwards (scripts/prune_adapter.py was
# the post-hoc fix for the Unsloth path's same byproduct, and vLLM 0.19.1
# rejects every one of those keys). peft >= 0.14 checks exclude_modules BEFORE
# target matching (tuners/tuners_utils.py check_target_module_exists), and a
# string is a regex matched with re.fullmatch against the full module name,
# which is what catches the tower's descendants. Unsloth's FastModel ignores
# the arg if it does not know it, so pass exclude_modules ONLY to the
# plain-peft loader via TARGETS_PEFT below.
EXCLUDE_MODULES = r'.*\b(vision_tower|multi_modal_projector)\b.*'
TARGETS_PEFT = {'target_modules': TARGET_MODULES, 'exclude_modules': EXCLUDE_MODULES}
TARGETS_UNSLOTH = {'target_modules': TARGET_MODULES}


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


def report_base_dir(model_dir: Path) -> None:
    """Print the staged shards and the chat template digest for the run log.

    Cheap stdlib check, no torch. A truncated mount and a template that is not
    the one the SFT data was rendered with are the two ways an attached base
    silently trains the wrong thing, so say what was mounted out loud.
    """
    index = model_dir / 'model.safetensors.index.json'
    if index.exists():
        try:
            weight_map = json.loads(index.read_text(encoding='utf-8'))['weight_map']
        except (OSError, ValueError, KeyError):
            weight_map = {}
        for name in sorted(set(weight_map.values())):
            shard = model_dir / name
            size = f'{shard.stat().st_size / 2**30:.2f} GiB' if shard.exists() else 'MISSING'
            print(f'    shard {name}: {size}')
    template = model_dir / 'chat_template.jinja'
    if not template.exists():
        print('    note: no chat_template.jinja here; the tokenizer supplies the template')
        return
    digest = hashlib.sha256(template.read_bytes()).hexdigest()
    print(f'    chat_template.jinja: {template.stat().st_size} B sha256 {digest}')
    if digest == SERVED_TEMPLATE_SHA256:
        print('    template matches the served competition checkpoint')
    else:
        print('    WARNING: template differs from the served competition checkpoint;')
        print('             tokenization and loss mask may not match what gets scored')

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
    """Install the training stack, preferring an attached wheelhouse over PyPI.

    `--no-index` is what makes this work offline: it forbids PyPI entirely, so
    the install either comes out of the wheelhouse or fails loudly. Rebuild the
    wheelhouse in an Internet session if it fails.

    This runs for BOTH backends, not just the Unsloth one: the same command is
    what resolves bitsandbytes, peft and accelerate, and it is the command that
    is already proven to work in this session. The torch backend simply never
    imports unsloth, so none of its runtime patches are installed.
    """
    if wheelhouse is None:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'unsloth'], check=True)
        return
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index',
                    '--find-links', str(wheelhouse), 'unsloth'], check=True)


def load_examples(path: Path, limit: int = 0) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    return rows[:limit] if limit else rows


# safetensors dtype -> bytes per value / (array code for the raw words, mask
# that clears the sign bit). `array` and `struct` are stdlib, so this runs with
# no torch and no numpy.
_LORA_B_WIDTH = {'F32': 4, 'F16': 2, 'BF16': 2}
_LORA_B_WORDS = {'F32': ('I', 0x7FFFFFFF), 'F16': ('H', 0x7FFF), 'BF16': ('H', 0x7FFF)}


def _peak_abs(raw: bytes, dtype: str) -> tuple[int, float]:
    """(element count, max |value|) of one lora_B tensor, in pure stdlib.

    Zeroed bytes are the no-op signature - peft initialises lora_B to zeros, so
    a lora_B that never received a gradient is still zero to the last bit - and
    the byte scan that condemns one runs at C speed. Otherwise the maximum is
    taken over the *bit patterns* rather than over floats: IEEE-754
    non-negatives are monotonic in their unsigned encoding, so clearing the sign
    bit and keeping the largest word is exactly max |value|, without ever
    materialising a million Python floats.
    """
    width = _LORA_B_WIDTH[dtype]
    if len(raw) % width:
        raise ValueError(f'{len(raw)} bytes is not a whole number of {dtype} values')
    count = len(raw) // width
    if not any(raw):
        return count, 0.0
    code, mask = _LORA_B_WORDS[dtype]
    words = array.array(code)
    words.frombytes(raw)
    if sys.byteorder == 'big':      # a safetensors payload is little-endian
        words.byteswap()
    peak = max(word & mask for word in words)
    if dtype == 'BF16':             # bfloat16 is the top half of a float32
        peak <<= 16
        code, fmt = 'I', '<f'
    elif dtype == 'F32':
        code, fmt = 'I', '<f'
    else:
        code, fmt = 'H', '<e'
    return count, struct.unpack(fmt, struct.pack('<' + code, peak))[0]


def safetensors_lora_b_report(path: Path) -> dict:
    """Peak |value| of every `lora_B` in an adapter shard, with no torch.

    A dtype cannot tell a trained adapter from an untrained one - both store
    F32 - which is why the first run's check printed "(not checked)" for all of
    them and proved nothing. The values can, so they are what gets read.

    Returns {'path', 'bytes', 'sha256', 'tensors': {name: (count, peak)},
    'unknown': {name: dtype}, 'error'}. A safetensors file is a JSON header
    plus a raw little-endian blob, so stdlib is enough. The sha256 is what
    tells two same-shaped builds apart: counts and sizes match across runs
    of one recipe, only the fingerprint differs.
    """
    report = {'path': str(path), 'bytes': 0, 'sha256': None, 'tensors': {}, 'unknown': {}, 'error': None}
    try:
        data = path.read_bytes()
        report['sha256'] = hashlib.sha256(data).hexdigest()
        header_len = struct.unpack('<Q', data[:8])[0]
        header = json.loads(data[8:8 + header_len])
        blob = data[8 + header_len:]
        report['bytes'] = len(data)
        for name, info in header.items():
            if 'lora_B' not in name:
                continue            # lora_A is random at init, so it proves nothing
            start, end = info['data_offsets']
            if info['dtype'] in _LORA_B_WIDTH:
                report['tensors'][name] = _peak_abs(blob[start:end], info['dtype'])
            else:
                report['unknown'][name] = info['dtype']
    except Exception as exc:        # noqa: BLE001 - this is a diagnostic
        report['error'] = repr(exc)
    return report


def _plural(count: int, noun: str) -> str:
    return f'{count:,} {noun}' + ('' if count == 1 else 's')


def _short(name: str) -> str:
    """`base_model.model.model.language_model.layers.7.x.lora_B.weight` -> `layers.7.x`."""
    return name.split('language_model.', 1)[-1].replace('.lora_B.weight', '')


def print_adapter_report(path: Path, indent: str = '  ') -> str:
    """Print whether one adapter shard changes the model. Returns the verdict.

    Only the language tower decides. sft_train.jsonl is text-only, so the
    vision tower's LoRA never receives a gradient and its lora_B stays at its
    zero initialisation - in a perfectly good run. Judging the file as a whole
    would call every real adapter a no-op; judging the dtype calls everything
    unproven, which is what the first run printed.
    """
    report = safetensors_lora_b_report(path)
    if report['error']:
        print(f'{indent}{path}: UNREADABLE - {report["error"]}')
        return 'UNREADABLE'
    tensors = report['tensors']
    lm = {n: v for n, v in tensors.items() if 'language_model.' in n}
    other = {n: v for n, v in tensors.items() if 'language_model.' not in n}
    values = sum(count for count, _ in tensors.values())
    print(f'{indent}{path}: {_plural(len(tensors), "lora_B tensor")},'
          f' {_plural(values, "value")}, {report["bytes"] / 1024 ** 2:.1f} MiB')
    print(f'{indent}  sha256: {report["sha256"]} (equal hashes are the same file,'
          ' so a fresh train must print a new fingerprint)')
    if not lm:
        print(f'{indent}  VERDICT: SUSPECT - no language_model lora_B at all,'
              ' so this adapter cannot change the served model')
        return 'SUSPECT'
    dead = sorted(n for n, (_, peak) in lm.items() if peak == 0.0)
    alive = {n: peak for n, (_, peak) in lm.items() if peak != 0.0}
    if alive:
        best = max(alive, key=lambda n: alive[n])
        worst = min(alive, key=lambda n: alive[n])
        span = (f'{alive[worst]:.4g} .. {alive[best]:.4g}' if worst != best
                else f'{alive[best]:.4g}')
        where = _short(best) if worst == best else f'{_short(worst)} .. {_short(best)}'
        print(f'{indent}  language_model: {len(alive)}/{len(lm)} non-zero,'
              f' |value| {span} ({where})')
    if dead:
        print(f'{indent}  language_model all-zero: {len(dead)} of {len(lm)}')
        for name in dead[:5]:
            print(f'{indent}    {_short(name)}')
        if len(dead) > 5:
            print(f'{indent}    ... and {len(dead) - 5} more')
    if other:
        live = sum(1 for _, peak in other.values() if peak)
        print(f'{indent}  other towers: {_plural(len(other), "lora_B tensor")}, {live} non-zero'
              ' (zeros are expected here: the SFT data is text-only)')
    if report['unknown']:
        print(f'{indent}  skipped unknown dtypes: {sorted(set(report["unknown"].values()))}')
    if [n for n, peak in alive.items() if not math.isfinite(peak)]:
        print(f'{indent}  VERDICT: DIVERGED - a lora_B holds inf/nan, so retrain at a'
              ' lower LR rather than shipping this')
        return 'DIVERGED'
    if dead:
        verdict = 'NO-OP' if len(dead) == len(lm) else 'PARTIAL'
        print(f'{indent}  VERDICT: {verdict} - the zeroed tensors above would not move,'
              ' so this adapter is not a usable update')
        return verdict
    print(f'{indent}  VERDICT: REAL - every language_model lora_B is non-zero,'
          ' so the adapter does change the model')
    return 'REAL'


# ---------------------------------------------------------------------------
# sequences
# ---------------------------------------------------------------------------

def _ids(result) -> list[int]:
    """apply_chat_template returns a list, or a BatchEncoding on some versions.

    Note the danger this guards: BatchEncoding IS a dict, and bare `list(x)`
    then yields the KEYs ('input_ids', 'attention_mask'). The standalone
    training script (v5) still had that bare list() and every DDP rank
    skipped all 102 examples with 'empty assistant continuation' because both
    renders became the 2-element key list (log 2026-10-10 23:19)."""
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

    When the rendered sequence exceeds max_len the PROMPT is cut at the front,
    not the assistant turn at the tail. The right-truncation this cell used
    before heroically ate exactly the tokens the loss falls on: measured over
    the exported set the prompt alone runs p50 ~5.4k / max ~10.3k tokens, so at
    MAX_SEQ_LEN=8192 the tail cut (or fully skipped) the long examples - the
    same ones, the big gold patches, that carry most of the signal, and it is
    why the torch loader skipped two examples the Unsloth path did not. With
    left-truncation the loss target survives every example (BOS is kept at
    index 0), and `prompt_truncated` in the row lets the run log count how
    often the cut fired instead of hiding it in a skip.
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

    n = len(full_ids)
    if n <= max_len:
        input_ids, assistant_start, truncated = full_ids, start, False
    else:
        # Drop the head of the prompt: keep index 0 (BOS) and the entire tail.
        # full_ids[drop+1:] shifts down by `drop`, so the assistant turn that
        # started at `start` now starts at max(start - drop, 1) - index 0 is
        # BOS and stays masked whatever happened to the prompt.
        drop = n - max_len
        input_ids = [full_ids[0]] + full_ids[drop + 1:]
        assistant_start = max(start - drop, 1)
        truncated = True

    labels = list(input_ids)
    for i in range(min(assistant_start, len(labels))):
        labels[i] = -100
    if all(l == -100 for l in labels):
        raise ValueError(f"{example.get('id')}: no assistant tokens fit max_seq_len={max_len}")
    return {'input_ids': input_ids, 'labels': labels, 'id': example.get('id'),
            'prompt_truncated': truncated}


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


def build_rows(examples: list[dict], tokenizer, max_len: int):
    """Build rows at this exact rung; probe and Trainer use the same rows."""
    rows, skipped, truncated = [], [], 0
    for example in examples:
        try:
            row = build_sequence(example, tokenizer, max_len)
            truncated += bool(row.pop('prompt_truncated', False))
            rows.append(row)
        except ValueError as exc:
            skipped.append(str(exc))
    return rows, skipped, truncated


def preflight_batch(rows: list[dict], pad_token_id: int, batch_size: int = 1) -> dict:
    """The longest `batch_size` rows, so the probe IS the shape training runs.

    Every row is built at exactly this rung's length, so the batch's sequence
    length is the rung either way; the row COUNT is the part that has to match,
    because the cost is per token in the step. BATCH_SIZE is a documented knob,
    and a probe that kept measuring one row would under-report a step that wide
    by exactly the amount that fills the card.
    """
    ordered = sorted(rows, key=lambda row: len(row['input_ids']), reverse=True)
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

    labels = batch['labels']
    inputs = {k: v for k, v in batch.items() if k != 'labels'}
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
    path = ('chunked head (no [B, S, V] logits)' if backbone is not None else
            'FULL FORWARD - the text backbone was not reachable, so every logit '
            'materializes here')
    key = f'{path}|wrapped={unwrapped is not model}'
    if key not in _LOSS_PATHS_REPORTED:
        _LOSS_PATHS_REPORTED.add(key)
        suffix = ' (through the Trainer wrapper)' if unwrapped is not model else ''
        print(f'loss path: {path}{suffix}')
    if backbone is not None:
        # Path A: no [B, S, V] tensor is ever built. The full-model forward
        # allocates ALL logits before any loss code runs -- 2.15 GiB at
        # S=4096, 4.29 GiB at 8192 -- which is precisely the 2.00 GiB alloc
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
                                       reduction='sum', ignore_index=-100)
                total = term if total is None else total + term
                denom += int((part != -100).sum())
                del piece
    else:
        # Path B: this wrapper does not expose a separable text backbone and
        # output head, so fall back to the full forward. Correct, just bigger
        # -- and the log says which path ran, so a passing rung is never
        # mistaken for one that took the cheap route.
        outputs = model(**inputs)
        logits = getattr(outputs, 'logits', None)
        if logits is None:
            raise RuntimeError('the forward returned no logits, so no loss can be built')
        vocab = logits.shape[-1]
        shifted = logits[:, :-1, :]  # view, no copy; the per-chunk copy is below
        for b in range(rows):
            targets = labels[b, 1:]
            for start in range(0, cols, LOSS_CHUNK):
                stop = min(start + LOSS_CHUNK, cols)
                piece = shifted[b, start:stop, :].contiguous().float()
                part = targets[start:stop]
                term = F.cross_entropy(piece.view(-1, vocab), part,
                                       reduction='sum', ignore_index=-100)
                total = term if total is None else total + term
                denom += int((part != -100).sum())
                del piece
    if denom == 0 or total is None:
        raise RuntimeError('no unmasked label tokens in this batch')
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
        for name in ('module', '_orig_mod'):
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
    getter = getattr(model, 'get_output_embeddings', None)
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
    base = getattr(model, 'base_model', model)
    found = []

    def collect(node, depth):
        if node is None or depth > 3:
            return
        found.append(node)
        for name in ('language_model', 'text_model', 'model'):
            collect(getattr(node, name, None), depth + 1)

    collect(getattr(base, 'model', base), 0)
    for node in found:
        if hasattr(node, 'layers') and callable(getattr(node, 'forward', None)):
            return node, head
    return None, None


def _backbone_hidden(backbone, inputs: dict):
    """Last hidden state from the text stack, ignoring vision-only inputs."""
    taken = {k: v for k, v in inputs.items()
             if k in ('input_ids', 'attention_mask', 'position_ids')}
    out = backbone(**taken, use_cache=False, return_dict=True)
    hidden = getattr(out, 'last_hidden_state', None)
    if hidden is None:
        states = getattr(out, 'hidden_states', None)
        hidden = states[-1] if states else None
    if hidden is None:
        raise RuntimeError('the text backbone returned no hidden states')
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
    config = getattr(_unwrap_wrappers(model), 'config', None)
    inner = (config.get('text_config') if isinstance(config, dict)
             else getattr(config, 'text_config', None))
    for holder in (config, inner):
        if holder is None:
            continue
        if isinstance(holder, dict):
            value = holder.get('final_logit_softcapping')
        else:
            value = getattr(holder, 'final_logit_softcapping', None)
        if value:
            return float(value)
    return 0.0


def report_memory(tag: str) -> None:
    """Print the resident GPU bytes so a log can be read without guessing."""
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
    areas = ('vision_tower', 'audio_tower', 'embed_tokens', 'lm_head',
             'multi_modal_projector', 'per_layer', 'layers')
    for name, param in model.named_parameters():
        low = name.lower()
        area = next((a for a in areas if a in low), name.split('.')[0] if '.' in name else name)
        dtype = str(param.dtype).replace('torch.', '')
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
        if name.endswith('vision_tower'):
            tower = module
            break
    if tower is None:
        print('vision tower: none found; nothing parked')
        return
    gib = 1024 ** 3
    before = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
    try:
        tower.to('cpu')
    except Exception as exc:  # noqa: BLE001 - parking is an optimization, never fatal
        print(f'vision tower: could not park ({type(exc).__name__}: {exc}); left in place')
        return
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        after = torch.cuda.memory_allocated()
        print(f'vision tower parked on CPU: {before / gib:.2f} -> {after / gib:.2f} GiB allocated')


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

    A factory because Trainer is imported late in the cell (so the offline
    checks work without torch); the cell calls make_chunked_trainer(Trainer)
    at the single Trainer(...) call site.
    """

    class ChunkedCausalTrainer(base):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            loss = chunked_causal_loss(model, dict(inputs))
            if return_outputs:
                return loss, {}
            return loss

    return ChunkedCausalTrainer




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
    if torch.cuda.device_count() > 1:
        # Kaggle's L4x4 option exposes 4 L4s to ONE python process, but the
        # torch backend's device_map='auto' only SHARDS the model across them:
        # each layer sits on a different card and training stays sequential, so
        # wall-clock is ~1x, not 4x. Real parallelism on this setup is DDP,
        # which needs a separate launch: see train_lora_ddp.py in this folder.
        print(f'  {torch.cuda.device_count()} GPUs visible. This cell shards the'
              ' model across them (device_map=auto) but does NOT parallelise the'
              ' training step: for 4x throughput run train_lora_ddp.py instead'
              ' (see header).')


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


def parse_target_modules(spec: str) -> list[str]:
    """Comma-separated projection names -> sorted unique list (validated)."""
    names = sorted({p.strip() for p in spec.split(',') if p.strip()})
    allowed = {'q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'}
    unknown = [n for n in names if n not in allowed]
    if not names:
        raise ValueError('--target-modules is empty')
    if unknown:
        raise ValueError(f'unknown target modules: {unknown} (allowed: {sorted(allowed)})')
    return names


def lora_recipe(rank: int, targets: list[str] | None = None) -> dict:
    """The adapter this run trains, as peft records it in adapter_config.json."""
    return {'r': rank, 'lora_alpha': rank * 2,
            'target_modules': sorted(targets if targets is not None else TARGET_MODULES)}


def lora_config_mismatch(checkpoint, recipe: dict) -> str | None:
    """Why this checkpoint cannot be resumed into this run, or None when it can.

    /kaggle/working survives a restart, so a checkpoint an earlier revision left
    in OUT_DIR is whatever newest_checkpoint() finds - and the 2026-10-11 run
    died exactly there, inside peft's load_state_dict, with ~400 lines of
    "size mismatch for ... lora_A.default.weight", AFTER the ladder had spent its
    probes and a model load. It had resumed checkpoint-13, which holds the
    pre-diet rank-16, 7-projection adapter, into the rank-8 q/v model. peft
    writes its own config next to every checkpoint, so the verdict is readable
    before Trainer is constructed instead of after it dies.

    Only the shape-defining keys are compared. r and target_modules decide which
    tensors have to match; lora_alpha decides the scale they were trained with,
    and silently resuming across a changed alpha would keep the optimizer state
    that belongs to the other one.
    """
    try:
        saved = json.loads((Path(checkpoint) / 'adapter_config.json')
                           .read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        return f'{type(exc).__name__} reading adapter_config.json'
    for key, want in recipe.items():
        got = saved.get(key)
        if key == 'target_modules' and got is not None:
            got = sorted(got)
        if got != want:
            return f'{key}={got!r} there, {want!r} here'
    return None


RESUME_META = 'resume_meta.json'


def data_id(examples: list[dict], sft_path: Path) -> dict:
    """What this run trains on, for the resume gate below.

    `/kaggle/working` survives a restart, so newest_checkpoint() can hand back
    a checkpoint from an earlier *dataset*: same recipe, fully trained, zero
    steps left to run. Resuming it re-saves its weights as this run's output -
    on 2026-10-17 final_adapter came back byte-identical to the v16 adapter it
    had resumed, with a REAL verdict and no error anywhere. The recipe check
    alone cannot catch that, so the gate also compares the training data
    itself: exact SFT bytes, example count, and template tag.
    """
    templates: dict = {}
    for ex in examples:
        tag = (ex.get('meta') or {}).get('template')
        templates[tag] = templates.get(tag, 0) + 1
    template = max(templates, key=templates.get) if templates else None
    return {'sft_bytes': sft_path.stat().st_size,
            'n_examples': len(examples),
            'template': template}


def _quarantine(out_dir: Path, names: list[str], reason: str, refused: list[str]) -> None:
    stale = out_dir / 'stale_checkpoints'
    for name in names:
        candidate = out_dir / name
        if not candidate.is_dir():
            continue
        stale.mkdir(parents=True, exist_ok=True)
        moved = stale / name
        counter = 2
        while moved.exists():
            moved = stale / f'{name}-{counter}'
            counter += 1
        candidate.rename(moved)
        refused.append(f'{name}: {reason}; moved to {moved}')


def resumable_checkpoint(out_dir: Path, recipe: dict, data: dict | None = None) -> tuple:
    """The newest checkpoint this run can load, plus the ones it cannot.

    The incompatible ones are MOVED into <out_dir>/stale_checkpoints/ rather
    than deleted: they are a trained adapter from an earlier recipe and this
    directory is often the only copy. Leaving them in place would also keep
    newest_checkpoint() - and Trainer's own save_total_limit rotation, which
    globs `checkpoint-*` in the same directory - reporting a checkpoint that no
    run can use.

    With `data` (see data_id), a checkpoint also has to come from this same
    training data: a same-recipe checkpoint from an earlier dataset resumes at
    zero steps left and silently re-saves the OLD weights. A missing or
    unreadable fingerprint counts as unknown lineage and is quarantined too -
    never resume what cannot be proven. Without `data` only the recipe is
    checked, which is how the standing tests exercise it.
    """
    refused: list[str] = []
    if data is not None:
        meta_path = out_dir / RESUME_META
        try:
            saved = (json.loads(meta_path.read_text(encoding='utf-8'))
                     if meta_path.exists() else None)
        except ValueError:
            saved = {'unreadable': True}
        if saved != data:
            if saved is None:
                reason = ('no data fingerprint on file (checkpoints predate it); '
                          f'this run trains {data!r}')
            else:
                reason = f'data {saved!r} there, {data!r} here'
            names = sorted(p.name for p in out_dir.glob('checkpoint-*')
                           if p.is_dir())
            _quarantine(out_dir, names, reason, refused)
            meta_path.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n',
                                 encoding='utf-8')
            return None, refused
    while True:
        candidate = newest_checkpoint(out_dir)
        if candidate is None:
            return None, refused
        reason = lora_config_mismatch(candidate, recipe)
        if reason is None:
            return candidate, refused
        _quarantine(out_dir, [Path(candidate).name], reason, refused)


# ---------------------------------------------------------------------------
# model backends
# ---------------------------------------------------------------------------

def load_unsloth_model(local_model) -> tuple:
    """Unsloth FastModel: fused kernels, and the fastest 31B QLoRA that fits here.

    This is the loader that is broken on this image - see the header. It is
    still tried first: it is about twice as fast when it works, it is the only
    one that fits a long sequence comfortably, and a later wheelhouse can pin a
    fixed pair without any change to this cell.
    """
    from unsloth import FastModel  # noqa: E402 - imported only for this backend

    model, tokenizer = FastModel.from_pretrained(
        model_name=str(local_model) if local_model else MODEL_NAME,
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
        **TARGETS_UNSLOTH,
        use_gradient_checkpointing='unsloth',
        random_state=3407,
    )
    print(f"  lora recipe (unsloth): r={RANK} alpha={RANK * 2} targets={sorted(TARGET_MODULES)}")
    return model, tokenizer


def load_tokenizer(local_model):
    """A plain tokenizer with the mount's chat template applied explicitly.

    The model directory keeps its template in chat_template.jinja instead of
    inside tokenizer_config.json, so this reads that file and assigns it rather
    than relying on the loader to find it. The digest is the same one
    report_base_dir() prints, so a mount carrying a different template is caught
    here too - the template decides the tokenization and where the loss mask
    falls, which is what the SFT data was rendered with.
    """
    from transformers import AutoTokenizer  # noqa: E402

    tokenizer = AutoTokenizer.from_pretrained(
        str(local_model) if local_model else MODEL_NAME, token=TOKEN)
    template = (Path(local_model) / 'chat_template.jinja') if local_model else None
    if template is not None and template.exists():
        raw = template.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        tokenizer.chat_template = raw.decode('utf-8')
        print(f'  chat template: {len(raw)} B sha256 {digest}')
        if digest == SERVED_TEMPLATE_SHA256:
            print('  template matches the served competition checkpoint')
        else:
            print('  WARNING: template differs from the served competition checkpoint;')
            print('           tokenization and loss mask may not match what gets scored')
    elif getattr(tokenizer, 'chat_template', None) is None:
        print('  WARNING: the tokenizer has no chat template and the mount has no')
        print('           chat_template.jinja, so the SFT data cannot be reproduced')
    return tokenizer


def _local_rank() -> int | None:
    """This process's rank under `accelerate launch`, or None when not launched.

    `accelerate launch --num_processes 4` starts 4 python processes and sets
    LOCAL_RANK=0..3 in each - that is the ONLY way 4 L4s train in parallel:
    each holds its own weights copy and its own data shard, and transformers'
    Trainer wraps the model in DDP on its own when WORLD_SIZE > 1. The plain
    in-notebook path (nothing set) stays exactly as it was.
    """
    raw = os.environ.get('LOCAL_RANK')
    return int(raw) if raw else None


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
             if p.dtype in (torch.float16, torch.bfloat16) and 'norm' in n.lower()
             and p.__class__.__name__ != 'Params4bit']
    for name in norms:
        model.get_parameter(name).data = model.get_parameter(name).data.to(torch.float32)
    print(f'  prepare_light: upcast {len(norms)} norm weights to fp32; frozen everything '
          'else untouched (peft\'s blanket fp32 cast of the frozen embeddings is '
          'what OOMed the first DDP attempt)')
    return model


def _ensure_checkpointing(model):
    """Enable gradient checkpointing on the model and its text submodules.

    The v11 ladder died inside the FORWARD with the same allocs as the stock
    run, which should not happen with checkpointing active -- so either it
    never engaged on this multimodal model or the peak is elsewhere. Enabling
    is idempotent and every call below is a guarded, documented transformers
    API; the printed flag tells the log which case this session is in.
    """
    for candidate in (model, getattr(model, 'base_model', model)):
        enable = getattr(candidate, 'gradient_checkpointing_enable', None)
        if callable(enable):
            enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    holder = getattr(model, 'base_model', model)
    for name in ('language_model', 'model', 'text_model'):
        enable = getattr(getattr(holder, name, None), 'gradient_checkpointing_enable', None)
        if callable(enable):
            try:
                enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            except Exception:  # noqa: BLE001 - best effort; the print reports
                pass
    print(f"gradient checkpointing: {getattr(model, 'is_gradient_checkpointing', 'unknown')}")
    return model


def load_torch_model(local_model) -> tuple:
    """transformers + peft + bitsandbytes, with no Unsloth patch in the path.

    This never touches ALL_ATTENTION_FUNCTIONS and never generates a compiled
    module, so the attention is the code transformers was tested with. It is
    slower - no fused kernels - which is why MAX_SEQ_LEN may want to be smaller
    on this backend if VRAM is tight.

    Under `accelerate launch` (LOCAL_RANK set) the whole model is pinned to
    this rank's GPU - NOT `device_map='auto'`, which shards one model across
    the cards, keeps every GPU busy with a different layer, and trains at
    ~single-GPU speed anyway. One 4-bit copy of 31B + rank-16 LoRA + 8-bit
    optimizer fits one L4 (24 GiB), so nothing has to be sharded here.
    """
    from peft import LoraConfig, get_peft_model  # noqa: E402
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig  # noqa: E402

    source = str(local_model) if local_model else MODEL_NAME
    quant = None
    if local_model is not None:
        meta = json.loads((Path(local_model) / 'config.json').read_text(encoding='utf-8'))
        quant = dict(meta.get('quantization_config') or {})
        if quant.get('load_in_4bit') is not True:
            raise RuntimeError(
                f'the staged base has no 4-bit quantization_config (keys: {sorted(quant)}), '
                'so a stock load would need full-precision weights that the mount does not hold')
        # fp16 compute overflows on Gemma 4 activations, so force bf16 the same
        # way the Unsloth loader does. Everything else comes from the checkpoint,
        # so the quantisation always matches the weights that were stored.
        quant['bnb_4bit_compute_dtype'] = 'bfloat16'
        quant.pop('quant_method', None)
        print(f'  quantisation from the mount: {quant}')
        quant = BitsAndBytesConfig(**quant)

    local = _local_rank()
    device_map = local if local is not None else 'auto'
    if local is not None:
        print(f'  DDP rank {local}: pinning the whole model to cuda:{local} (no sharding)')
    model = AutoModelForCausalLM.from_pretrained(
        source,
        quantization_config=quant,
        device_map=device_map,
        token=TOKEN,
    )
    devices = {str(p.device) for p in model.parameters()}
    print(f'  loaded as {type(model).__name__} across {len(devices)} device(s)')
    model = prepare_light(model)
    # Non-reentrant checkpointing keeps the recomputed region's graph correct and
    # is what Unsloth's own wrapper forces; be explicit instead of version-dependent.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=RANK,
        lora_alpha=RANK * 2,
        lora_dropout=0.0,
        bias='none',
        **TARGETS_PEFT,
        task_type='CAUSAL_LM',
    ))
    model = _ensure_checkpointing(model)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'  trainable parameters: {trainable:,}')
    print(f'  lora recipe: r={RANK} alpha={RANK * 2} targets={sorted(TARGET_MODULES)}'
          '  -> a checkpoint-* is only resumable by this same recipe')
    # Table first (everything the loader installed), then the park (what is
    # actually left on the GPU), so the two lines cannot be read as agreeing.
    report_params(model, 'after load')
    park_vision_tower(model)
    report_memory('after load')
    print(f'batch staging device: {staging_device(model)}')
    backbone, _ = _logit_head(model)
    print('chunked-head loss path (load-time check): '
          + ('available' if backbone is not None else
             'UNAVAILABLE - the full forward will materialize all logits'))
    return model, load_tokenizer(local_model)


def release_gpus() -> None:
    """Drop cached blocks and report free memory, so the next loader starts clean.

    A loader that raises part way through has already taken GPU memory, and the
    fallback loader would otherwise fail on an out-of-memory error that is not
    its fault. Printing the free memory makes that visible in the log.
    """
    import gc  # noqa: E402
    import torch  # noqa: E402

    gc.collect()
    torch.cuda.empty_cache()
    if torch.cuda.is_available():
        free = [torch.cuda.mem_get_info(i)[0] / 1024 ** 3 for i in range(torch.cuda.device_count())]
        print('  free per GPU now:', ' '.join(f'{f:.1f} GiB' for f in free))


def load_model(backend: str, local_model) -> tuple:
    if backend == 'unsloth':
        return load_unsloth_model(local_model)
    return load_torch_model(local_model)


def init_distributed() -> None:
    """Initialize torchrun's NCCL group before probes so ranks share each rung decision."""
    import torch  # noqa: E402
    import torch.distributed as dist  # noqa: E402

    local_rank = os.environ.get('LOCAL_RANK')
    if local_rank is not None:
        torch.cuda.set_device(int(local_rank))
    if int(os.environ.get('WORLD_SIZE', '1')) > 1 and not dist.is_initialized():
        dist.init_process_group(backend='nccl', init_method='env://')


def agree_on_success(problem: str | None) -> str | None:
    """Return failure on every DDP rank if any peer failed this stage."""
    import torch  # noqa: E402
    import torch.distributed as dist  # noqa: E402

    if not dist.is_available() or not dist.is_initialized() or dist.get_world_size() <= 1:
        return problem
    status = torch.tensor([int(problem is None)], dtype=torch.int32,
                          device=torch.device('cuda', torch.cuda.current_device()))
    dist.all_reduce(status, op=dist.ReduceOp.MIN)
    if not int(status.item()) and problem is None:
        return 'another DDP rank failed this stage'
    return problem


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
    ended at 'no rung passed'. A failure is only cheap inside the forward (~10
    MiB at 8192, versus the rung's whole saved set when the forward completed),
    so the ladder must not spend one to find its ceiling.
    """
    return sorted({rung for rung in LADDER if rung <= max_len} | {max_len})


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


def share_bytes(value: int, highest: bool) -> int:
    """Unify one per-rank number over DDP ranks: MAX for a need, MIN for a budget.

    Every rank has to pick the same rung, and the rank with the least room is
    the one that decides whether it fits, so a budget is the minimum across
    ranks and a measured peak the maximum.
    """
    import torch
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_initialized() or dist.get_world_size() <= 1:
        return int(value)
    box = torch.tensor([int(value)], dtype=torch.int64,
                       device=torch.device('cuda', torch.cuda.current_device()))
    dist.all_reduce(box, op=dist.ReduceOp.MAX if highest else dist.ReduceOp.MIN)
    return int(box.item())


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
    return need is None or need <= RUNG_SAFETY * budget


def pick_rung(measured: list[tuple[int, int]], budget: int) -> int | None:
    """The largest rung a real forward+backward fit AND the budget still covers.

    No re-probing: every entry is a measurement already paid for, and a probe
    run now would change the memory it is being measured against.
    """
    for seq, need in reversed(measured):
        if need <= RUNG_SAFETY * budget:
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

    getter = getattr(model, 'get_input_embeddings', None)
    if callable(getter):
        try:
            weight = getattr(getter(), 'weight', None)
        except Exception:  # noqa: BLE001 - an exotic wrapper: fall through
            weight = None
        if weight is not None and weight.device.type != 'cpu':
            return weight.device
    for param in model.parameters():
        if param.device.type == 'cuda':
            return param.device
    if torch.cuda.is_available():
        return torch.device('cuda', torch.cuda.current_device())
    return torch.device('cpu')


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
        tb = getattr(node, '__traceback__', None)
        while tb is not None:
            frame = tb.tb_frame
            if id(frame) not in seen:
                seen.add(id(frame))
                try:
                    frame.clear()
                except (RuntimeError, ValueError):
                    pass  # still executing: only its caller can drop those refs
            tb = tb.tb_next
        for link in ('__cause__', '__context__'):
            nxt = getattr(node, link, None)
            if nxt is not None and nxt is not node:
                pending.append(nxt)


def _probe_rung(backend: str, model, batch: dict) -> float:
    """One real training forward+backward, returning the loss.

    A separate function on purpose: its frame holds `loss`, the hidden states
    and the chunked loss's temporaries, so after it returns (or raises) those
    locals are no longer in a frame that reclaim_exception() has to skip.
    """
    import torch  # noqa: E402

    device = staging_device(model)
    batch = {k: v.to(device) for k, v in batch.items()}
    if backend == 'unsloth':
        batch['mm_token_type_ids'] = torch.zeros_like(batch['input_ids'])
    model.train()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        loss = chunked_causal_loss(model, batch)
    value = float(loss.detach())
    if not torch.isfinite(loss.detach()):
        raise RuntimeError(f'the first-batch loss is {value}')
    loss.backward()
    torch.cuda.synchronize()
    if not any(p.grad is not None for p in model.parameters() if p.requires_grad):
        raise RuntimeError('backward produced no trainable gradients')
    _prove_optimizer_headroom(device, optimizer_headroom_bytes(model))
    return value


def preflight(backend: str, model, batch: dict | None) -> str | None:
    """Run the actual training forward and backward before Trainer exists."""
    import gc  # noqa: E402
    import torch  # noqa: E402

    problem = None
    if batch is not None:
        report_memory('before forward')
        try:
            value = _probe_rung(backend, model, batch)
            print(f'  pre-flight ({backend}): forward+backward loss {value:.4f}')
            report_memory('after backward + optimizer headroom')
        except Exception as exc:  # OOM and model-specific failures both reject this rung
            problem = f'{type(exc).__name__}: {exc}'
            reclaim_exception(exc)
    if model is not None:
        model.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()
    return agree_on_success(problem)


def probe_and_measure(backend: str, model, batch: dict) -> tuple[str | None, int]:
    """preflight(), plus the peak this rung really needed, in bytes.

    That peak is what the guard predicts for every rung above this one, so it is
    measured around the real forward+backward (optimizer headroom probe
    included) and shared as a maximum across DDP ranks: the rank that needs the
    most is the one the rung has to fit.
    """
    import torch

    torch.cuda.reset_peak_memory_stats()
    baseline = int(torch.cuda.memory_allocated())
    problem = preflight(backend, model, batch)
    need = int(torch.cuda.max_memory_allocated()) - baseline
    return problem, share_bytes(max(0, need), highest=True)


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
    if BACKEND not in BACKEND_ORDER:
        sys.exit(f'ERROR: BACKEND must be one of {sorted(BACKEND_ORDER)}, not {BACKEND!r}')
    # [6/6] copies the adapter into this tree and uncomments its `adapter:` line.
    # Its absence must not cost the run - the adapter is written to OUT_DIR either
    # way - so warn here and skip [6/6] rather than failing at the end of a long
    # session. Failing early would undo the copy cell's documented behaviour of
    # letting this train and leave the adapter behind.
    INSTALLABLE = (AGENT_DIR / 'agent.yaml').exists()
    if not INSTALLABLE:
        print(f'  WARNING: no submission bundle at {AGENT_DIR}')
        print('           [6/6] will be SKIPPED. The adapter is still written to')
        print(f'           {OUT_DIR / "final_adapter"}, so the run is not wasted.')
        print('           For a shippable tree, attach the submission Dataset and run the')
        print('           copy cell before this one, then re-run this cell for [6/6].')
    ensure_gpu()
    point_cache_away_from_output()
    TOKEN = hf_token()
    print('  HF token:', 'found' if TOKEN else
          'none - fine, the mirror is not gated (a token is only needed if a download 401s)')
    LOCAL_MODEL = find_local_model()
    WHEELHOUSE = find_wheelhouse()
    print('  base model:', f'staged at {LOCAL_MODEL}' if LOCAL_MODEL
          else f'{MODEL_NAME} from Hugging Face (needs Internet ON)')
    if LOCAL_MODEL:
        report_base_dir(LOCAL_MODEL)
    print('  packages:  ', f'offline wheelhouse at {WHEELHOUSE}' if WHEELHOUSE
          else 'PyPI (needs Internet ON)')
    print('  backend:   ', BACKEND, '-> then '.join(BACKEND_ORDER[BACKEND]))
    print('  cell revision:', SCRIPT_REVISION, '(must match the trainer log line)')
    if LOCAL_MODEL is None or WHEELHOUSE is None:
        print('    note: an L4 session (the only bf16 accelerator here) runs with Internet OFF,\n'
              '          so anything not staged above will fail. See the setup notes at the top.')

    print('\n[2/6] install the training stack')
    install_unsloth(WHEELHOUSE)

    print('\n[3/6] data')
    sft_path = find_sft_data()
    examples = load_examples(sft_path, LIMIT)
    if SMOKE:
        examples = examples[:1]
        MAX_SEQ_LEN = 1024
        print('  SMOKE: one example, seq 1024 then 512 if needed')
        if not examples:
            sys.exit('SMOKE needs at least one training example')
        if len(examples) != 1:
            sys.exit('SMOKE needs at least one training example')
    print(f'  {sft_path} -> {len(examples)} examples')

    print('\n[4/6] model + LoRA')
    # Unsloth has to be imported before transformers/peft or it applies only part
    # of its patches (it prints a warning about exactly this), so bring it in
    # first when it is the loader we are about to try. A torch-only run imports
    # neither, which keeps that path on the stock stack.
    if BACKEND_ORDER[BACKEND][0] == 'unsloth':
        import unsloth  # noqa: F401,E402
    from transformers import Trainer, TrainingArguments  # noqa: E402

    init_distributed()
    model = tokenizer = None
    rows = checkpoint = None
    for attempt, candidate in enumerate(BACKEND_ORDER[BACKEND], start=1):
        print(f'  ---- loader {attempt}/{len(BACKEND_ORDER[BACKEND])}: {candidate}')
        load_problem = None
        try:
            model, tokenizer = load_model(candidate, LOCAL_MODEL)
        except Exception as exc:  # noqa: BLE001 - synchronize before trying another loader
            load_problem = f'{type(exc).__name__}: {exc}'
            print(f'    could not load: {load_problem}')
            model = tokenizer = None
            release_gpus()
        load_problem = agree_on_success(load_problem)
        if load_problem:
            if model is not None:
                model = tokenizer = None
                release_gpus()
            continue
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model.config.use_cache = False  # required for gradient checkpointing training

        ladder = rung_order(MAX_SEQ_LEN)
        measured: list[tuple[int, int]] = []  # rung -> real peak above the baseline
        rows_rung = None
        for rung in ladder:
            # Ask before spending. A rung that fails keeps its checkpointed
            # inputs, so the cheapest way to learn that seq N does not fit is to
            # never run it: predict the peak from the rungs already measured and
            # stop here instead (see affordable).
            budget = share_bytes(budget_bytes(), highest=False)
            if not affordable(measured, rung, budget):
                print(f'    rung {rung} needs ~{predicted_need(measured, rung) / 1024 ** 3:.2f} GiB '
                      f'of the {budget / 1024 ** 3:.2f} GiB left; not probing it')
                break
            build_problem = None
            try:
                rows, skipped, truncated = build_rows(examples, tokenizer, rung)
            except Exception as exc:
                build_problem = f'{type(exc).__name__}: {exc}'
                rows, skipped, truncated = [], [], 0
            if build_problem is None and rows:
                try:
                    batch = preflight_batch(rows, tokenizer.pad_token_id, BATCH_SIZE)
                except Exception as exc:
                    build_problem = f'{type(exc).__name__}: {exc}'
                    batch = None
            else:
                batch = None
            build_problem = agree_on_success(
                build_problem or (None if batch is not None else 'no rows/batch at this rung'))
            print(f'    {len(rows)} sequences at {rung}, {len(skipped)} skipped, '
                  f'{truncated} prompt-left-truncated')
            for reason in skipped[:5]:
                print(f'      SKIP {reason}')
            if build_problem:
                print(f'    cannot probe rung {rung}: {build_problem}')
                continue
            problem, need = probe_and_measure(candidate, model, batch)
            if problem is None:
                print(f'    rung {rung} peak {need / 1024 ** 3:.2f} GiB above baseline')
                measured.append((rung, need))
                rows_rung = rung
                continue  # walk up: the best rung is the last one that fit
            print(f'    pre-flight FAILED at seq {rung}: {problem}')
            break  # nothing above this fits either, and a failure costs memory
        # Chosen from measurements, never by re-probing: the winner is the
        # largest rung a real forward+backward already fit AND that the budget
        # still covers. v16/v17 re-probed the winner here instead, which is how a
        # measured winner became 'no rung passed' -- a failed probe holds its
        # graph, so every attempt shrank the budget it was checking against.
        chosen_rung = pick_rung(measured, share_bytes(budget_bytes(), highest=False))
        if chosen_rung is not None and rows_rung != chosen_rung:
            # Only reachable after a higher rung failed, which leaves that rung's
            # rows behind: training one rung's rows at another rung's length is
            # how a working ladder would still produce a wrong run.
            rows, skipped, truncated = build_rows(examples, tokenizer, chosen_rung)
            print(f'    {len(rows)} sequences at {chosen_rung}, {len(skipped)} skipped, '
                  f'{truncated} prompt-left-truncated')
        if chosen_rung is None:
            print('    no rung passed the real forward+backward; dropping this loader')
            model = tokenizer = None
            release_gpus()
            continue
        MAX_SEQ_LEN = chosen_rung
        print(f'    pre-flight PASSED at seq {chosen_rung}; training {len(rows)} sequences')
        report_memory(f'chosen rung {chosen_rung}')
        MODEL_BACKEND = candidate
        break
    else:
        sys.exit(
            'ERROR: no loader completed a training forward+backward at any rung.\n'
            '  If unsloth ran, that is the breakage documented at the top of this cell.\n'
            '  The torch loader needs the mounted base to be a bitsandbytes 4-bit\n'
            '  checkpoint; the message above names the check that rejected it.\n'
            '  Fix: run the Cell P probe for the shape diagnosis, or set BACKEND and re-run.'
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = OUT_DIR / MODEL_BACKEND
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    # Never resume a checkpoint another recipe wrote: the weights do not have
    # the shapes this model does, and peft raises inside Trainer.train() once
    # the ladder has already paid for the model load (2026-10-11).
    fingerprint = data_id(examples, sft_path)
    print(f'  data fingerprint: {fingerprint}')
    checkpoint, refused = resumable_checkpoint(checkpoint_dir, lora_recipe(RANK), fingerprint)
    for line in refused:
        print(f'  NOT resuming -- {line}')
    print(f'  backend:     {MODEL_BACKEND}')
    print(f'  checkpoints: {checkpoint_dir}')
    print(f'  resume point: {checkpoint or "none (fresh run)"}')

    print('\n[5/6] train')
    started = time.time()
    trainer = make_chunked_trainer(Trainer)(
        model=model,
        train_dataset=rows,
        data_collator=make_collator(tokenizer.pad_token_id),
        args=TrainingArguments(
            output_dir=str(checkpoint_dir),
            per_device_train_batch_size=BATCH_SIZE,
            gradient_accumulation_steps=GRAD_ACCUM,
            num_train_epochs=EPOCHS,
            learning_rate=LR,
            lr_scheduler_type='cosine',
            # Transformers v5 removed `warmup_ratio`; `warmup_steps` absorbed it,
            # and a float there now means that fraction of the total steps.
            warmup_steps=0.03,
            logging_steps=1,
            save_strategy='steps',
            save_steps=SAVE_STEPS,
            save_total_limit=2,
            optim='paged_adamw_8bit',
            bf16=True,
            report_to='none',
            seed=3407,
        ),
    )
    # The ladder parked the tower before Trainer existed, and a wrapper is free
    # to have moved it back. Re-parking here is a no-op when it is still on CPU
    # and reclaims it when it is not (both cases are printed), so the footprint
    # the ladder approved is the footprint training starts with.
    park_vision_tower(model)
    report_memory('before trainer.train')
    trainer.train(resume_from_checkpoint=checkpoint)
    print(f'  trained in {time.time() - started:.0f}s ({trainer.state.global_step} steps)')

    final_adapter = OUT_DIR / 'final_adapter'
    if final_adapter.exists():
        shutil.rmtree(final_adapter)
    model.save_pretrained(str(final_adapter))
    tokenizer.save_pretrained(str(final_adapter))
    print(f'  saved {final_adapter}')

    print('\n[6/6] install into the submission layout')
    if INSTALLABLE:
        root, dest, written, line = install_adapter(final_adapter)
        print(f'  {root}')
        for name, size in written:
            print(f'    adapters/{ADAPTER_DIR_NAME}/{name}  ({size / 1024 ** 2:.1f} MiB)')
        print(f'  agent.yaml: {line}')

        print('\n== adapter check: does the installed LoRA change the model? ==')
        verdicts = [print_adapter_report(f) for f in sorted(dest.glob('*.safetensors'))]
        if not verdicts:
            print('  no .safetensors in the installed slot, so nothing was checked')
        elif 'REAL' in verdicts:
            print('  adapter above is a real update - it does change the model')
        elif all(v == 'UNREADABLE' for v in verdicts):
            print('  the file above could not be read as an adapter, so nothing was proven')
        else:
            print('  adapter above is NOT a usable update - do not ship it')

    else:
        root, dest = None, final_adapter
        print(f'  SKIPPED: {AGENT_DIR} has no agent.yaml (see the warning at [1/6])')
        print('  the trained adapter is still here and still shippable')
        shard = dest / ADAPTER_FILES[0]
        if shard.exists():
            print('\n== adapter check: does the trained LoRA change the model? ==')
            print_adapter_report(shard)

    print('\n== done ==')
    print(f'  adapter at:      {dest}')
    if root is None:
        print('  submission root: none. Attach the submission Dataset, run the copy cell,')
        print(f'                   then copy {ADAPTER_FILES[0]} and {ADAPTER_FILES[1]}')
        print(f'                   from the path above into adapters/{ADAPTER_DIR_NAME}/')
    else:
        print(f'  submission root: {root}' + ('' if INSTALL_IN_PLACE else '  (a COPY; set INSTALL_IN_PLACE=True to edit the real bundle)'))
        if not INSTALL_IN_PLACE:
            print('  to test or ship this bundle, put this line BEFORE the packaging cell')
            print(f"  (it reads AGENT_DIR):  AGENT_DIR = Path('{root}')")
            print('  the packaging cell then writes /kaggle/working/submission.zip from it.')
    print('  next: start a FRESH session, start vLLM with this bundle, and A/B it')
    print('        against the base on training/data/sft_holdout.jsonl tasks.')
    print('  resume: re-run this cell; it picks up the newest checkpoint under')
    print(f'          {checkpoint_dir} that this same recipe wrote (anything else is')
    print('           moved to stale_checkpoints/ and the run starts fresh)')
