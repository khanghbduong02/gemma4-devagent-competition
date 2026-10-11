# Cell D - train under DDP: every attached L4 at once, one process per GPU.
#
# Cell F trains on ONE GPU per process even on L4x4: without LOCAL_RANK the
# torch loader's device_map='auto' SHARDS one model across the 4 cards (each
# different layer on a different L4), which keeps the model loadable but not
# parallel - wall clock is ~1x, not 4x.
#
# The fix is in Cell F / training/train_lora_sft.py itself (the _local_rank()
# helper): when LOCAL_RANK is set - which `accelerate launch` writes into each
# worker's env - the whole model pins to that rank's GPU and transformers'
# Trainer wraps it in DDP on its own when WORLD_SIZE > 1. So this cell does
# NOT re-implement training: it copies the script into writable storage and
# launches it 4 times through accelerate.
#
# RUN THIS IN ITS OWN L4x4 SESSION, like Cell F: same attached inputs
# (submission dataset, SFT dataset, wheelhouse, the unsloth 4-bit base),
# Internet OFF, accelerator nvidiaL4x4. Cell F-pre must run first (the
# submission tree). Do not run Cell F in the same session afterwards.
#
#     +----------------+------------------------------------------+
#     | landmark       | what it means                            |
#     +----------------+------------------------------------------+
#     | 4 rank banners | every process pinned its own GPU         |
#     | one loss log   | DDP wrapped, not sharded                 |
#     | final_adapter/ | rank 0 wrote it once; ranks 1-3 exit     |
#     +----------------+------------------------------------------+
#
# NOT VERIFIED ON KAGGLE: this machine has no torch; pinning edit is
# py_compile-checked, NCCL quirks fall back to Cell F (single GPU, proven).
#
# The first live attempt (2026-10-10) died in seconds with
#     ModuleNotFoundError: No module named 'unsloth'
# in all four ranks BEFORE any loader ran: the launched script imports unsloth
# at the top of main() whenever --backend is 'auto' or 'unsloth', and NOTHING in
# this cell had installed it - only Cell F's wrapper does that. So this cell now
# runs [1/4] install-from-wheelhouse first (the same `--no-index --find-links`
# command Cell F runs). It also resolves peft/bitsandbytes/accelerate, so the
# script's `--backend torch` path (the only one pinned down for DDP here) gets
# what it needs from the same install.
import hashlib
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

NUM_GPUS = int(os.environ.get('DDP_NUM_GPUS', '4'))
OUT_DIR = Path('/kaggle/working/lora_out')
SCRIPT_COPY = Path('/kaggle/working/training/train_lora_sft.py')
TRAINING_SRC_DIR = Path('/kaggle/input/training/train_lora_sft.py')
print(f'== Cell D: DDP launch, {NUM_GPUS} x L4 ==')
print(f'[1/4] install the training stack from the wheelhouse (same as Cell F)')

def find_wheelhouse() -> Path | None:
    override = os.environ.get('SFT_WHEELHOUSE')
    if override and Path(override).is_dir():
        return Path(override)
    for path in sorted(Path('/kaggle/input').glob('**/wheelhouse')):
        if path.is_dir() and any(path.glob('*.whl')):
            return path
    return None


WHEELHOUSE = find_wheelhouse()
print(f'  wheelhouse: {WHEELHOUSE or "NONE - pip would need the Internet, which an L4 session does not have"}')
if WHEELHOUSE is None:
    sys.exit('ERROR: no wheelhouse under /kaggle/input. Attach the wheelhouse dataset '
             '(built in an Internet session, ~150 MB of .whl files) and re-run.')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index',
                '--find-links', str(WHEELHOUSE), 'unsloth'], check=True)
print('  unsloth installed (also brings peft/bitsandbytes/accelerate pins)')

print(f'\n[2/4] the training script must be writable: copy it to /kaggle/working')
# The repo's `training/` folder rides along either as its own dataset or
# inside the SFT dataset; find it wherever it is mounted.
source = TRAINING_SRC_DIR
if not source.exists():
    hits = sorted(Path('/kaggle/input').rglob('train_lora_sft.py'))
    if not hits:
        sys.exit('ERROR: train_lora_sft.py not found under /kaggle/input.\n'
                 '  Fix (the most likely cause): the attached SFT dataset is an\n'
                 '  OLD version - this cell needs gemma4-devagent-sft-data v11 or\n'
                 '  newer, which bundles training/train_lora_sft.py alongside the\n'
                 '  data. Verify with: kaggle datasets files '
                 'bokhangnghunh/gemma4-devagent-sft-data.\n'
                 '  Or attach the repo training/ folder as its own dataset and\n'
                 '  re-run this cell.', )
    source = hits[0]
target_root = SCRIPT_COPY.parent
if target_root.exists():
    shutil.rmtree(target_root)
shutil.copytree(source.parent, target_root)
print(f'  copied {source.parent} -> {target_root}')
raw = (target_root / 'train_lora_sft.py').read_bytes()
print(f"  trainer script: {len(raw)} B sha256 {hashlib.sha256(raw).hexdigest()[:12]} "
      "(compare with the revision line the workers print; a mismatch means "
      "the attached dataset is older than the imported notebook)")

print(f'\n[3/4] launch {NUM_GPUS} DDP workers')
started = time.time()
cmd = [
    sys.executable, '-m', 'accelerate.commands.launch',
    '--num_processes', str(NUM_GPUS),
    '--mixed_precision', 'bf16',
    str(SCRIPT_COPY),
    '--backend', 'torch',  # auto/unsloth import unsloth in main(); torch does not
    '--out-dir', str(OUT_DIR),
]
# training/data holds sft_train.jsonl; pass it explicitly so the launched
# processes do not have to re-search /kaggle/input themselves.
import json
sft = sorted(Path('/kaggle/input').rglob('sft_train.jsonl'))
if not sft:
    sys.exit('ERROR: sft_train.jsonl not found under /kaggle/input. '
             'Attach the SFT dataset (the iter10-sft-v1 version, not iter9) '
             'and re-run this cell.')
print(f'  SFT data: {sft[0]}')
env = os.environ.copy()
env['SFT_TRAIN_JSONL'] = str(sft[0])
# The first OOM log recommends this explicitly; the alloc-conf only helps when
# set before torch initializes CUDA in the workers, so it must ride in the
# launch env (the launched processes' environment), not this notebook process.
env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
# The script's tp-level default reads SFT_TRAIN_JSONL (added after the first
# real attempt exposed the gap), but pass --data too so the launch is explicit
# in the log and never depends on which copy of the script was mounted.
cmd += ['--data', str(sft[0])]
# env vars are not inherited by `subprocess.run` from os.environ directly, so
# the launch env is what the workers see.
result = subprocess.run(cmd, env=env)
if result.returncode != 0:
    sys.exit(f'accelerate launch failed with exit code {result.returncode}; '
             f'the worker log above names the step. Fall back to Cell F '
             f'(single GPU) unchanged - it is the same script.')
print(f'  DDP finished in {time.time() - started:.0f}s')

print(f'\n[4/4] the adapter')
final_adapter = OUT_DIR / 'final_adapter'
if not (final_adapter / 'adapter_model.safetensors').exists():
    sys.exit(f'ERROR: {final_adapter} has no adapter_model.safetensors - '
             'the workers exited without rank 0 saving. Read the log above.')
print(f'  {final_adapter}')
print('  -> run Cell Q on this folder next (verdict wanted: REAL)')
