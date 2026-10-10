"""How to actually use all 4 L4s - run the EXISTING training script under DDP.

Cell F trains on one GPU at a time: the torch loader's `device_map='auto'`
SHARDS the 17.8 GiB of 4-bit weights across the 4 cards (each different layer
on a different L4), which keeps the model loadable but not parallel - wall
clock is ~1x, not 4x, and that is what the last L4x4 session showed.

The fix is in `training/train_lora_sft.py`, not a new launcher: when the
env var `LOCAL_RANK` is set (which `accelerate launch` does), the loader pins
the whole model to that rank's GPU and transformers' Trainer wraps it in DDP
on its own. Each of the 4 processes then trains its own shard of the data at
the same time, and only the gradients sync across cards.

One 4-bit copy of 31B + rank-16 adapter + optimizer + activations at
MAX_SEQ_LEN=8192 fits one L4 (24 GiB) - so 4 replicas is the right shape and
no sharding tricks are needed.

Kaggle usage (a GPU session, accelerator L4x4):

    # in a NEW cell, before or instead of Cell F's [4/6]/[5/6]:
    !cd /kaggle/working && \
     DDP_NUM_GPUS=4 SFT_MODEL_DIR=/kaggle/input/<the-gemma-dataset>/ \
     SFT_TRAIN_JSONL=/kaggle/input/<the-sft-data>/sft_train.jsonl \
     SFT_WHEELHOUSE=/kaggle/input/<wheelhouse>/ \
     accelerate launch --num_processes 4 --mixed_precision bf16 \
         training/train_lora_sft.py \
         --data /kaggle/input/<the-sft-data>/sft_train.jsonl \
         --out-dir /kaggle/working/lora_out \
         --max-seq-len 8192 --rank 16 --epochs 1

`training/` has to be copied into /kaggle/working first (the notebook mounts
inputs read-only):

    import shutil
    shutil.rmtree('/kaggle/working/training', ignore_errors=True)
    shutil.copytree('/kaggle/input/<repo-or-dataset>/training',
                    '/kaggle/working/training')

Landmarks: 4 process banners (`[rank 0..3] device cuda:0..3, 1 GPUs visible in
this process`), then one shared loss log from the DDP-wrapped trainer. The
final adapter is written ONCE by rank 0 to `--out-dir/final_adapter`; ranks
1-3 just sync gradients and exit. Wall clock should drop ~4x vs the 1.5 h
single-GPU run; measured on the same 102-example set that is the checkpoint.

Fallback: run Cell F as-is for a single-GPU session - nothing in the DDP path
gets in its way (it is the same file, just a different env at launch).

NOT VERIFIED ON KAGGLE: this machine has no torch. The script edits are
py_compile-checked and `accelerate launch` is the standard trainer path; if
NCCL/nccl-sharp quirks show up on L4, the fallback is Cell F unchanged.
"""
# The only code change that makes this work is in training/
# train_lora_sft.py: load_torch_model() now pins to LOCAL_RANK when set.
# Nothing else changed - keep the two files in step after editing Cell F.
