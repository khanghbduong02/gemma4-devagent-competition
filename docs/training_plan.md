# Training plan: LoRA, GRPO, and when they can start

Written at iteration 7 (iteration 6 run: 0/10 resolved, mean 245 s per task,
9/10 tasks cut off by the 4-minute cap).

## Short answer

- **SFT data exists today.** `tasks.jsonl` carries a gold `patch` for all 129
  tasks next to `problem_statement`, `test_patch` and `base_commit`, so a
  supervised dataset needs no rollouts and no GPU to build. Building it can
  start now.
- **Training itself is blocked by two gates, not by data:**
  1. **Deployment cost** — any adapter makes the harness start vLLM with 8 LoRA
     slots at rank 128 and the KV cache drops from about 46,000 to about 7,600
     tokens (forum measurement). Our own calls average ~11k tokens of context
     (measured from `total_tokens` in iterations 5-6) and grow towards the
     context limit, so a shipped adapter would truncate mid-task. Unmeasured so
     far — the first step is to measure it locally, not to train.
  2. **Signal** — GRPO needs reward variance. We resolve 0/10 (iterations 5, 6)
     and 2/10 (iteration 3). At that rate almost every group of 8 rollouts is
     all-zero and the advantage is zero, so there is nothing to learn.
- **Trigger for GRPO:** a repeatable local resolve rate of about 2/10 (20%).
  With p=0.2 and a group of 8, 83% of groups contain at least one success
  (p=0.1 gives 57%, p=0.05 gives 34%). Below 2/10, spend the time on prompts,
  not on RL.
- **Cheaper middle step than GRPO:** rejection-sampling SFT (RFT) — keep the
  trajectories that resolved and fine-tune on those. Same data collection, no
  policy-gradient machinery, no rollout fleet per update.

## What we actually have

| Item | Value |
|---|---|
| Tasks with a gold patch | 129 (fastapi 67, rich 48, requests 13, httpx 1) |
| Gradable locally | ~100 (rest env-blocked: `inline_snapshot`, `httpbin`) |
| Harness-blocked | `requests_7315` — the harness cannot apply its own `test_patch` |
| Current resolve rate | 0/10 (iter 5, 6), 2/10 (iter 3) |
| Best single run | 2/10 = 20% — the GRPO trigger, seen once |
| Rollout cost | ~245 s per task at the 4-minute cap on 4x L4 |
| Hidden tasks | private repos, so a repo-mixed hold-out is mandatory |

## Gate 1: measure the adapter deployment cost first (blocking)

Before any training run, add a cell that starts vLLM twice — once with the
`submission/` tree as it is and once with a dummy adapter in
`adapters/main_lora/` and the `adapter:` line uncommented in `agent.yaml` — and
records the `GPU KV cache size` line from the vLLM log plus the achieved
`max_model_len`. That turns the forum number (46k -> 7.6k) into our own.

- If the KV cache really is ~7.6k tokens, a **main-agent** adapter is
  incompatible with this agent design (its prompts are 10-30k tokens), and the
  only viable target is the **analyzer** sub-agent, whose prompts are short.
- If the drop is smaller than reported, main-agent LoRA becomes worth trying.
- Also verify the adapter is not silently zeroed: the sample adapters in the
  wheelhouse are no-ops (every `lora_B` is zero) and vLLM double-registration
  zeroed adapters until wheelhouse v23. A/B one prompt whose answer the adapter
  must change.

Packaging rules to respect: `submission/adapters/<slot>/` must contain real
`.safetensors` and `.json` files (empty directories are dropped by the zip and
`ALLOWED_ADAPTER_EXTENSIONS` covers only those two), `agent.yaml` currently has
the `adapter:` line commented out, and `package_submission.py` allows 3 GiB.

## Gate 2: training data and base weights

- **SFT set (can be built now).** One example per task: our `prompts/system.md`
  as the system turn, the task prompt plus `problem_statement` as the user turn,
  and the gold `patch` as the assistant's `submit_patch` call. 129 examples of
  about 1-10k tokens; a rank-16 to 32 LoRA on attention and MLP projections is
  enough capacity for the volume.
- **Base weights.** The checkpoint shipped locally is the competition's own
  `gemma-4-31b-it-qat-w4a16-ct` (23.2 GB, compressed-tensors `pack-quantized`
  4-bit, `Gemma4ForConditionalGeneration`, 60 text layers). peft plus
  bitsandbytes QLoRA expects its own bnb-quantized base, so there is no
  documented path to attach a LoRA to this W4A16 checkpoint. Plan on the BF16
  base (about 62 GB) or a smaller Gemma variant for training experiments, and
  keep the resulting adapter's rank small.
- **Hold-out.** Freeze ~24 tasks, stratified by repo (about 14 fastapi, 8 rich,
  2 requests/httpx), before the first training run and never train on them. The
  current 10-task sample can become part of it; without a frozen hold-out the
  adapter cannot be compared to the base model honestly.

## GRPO specifics

- One update = group_size x tasks rollouts at ~4 min each. Group 8 x 8 tasks =
  64 rollouts = about 4.3 hours of 4x-L4 serving **per update**, plus training
  forward/backward. Fifty updates is 200+ GPU-hours.
- Kaggle offers roughly 30 h/week of 2x T4, and the 31B W4A16 model needs about
  23 GB, i.e. tensor-parallel across both cards with no room to train at the
  same time. GRPO therefore needs an external GPU box, or a much smaller policy
  trained against the same task suite.
- Reward should be the harness's own signal (`FAIL_TO_PASS` tests) and nothing
  else, so the policy cannot learn to satisfy a proxy.
- Prompt-only bundles currently score 0.06-0.12 on the public leaderboard and no
  team has shipped a working adapter, so an untested adapter is a risk to the
  score, not a shortcut to it.

## Recommended order

1. **Now (no GPU):** keep the prompt/config iteration going until a 10-task run
   resolves 2 or more reliably; then submit once to the real leaderboard to get
   a hidden-set number before spending anything on training.
2. **Now (any machine):** write `training/export_sft.py` against `tasks.jsonl`,
   freeze the hold-out list in the repo, and add the vLLM KV-cache measurement
   cell (Gate 1).
3. **After Gate 1 and the hold-out:** train the rank-16 SFT adapter, package it,
   and A/B it against the base bundle on the hold-out (same tasks, same cap).
4. **Only if the adapter wins:** apply it to the short-context analyzer first,
   or pivot to RFT on resolving trajectories.
5. **GRPO last:** with an external GPU, a measured reward signal, and a local
   resolve rate of 2/10 or better.

## Status update at iteration 8 (same order, two gates sharpened)

- **Resolve rate is still 0/10** (iterations 5-8; iteration 3 was 2/10). The GRPO
  trigger - a repeatable >= 2/10 - is unmet, so GRPO stays parked.
- **The local reward is not yet a trainable signal.** 3 of the 10 sampled tasks
  are unlearnable hidden interfaces (15588's exact message, 15280's April Fool's
  string, 15661's seven-name module), and 3 more (httpx_3672, requests_7315,
  requests_7427) are graded against the released wheels in the subprocess sandbox,
  so they score 0 however good the src-layout patch is. A reward that is
  constant-zero on 3 tasks and blind on 3 teaches nothing; iteration 9 ships a
  sandbox probe towards fixing the src-layout measurement, and that must come
  before any rollout collection.
- **Calibrate local vs hidden first.** requests_7315 now carries the exact gold
  change and still reads "unresolved" locally because of the wheel confound, so a
  real submission is the only way to learn whether the local 0/10 undersells the
  hidden score. Use the one-per-day submission before spending GPU time.
- **Gate 1 is still unmeasured and still blocking.** The shipped
  `gemma-4-31b-it-qat-w4a16-ct` checkpoint is compressed-tensors W4A16 with no
  documented peft/QLoRA path; plan on a BF16 base (or a smaller Gemma) for any
  training, and measure the adapter KV-cache cost (rank-128 slots, KV ~46k ->
  ~7.6k reported) on the actual vLLM host before training.
- **Unchanged order:** export the SFT set and freeze the hold-out now; measure
  adapter deployment cost; then a rank-16 SFT adapter A/B'd on the hold-out; RFT
  from resolving trajectories before GRPO; GRPO only with an external GPU, a
  trustworthy reward, and p >= 0.2 repeatable.

## Status update at iteration 9 (exported, frozen, measured)

- **SFT set built and verified.** `training/export_sft.py` produced 126
  examples (102 train + 24 hold-out) as system + user + a single assistant
  turn whose tool calls are the gold patch; every call was replayed against
  the snapshot (reverse-apply check: 126/126, 0 errors). Three >40k-char
  patches are skipped by default (`--max-patch-chars` raises the cap).
- **Hold-out frozen at 24 tasks** (`training/holdout_tasks.json`; regenerate
  and verify with `training/freeze_holdout.py --check`): 13 fastapi / 8 rich
  / 2 requests / 1 httpx, env-blocked tasks excluded, flags for the
  harness-blocked and src-layout tasks.
- **Gate 1 now has its measurement cell** (`notebooks/cells/measure_adapter_kv.py`):
  two vLLM starts, KV cache size + `max_model_len` report, sample-adapter
  no-op check, and a verdict against the 10-30k-token prompts. Run on the
  Kaggle L4 session (result below).
- **Local reward sharpened:** the eval cell patches the sandbox `.pth` writer
  so src-layout repos import the workspace source instead of the released
  wheels, once a run prints `[src-fix] PATCHED` for httpx/requests.
- **Unchanged order:** iterate prompts until the local trusted subset resolves
  >= 2/10 repeatably; submit once for a hidden number; only then spend GPU
  time on an adapter.

## Gate 1 result (measured, iteration 9)

Measured on the Kaggle L4 session with `notebooks/cells/measure_adapter_kv.py`,
vLLM started twice on the same bundle:

| Run | KV cache | served `max_model_len` | vLLM start |
|---|---|---|---|
| base (today's bundle, no adapter) | 46,352 tokens | 32,768 | 516.7 s |
| with sample adapter (`main_lora`) | 37,552 tokens | 32,768 | 268.3 s |

- **The forum figure (46k -> 7.6k) did not reproduce.** The drop here is 19%
  (81% of base), not 84%.
- **A main-agent adapter is deployable.** Prompts are 10-30k tokens and
  37,552 > 30,000, so the adapter's KV budget still exceeds the agent's prompt
  ceiling. Gate 1 passes on deployment cost.
- **Why the drop happens:** vLLM reserves LoRA-slot memory
  (`max_lora_rank=128, max_loras=8`), so less KV cache fits. That overhead is
  fixed by the *slot* config, not the adapter's contents, so the number applies
  to any adapter shipped at this slot config.
- **Caveat - this proves cost, not behaviour.** The sample adapter in the
  wheelhouse is a no-op (both `lora_B` tensors all zero), so Run B measured
  deployment cost only. An adapter that changes behaviour is still unproven;
  the hold-out A/B is what proves it.
- **Remaining blocker for training is the base**, not Gate 1: the shipped
  `gemma-4-31b-it-qat-w4a16-ct` checkpoint has no documented peft/QLoRA path,
  so plan on the BF16 base or a smaller Gemma variant.

## Method ladder: every method worth trying, and its trigger

Written while iteration 9 runs. The point is that "when do I start X" has a
number attached, not a feeling.

### Two axes, often confused

- **Objective** - what the loss optimises: SFT (cross-entropy on
  demonstrations), preference optimisation (the DPO family), RL (PPO, GRPO).
- **Parameterisation** - how the update is stored: full fine-tune, or PEFT
  (LoRA, DoRA, QLoRA) at some rank.

**LoRA is not an algorithm.** It is the adapter you wrap around *any*
objective. "LoRA vs GRPO" is therefore not a choice, because you would run
GRPO with a LoRA adapter. Keep the two axes separate.

### The ladder

| Stage | Method | Optimises | Cannot start until | Trigger | Runs on |
|---|---|---|---|---|---|
| 0 | Prompt + tool search | nothing (no weights) | - | now | Kaggle (free) |
| I1 | Best-of-N reranking | nothing (inference) | a cheap verifier | now, if a verifier exists | Kaggle (free) |
| I2 | Prompt evolution / OPRO | nothing | an eval loop | now | Kaggle (free) |
| 1 | **SFT** (LoRA / DoRA) | gold `patch` | a *trainable base* | base chosen + one hidden score read | external GPU |
| 2 | **RFT** (STaR / ReST-EM) | resolved trajectories | one resolved rollout | local resolve >= 1/10 | external GPU |
| 3 | **DPO / ORPO / SimPO / KTO** | preference or utility pairs | pos + neg per task | same as stage 2 (pairs exist) | external GPU |
| 4 | **GRPO** (RLVR) | group-relative policy gradient | reward variance | local resolve >= 2/10 repeatably | external GPU (dedicated) |
| 5 | PPO (+ process reward) | policy gradient + critic | value model, dense reward | only if GRPO plateaus | external GPU (more) |
| T | Distillation | teacher traces | a stronger teacher | optional, any time | external GPU |

### The two you asked about

- **Start LoRA (stage 1) when** you have a base a LoRA can attach to (BF16
  Gemma or a smaller variant - the shipped W4A16 checkpoint has no documented
  peft/QLoRA path) **and** you have read one hidden leaderboard score. It is
  *not* blocked by the resolve rate: SFT learns from the gold patches already
  in `training/data/sft_train.jsonl`, not from your agent's rollouts.
- **Start GRPO (stage 4) when all three hold:** (a) the local resolve rate is
  **>= 2/10 and repeatable** - a single lucky 2/10 is not a trigger; (b) the
  reward is *clean*, because it is currently constant-zero on 3 of the 10
  sampled tasks (unlearnable hidden interfaces: 15588's exact message, 15280's
  April Fool's string, 15661's seven-name module) and blind on 3 more
  (src-layout tasks graded against the released wheels), so a rollout group
  would be all-zero before it started and the advantage would be zero; and
  (c) you have a dedicated external GPU - one update is
  `group_size x tasks` rollouts at ~4 min each (group 8 x 8 tasks = 64
  rollouts ~ 4.3 h of 4x-L4 per update, plus training).

### Prerequisite for stages 2-5: a reward you trust

Every method above stage 1 learns from the outcome of *your own* rollouts, so
they share one blocker: the local reward must not be constant-zero or blind.
Fix the 6 sampled tasks first (3 unlearnable, 3 wheel-shadowed) - until then
any RL or preference method optimises noise. This is the real reason the
src-layout `[src-fix]` matters, beyond the local score.

### Why the order is SFT -> RFT -> DPO -> GRPO

- **SFT** teaches the format and the tool contract and needs no reward at all.
- **RFT** reuses the same cross-entropy loss but only on the trajectories that
  resolved. Cheapest way to use your own rollouts; no gradients through the
  environment.
- **DPO-family** adds the *negative* signal (what failed) with no reward model
  and no rollout fleet at train time. ORPO and SimPO are reference-free and
  cheaper; KTO takes a plain desirable/undesirable label, which fits a
  pass/fail harness. Pick one - they are variations on the same idea.
- **GRPO** is the first method that needs *variance inside a rollout group*,
  which is exactly what a 0/10 resolve rate removes. It is last because it is
  the most expensive and the most sensitive to a bad reward.

### Learning notes (course tie-in)

- **GRPO** = PPO without the value critic. Advantage =
  `(reward - group_mean) / group_std`; no GAE, no second model to train.
- **PPO** = actor + critic; the value model roughly doubles memory and tuning.
- **DPO** = closed-form preference loss, no sampling inside the training loop.
- **RFT / STaR / ReST-EM** = rejection sampling plus SFT, iterated.
- **Best-of-N** = no training, just sample N and rerank with a verifier.

### What "implemented" means for this repo

Each stage, when its trigger fires, is a small script under `training/` plus a
line in this plan - not a rewrite of the agent. Stage 1 reuses
`training/data/sft_train.jsonl` and `sft_holdout.jsonl` as they are; stages 2-5
add a rollout collector that writes the same example format from your own
trajectories.

### Stage 1 recipe (trained once; next full-data run is pending)

`training/train_lora_sft.py` is the stage-1 script, mirrored by Cell F in the
training notebook. It trains rank-8 q/v LoRA on the assistant turns in
`sft_train.jsonl` (prompt is context) and writes the adapter files consumed by
`submission/adapters/main_lora/`. The active recipe is rank 8 on `q_proj` +
`v_proj`; the 181-example set is the next full-data run.

- **Train base.** Use only the attached 4-bit Kaggle dataset
  `mitahi1810/gemma-4-31b-it-unsloth-bnb-4bit`. It has the 31B layer shapes and
  the SFT chat template. The model files are too large to download into Kaggle's
  notebook output area, and L4 training sessions are offline; no remote model
  fallback is attempted.
- **Hardware.** 31B QLoRA needs about 22 GB VRAM: one Kaggle L4 (24 GB, this
  competition's accelerator) fits; an RTX 5070 Ti (16 GB) does not. Cell F
  rejects non-bf16 hardware before loading the model.
- **Training path and quota.** Cell F uses one transformers + peft +
  bitsandbytes load, then probes the actual forward/backward path before
  constructing Trainer. Do not GPU-smoke-test or run Cell F twice: each run
  reloads the 31B base, and the CPU regression checks cover the cheap setup
  validation. The retired four-process DDP alternative loaded multiple model
  copies and measured about 3h20 for roughly 9 minutes of training, so it was
  removed rather than offered as a switch.
- **Checkpoint and resume.** Checkpoints are stored under
  `/kaggle/working/lora_out/torch`; the trainer resumes only when both recipe
  and data fingerprint match. For the current 181-example set, one session
  should suffice.
- **Verification.** CPU checks validate masking, sequence construction,
  memory-rung selection and adapter wiring; they cannot prove GPU training or
  that the trained adapter improves scores. No torch/GPU is available on the
  development machine, so the next full-data GPU run remains unverified until
  its Kaggle log and hold-out A/B are recorded.

## LoRA now: the ordered runbook (stage 1)

Written and checked offline; only the GPU run itself is unverified. LoRA is the
parameterisation (PEFT), not the algorithm - this runbook is stage-1 SFT, not
GRPO. GRPO stays parked until the local reward is repeatable and non-zero (see
the ladder above). SFT does not need the reward to be right, because it learns
from the gold patches, so the current 0/10 local score does not block it.

**1. Publish `training/data/` as a Kaggle Dataset.** DONE -
`bokhangnghunh/gemma4-devagent-sft-data`, private, holding `manifest.json`
(2522 B), `sft_holdout.jsonl` (939,831 B) and `sft_train.jsonl` (3,890,200 B),
each byte-identical to the local file. Kaggle mounts it read-only under
`/kaggle/input/<slug>/`, and Cell F `rglob`s the whole input tree, so the exact
mount path does not matter. The working commands, for a re-upload after the data
changes:

```
cd training/data
python -m kaggle datasets init -p .            # writes dataset-metadata.json here
# edit dataset-metadata.json -> title + id, e.g.
#   bokhangnghunh/gemma4-devagent-sft-data
python -m kaggle datasets create -p . -r tar   # first time only
python -m kaggle datasets version -p . -r tar -m "refresh"   # later updates
```

Three traps, two of them hit on this machine. Bare `python` is the Windows
Store stub, so use `D:/anaconda3/envs/gemma4agent/python.exe -m kaggle`. The
CLI's placeholder metadata is rejected with `Default slug detected, please
change values before uploading`, so edit `title`/`id` first. And
`-p training/data` from the repo root fails on Windows with `No such file or
directory: ...\.kaggle/uploads	raining/data_manifest.json.json` - the CLI
joins the folder path into a temp upload filename that it then cannot create -
so `cd` into the folder and pass `-p .`. `-r tar` keeps the
`.jsonl`/`.json` as plain files (the default `zip` mode hides them inside an
archive), and the dataset stays private.

**2. Attach both datasets** to the training notebook (Add Input -> Datasets ->
yours): `gemma4-devagent-sft-data` for the examples and
`gemma4-devagent-submission` for the bundle Cell F installs into. Cell F
searches all of `/kaggle/input` for `sft_train.jsonl`, so the mount path does
not matter.

**3. Run it in the dedicated training notebook.** Import
`notebooks/gemma-4-developer-agent-lora-sft.ipynb` to Kaggle (File -> Import Notebook) and run it
there. That notebook is a markdown header, a prelude, and Cell F
(`notebooks/cells/train_lora_sft.py`, described under "Cell F - Train the LoRA
adapter" in `notebooks/CELLS_TO_PASTE.md`). Accelerator: `nvidiaL4`.

Keeping training out of the scored notebook is the point: installing the
training stack can move torch/transformers off the versions the competition
wheelhouse pinned, so the two must not share a *session*; and a training cell
sitting in the eval notebook would also fire on every Save Version. Cell F at the
bottom of the existing notebook still works if you would rather keep one file,
but it must still be run in its own session.

The prelude covers the one thing the scored notebook gets for free: a fresh
session has no `/kaggle/working/submission`, and Cell F's install stage copies
the adapter into `<AGENT_DIR>/adapters/main_lora/`. So the prelude rebuilds that
tree from the mounted `gemma4-devagent-submission` Dataset, then checks the
commented `# adapter: main_lora` line is actually there for Cell F to enable -
failing in seconds beats failing after a multi-hour run.

**4. Do not run a GPU smoke subset.** Even a one-example smoke run loads the
entire 31B model and performs the preflight before training, so running Cell F
again for the real set would spend quota on a second model load. The 181-row
set should run once; rely on the CPU-only regression checks for setup validation,
then read Cell F's preflight and checkpoint output. Cell F has no subset limit.

**5. Read the sequence-count line, not just the loss.** `MAX_SEQ_LEN =
8192` preserves the assistant-turn loss target by left-truncating the prompt;
read Cell F's sequence counts to see how often that cut occurs. Do not raise the
limit speculatively: longer sequences increase memory and may lower the fitting
rung selected by the preflight.

**6. Resume across sessions - a correction to the Cell F notes.**
`/kaggle/working` persists for the life of the session; a *new* session starts
with an empty one. To continue from a checkpoint: Save Version before the
session dies (that turns the working directory into the version's output), then
in the next session add that version's output as an input and copy
`/kaggle/input/<slug>/lora_out/torch` to `/kaggle/working/lora_out/torch` before
running Cell F, because the single backend stores checkpoints in that subdirectory.
The trainer checks both the recipe and dataset fingerprint before resuming. For
181 examples one session should be enough.

**7. Install and ship.** `install_adapter` writes
`submission_with_adapter/adapters/main_lora/{adapter_config.json,
adapter_model.safetensors}` and uncomments `adapter: main_lora` in that copy's
`agent.yaml`. Nothing else changes at serving time: the notebook's vLLM cell
already passes `enable_lora=True, max_loras=8, max_lora_rank=128` and calls
`discover_adapters(AGENT_DIR)`, so those two files plus that one line are the
whole integration. Before shipping, A/B it - Gate 1 with the adapter to confirm
the KV number moves, then a small `N_TASKS` eval to confirm behaviour - then set
`INSTALL_IN_PLACE = True` (or point `AGENT_DIR` at the adapter copy) and let the
packaging cell write `submission.zip`. The packager walks the tree
recursively and ships any file under `adapters/` whose extension is in its
allow-list (`.json` and `.safetensors` are the relevant ones here); the whole
archive is capped at 3 GiB, and a rank-16 adapter is tens of MiB.

**Still open after this runbook:** no local GPU, so the run is unverified end to
end; the harness's `gemma4` spelling of an assistant tool call is still unknown
(the assistant turn uses `apply_chat_template`'s default); and a patched vLLM
0.19.1 in the competition image may silently ignore adapters, which is why step 7
checks behaviour instead of trusting the load.

## First real run (2x T4): what broke, and the fix

The first Kaggle run of Cell F died before training, on two independent problems.

**1. Accelerator.** The session came up on `2x Tesla T4` (14.6 GiB, compute 7.5,
no bf16) instead of `nvidiaL4`. The loader reported no bf16 support and tried
float32, sharding 17.3 GiB of weights across two cards. Cell F's `ensure_gpu()`
now hard-exits with that reason, so the mistake costs seconds instead of a
20-minute download.

**2. The processor, not the tokenizer.** `FastModel.from_pretrained` returns
Gemma 4's **processor**, and `ProcessorMixin.apply_chat_template` pre-scans every
message for visual content:

    visuals = [c for c in message["content"] if c["type"] in ["image", "video"]]

Our SFT messages carry plain strings, so that loop walked the string character by
character and indexed each character with `"type"`:

    TypeError: string indices must be integers, not 'str'

The Gemma 4 chat template accepts both shapes - it branches on
`content is string` and `content is sequence` - so `build_sequence` now rewrites
every string body as one text part (`[{"type": "text", "text": s}]`) before
rendering, and falls back to the text tokenizer behind the processor.

Verified offline against the real `chat_template.jinja` and all 102 training
examples (`_tmp_verify_build.py`, since deleted): the parts form renders
identically except for **one** extra space after the system turn - the template's
sequence branch does `item['text'] | trim + ' '` - and that space sits inside the
masked prompt. `build_sequence` builds 102/102 in both copies, and the label mask
still covers exactly the prompt with the assistant turn as the only loss target.Two things the same run exposed that this fix does NOT address: the old `LIMIT = 8` was a
smoke value, so the full run needs all examples; and at `MAX_SEQ_LEN = 8192` the
prompt alone is about two thirds of the window, so a large share of the assistant
turn - the only part carrying loss - was truncated. That part is now fixed:
`build_sequence` left-truncates the prompt instead (BOS kept, the whole assistant
turn survives, the run log counts `N prompt-left-truncated`), pinned offline by
`tests/test_truncation.py` with a Gemma-shaped stub tokenizer (8/8 checks on
both copies of Cell F). The other half of the tokenizer-processor divergence is
also closed: both loaders now render through the same parts-based apply_chat
template path, so the torch backend builds 102, not 100.
Raising `MAX_SEQ_LEN` still costs activation memory, so the cheaper move was to
keep the assistant turn whole and left-truncate the prompt - implemented, not
just planned.

## Offline L4 sessions: stage the base model and the wheels

> **Read "Solved: do not download it" below before running any of this.** The
> normal path is to attach the published dataset and never download the base at
> all. The recipes on this page are the fallback for staging your own copy, and
> they put the download outside `/kaggle/working` because that is the capped
> filesystem.
The competition's code requirements say, in as many words:

> Restricted Use - L4s are only available for notebooks attached to this
> competition.
> No Internet - All L4 sessions must have internet disabled.

The nvidiaL4 accelerator is the supported bf16 option, and **the session that
trains has no network**, so the training dependencies must be attached in a
wheelhouse. Cell F uses the already-mounted base model dataset and installs only
`peft`, `bitsandbytes` and `accelerate` from that wheelhouse; no Unsloth or model
hub download is attempted. The competition's separate wheelhouse under
`/kaggle/input` is the solver sandbox runtime and does not contain these packages.

Stage both in a throwaway session that is **not** attached to the competition
(Internet ON, CPU is enough, no GPU quota spent):

    !df -h /kaggle/working /kaggle/temp      # /kaggle/working holds ~18-19.5 GB
    !df -h /kaggle/temp /kaggle/working       # /kaggle/working holds ~19.5 GB
    !pip uninstall -y hf-xet                 # the reliable way to turn Xet off
    !pip download -q peft bitsandbytes accelerate -d /kaggle/working/wheelhouse

    import os
    os.environ['HF_HUB_DISABLE_XET'] = '1'       # some versions ignore the flag
    os.environ['HF_HOME'] = '/kaggle/temp/hf'    # caches off the capped disk
    os.environ['HF_XET_CACHE'] = '/kaggle/temp/hf/xet'
    from huggingface_hub import HfApi, snapshot_download
    try:
        from kaggle_secrets import UserSecretsClient
        os.environ.setdefault('HF_TOKEN', UserSecretsClient().get_secret('HF_TOKEN'))
    except Exception as exc:
        print(f'no HF_TOKEN secret attached ({exc!r}); trying anonymously')
    repo = 'unsloth/gemma-4-31B-it-unsloth-bnb-4bit'
    info = HfApi().model_info(repo, files_metadata=True)
    total = sum(s.size or 0 for s in info.siblings)
    for s in sorted(info.siblings, key=lambda x: -(x.size or 0)):
        print(f'{(s.size or 0) / 2**30:7.2f} GiB  {s.rfilename}')
    print(f'TOTAL {total / 2**30:.2f} GiB = {total / 1e9:.2f} GB')
    snapshot_download(repo, local_dir='/kaggle/temp/model', max_workers=1)

`/kaggle/temp` is scratch, so a download there cannot be saved as a notebook output -
publish it as a dataset instead (`kaggle datasets create -p /kaggle/temp/model -r zip`
with `KAGGLE_USERNAME` and `KAGGLE_KEY` attached as secrets), which is the only route
past the 19.5 GB cap.

### Solved: do not download it - attach the dataset

The base model is already published on Kaggle, so the staging problem disappears:
`mitahi1810/gemma-4-31b-it-unsloth-bnb-4bit` (public). Verified against the hub on
2026-10-06 with `kaggle datasets files` and the hub tree API - every file size
matches:

| file | mirror | hub (rev 8e256fc6) |
|---|---|---|
| model-00001-of-00004.safetensors | 4,955,672,168 | 4,955,672,168 |
| model-00002-of-00004.safetensors | 4,968,118,751 | 4,968,118,751 |
| model-00003-of-00004.safetensors | 4,996,516,483 | 4,996,516,483 |
| model-00004-of-00004.safetensors | 4,161,484,319 | 4,161,484,319 |
| model.safetensors.index.json | 349,481 | 349,481 |
| tokenizer.json | 32,169,626 | 32,169,626 |
| config.json | 5,586 | 5,586 |
| processor_config.json | 1,688 | 1,688 |
| generation_config.json | 208 | 208 |
| README.md / .gitattributes | 27,903 / 1,570 | 27,903 / 1,570 |
| chat_template.jinja | 16,934 | 18,924 |
| tokenizer_config.json | 20,057 | 22,084 |

The last two differ, and the difference is the useful part. The mirror's
`chat_template.jinja` (16,934 B, sha256
`94899c0f917d93f6fe81c95744d1e8ddab2d21d39228d2e4aec1fb2a25bff413`) is
**byte-identical to the chat template of the served competition checkpoint**
`gemma-4-31b-it-qat-w4a16-ct`, and it is the template `sft_train.jsonl` was
rendered with. The hub's copy is a different, larger template. For this pipeline
the mirror is therefore the *better* artifact, not a degraded one. Its
`tokenizer_config.json` differs from the hub's only inside the embedded
`chat_template` string: every other key (`<pad>`, `<eos>`, `bos_token`,
`padding_side=left`, `response_schema`, `processor_class`, `tokenizer_class`) is
identical, and `tokenizer.json` - the file that decides token ids - matches byte
for byte.

Two more things the check settled:

- **The hub repo is not gated.** The API answers `"gated": false` for
  `unsloth/gemma-4-31B-it-unsloth-bnb-4bit`, so no `HF_TOKEN` was ever needed.
  The `BackendError` seen earlier came from Kaggle's secrets service, not from
  Hugging Face, and the anonymous attempt had already got through.
- **The ceiling is on `/kaggle/working` only.** Unsloth's own Gemma 4 31B Kaggle
  notebook downloads 62.5 GB of BF16 weights without trouble because it never
  passes `local_dir` - the weights land in `/root/.cache/huggingface`, on the
  root filesystem.

`find_local_model()` already looks for exactly this shape (a Gemma `config.json`
with `tokenizer_config.json` and `*.safetensors` beside it), so attaching the
dataset needs no code change. `report_base_dir()` now prints each shard's size
and the template digest in `[1/6]`, which is what makes the table above checkable
from the run log instead of from this document.

**Fallback: stage your own copy as a dataset, not as a notebook output.** To
avoid training on a stranger's mirror, download outside `/kaggle/working` and
publish with the Kaggle API from the staging session - Kaggle's own recipe for
datasets over 20 GB is their notebook "How to create very large datasets from a
notebook". Secrets `KAGGLE_USERNAME` + `KAGGLE_KEY`, a `dataset-metadata.json`
in the directory, then `kaggle datasets create -p /kaggle/temp/model -r zip`. A
dataset is not capped at 19.5 GB, but a *private* dataset is capped at 20 GB and
this one is 19.08 GB, so it may have to be public; and `/kaggle/temp` is scratch
that dies with the session, so the upload has to succeed in that session.

### Solved: do not download it - attach the dataset

The base model is already published on Kaggle, so the staging problem disappears:
`mitahi1810/gemma-4-31b-it-unsloth-bnb-4bit` (public). Verified against the hub on
2026-10-06 with `kaggle datasets files` and the hub tree API - every file size
matches:

| file | mirror | hub (rev 8e256fc6) |
|---|---|---|
| model-00001-of-00004.safetensors | 4,955,672,168 | 4,955,672,168 |
| model-00002-of-00004.safetensors | 4,968,118,751 | 4,968,118,751 |
| model-00003-of-00004.safetensors | 4,996,516,483 | 4,996,516,483 |
| model-00004-of-00004.safetensors | 4,161,484,319 | 4,161,484,319 |
| model.safetensors.index.json | 349,481 | 349,481 |
| tokenizer.json | 32,169,626 | 32,169,626 |
| config.json | 5,586 | 5,586 |
| processor_config.json | 1,688 | 1,688 |
| generation_config.json | 208 | 208 |
| README.md / .gitattributes | 27,903 / 1,570 | 27,903 / 1,570 |
| chat_template.jinja | 16,934 | 18,924 |
| tokenizer_config.json | 20,057 | 22,084 |

The last two differ, and the difference is the useful part. The mirror's
`chat_template.jinja` (16,934 B, sha256
`94899c0f917d93f6fe81c95744d1e8ddab2d21d39228d2e4aec1fb2a25bff413`) is
**byte-identical to the chat template of the served competition checkpoint**
`gemma-4-31b-it-qat-w4a16-ct`, and it is the template `sft_train.jsonl` was
rendered with. The hub's copy is a different, larger template. For this pipeline
the mirror is therefore the *better* artifact, not a degraded one. Its
`tokenizer_config.json` differs from the hub's only inside the embedded
`chat_template` string: every other key (`<pad>`, `<eos>`, `bos_token`,
`padding_side=left`, `response_schema`, `processor_class`, `tokenizer_class`) is
identical, and `tokenizer.json` - the file that decides token ids - matches byte
for byte.

Two more things the check settled:

- **The hub repo is not gated.** The API answers `"gated": false` for
  `unsloth/gemma-4-31B-it-unsloth-bnb-4bit`, so no `HF_TOKEN` was ever needed.
  The `BackendError` seen earlier came from Kaggle's secrets service, not from
  Hugging Face, and the anonymous attempt had already got through.
- **The ceiling is on `/kaggle/working` only.** Unsloth's own Gemma 4 31B Kaggle
  notebook downloads 62.5 GB of BF16 weights without trouble because it never
  passes `local_dir` - the weights land in `/root/.cache/huggingface`, on the
  root filesystem.

`find_local_model()` already looks for exactly this shape (a Gemma `config.json`
with `tokenizer_config.json` and `*.safetensors` beside it), so attaching the
dataset needs no code change. `report_base_dir()` now prints each shard's size
and the template digest in `[1/6]`, which is what makes the table above checkable
from the run log instead of from this document.

**Fallback: stage your own copy as a dataset, not as a notebook output.** To
avoid training on a stranger's mirror, download outside `/kaggle/working` and
publish with the Kaggle API from the staging session - Kaggle's own recipe for
datasets over 20 GB is their notebook "How to create very large datasets from a
notebook". Secrets `KAGGLE_USERNAME` + `KAGGLE_KEY`, a `dataset-metadata.json`
in the directory, then `kaggle datasets create -p /kaggle/temp/model -r zip`. A
dataset is not capped at 19.5 GB, but a *private* dataset is capped at 20 GB and
this one is 19.08 GB, so it may have to be public; and `/kaggle/temp` is scratch
that dies with the session, so the upload has to succeed in that session.

### Measured: the base is 17.8 GiB and the bucket is about 18 GB

The pre-check settled the two open questions. The repo is **17.8 GiB
(19.1 GB)** of genuine weights - no GGUF, no extra formats, nothing
droppable - and the download fails a second time, now from `http_get`, because
one copy of those weights does not fit `/kaggle/working`: **19.08 GB of
payload against a 19.5 GB cap**, with the downloader's own `.incomplete`
copy counted against the same cap.

The arithmetic from the failed run: a shard of 4,161 MB was refused with
3,065 MB free, so the finished files plus the free space came to roughly 18 GB
of bucket. Kaggle's documentation says up to 20 GB of output and this filesystem
reports less, and any killed download keeps its gigabytes - the two failures
here were the same session (`/tmp/ipykernel_16/`), so the second attempt was
already carrying the first one's leftovers.

**Read `df` against the listing before downloading.** Free space >= the TOTAL:
the plain single-session download works. Free space < the TOTAL: see the next
section.

One thing worth knowing: the 20 GB ceiling applies only to `/kaggle/working`.
The container's root filesystem is far larger - Unsloth's own Gemma 4 31B Kaggle
notebook downloads 62.5 GB of BF16 weights there without trouble, because it
leaves the default HF cache (`/root/.cache/huggingface`) alone instead of
passing `local_dir`. The ceiling bites only because an offline L4 session can
read weights only from an attached input, which must be a version output or a
dataset and is therefore capped.

### The model does not fit one session: split the shards

Half the shards per staging session, both attached to the training session, and
joined by symlinks so a single directory appears with no extra bytes on disk.

Staging session 1 - run the setup recipe, then this instead of the plain
download:

    shards = sorted(s.rfilename for s in info.siblings
                    if s.rfilename.endswith('.safetensors'))
    meta = [s.rfilename for s in info.siblings
            if not s.rfilename.endswith('.safetensors')]
    HALF = len(shards) // 2
    PART = 1                       # 1 now, 2 in the next session
    mine = shards[:HALF] if PART == 1 else shards[HALF:]
    snapshot_download(repo,
                      local_dir=f'/kaggle/working/model_part{PART}',
                      allow_patterns=mine + (meta if PART == 2 else []),
                      max_workers=1)

Then Save Version -> Quick Save with the advanced "save output files" option -
about 9.5 GB, comfortably under every cap. Start a **new staging session**, re-run
the setup recipe, set `PART = 2`, save that version too, and attach both outputs
to the training notebook.

Training session, before Cell F - rebuild one directory out of symlinks, which
costs no disk because the inputs are read-only mounts:

    import glob, os
    os.makedirs('/kaggle/working/model', exist_ok=True)
    for p in glob.glob('/kaggle/input/*/model_part*/*'):
        dst = '/kaggle/working/model/' + os.path.basename(p)
        if not os.path.exists(dst):
            os.symlink(p, dst)
    print(sorted(os.listdir('/kaggle/working/model')))

Then set `SFT_MODEL_DIR = '/kaggle/working/model'` before running Cell F - the
finder honours it - and confirm the directory holds one `config.json`, one
`model.safetensors.index.json` and every shard the index names.

The alternative is to upload the staged model as a Kaggle **Dataset**
(`kaggle datasets create -p ... -r tar`, capped at 20 GB like everything else,
and it needs the API token inside the notebook). That is the route to prefer if
you would rather have a durable input than two saved versions, and it works from
`/kaggle/temp` - which is on the roomy root filesystem - without ever writing the
weights into `/kaggle/working`.

> **Superseded for the normal path.** Everything below is the fallback for
> staging your own copy. For the training run itself, attach the existing
> dataset ("Solved: do not download it" above) and skip all of it.

> **Superseded for the normal path.** Everything below is the fallback for
> staging your own copy. For the training run itself, attach the existing
> dataset ("Solved: do not download it" above) and skip all of it.

### The first failure is disk, not the quota

The first attempt died inside `snapshot_download` with
`RuntimeError: File reconstruction error: IO Error: No space left on device
(os error 28)` raised from `xet_get`. That is not "the model does not fit a
Kaggle session" - it is the downloader needing **two** copies at once:

- `/kaggle/working` is capped near 19.5 GB and the model is about 18 GB.
- With Xet on (the default once `hf-xet` is installed), the downloader also
  fills `$HF_HOME/xet` - `/root/.cache/huggingface/xet` - with reconstructed
  chunks, and writes the file through
  `/kaggle/working/model/.cache/huggingface/download/<name>.<etag>.incomplete`,
  which lives *inside* `local_dir` and therefore counts against the same cap.

The recipe above removes all of it: `pip uninstall -y hf-xet` (uninstalling is
the reliable form - `HF_HUB_DISABLE_XET=1` is documented but ignored by some
`huggingface_hub` versions), `HF_HOME`/`HF_XET_CACHE` pointed at `/kaggle/temp`
(scratch, outside the 19.5 GB), and `max_workers=1` so only one file is being
reconstructed. That leaves a single ~18 GB copy inside `/kaggle/working`, which
fits. The `HfApi().model_info(..., files_metadata=True)` pre-check prints the
repo's total size before anything is written, so a repo carrying extra formats
shows up as a number instead of as another crash; if it is much more than
~18 GB, add
`allow_patterns=['*.safetensors', '*.json', '*.jinja', 'tokenizer*', '*.model',
'*.txt']`.

After a failure, `rm -rf /kaggle/working/model` and retry in a **new session**:
a half-finished download keeps its gigabytes, and the retry counts them against
the same cap. Expect the edit above to be the whole fix - the model does fit,
it just needs to be the only thing being written.

Two further traps here, both hit on the first attempt. First, try the download **without**
a secret: the unsloth mirror is usually not gated, so the token is often
unnecessary. Second, never let the token lookup abort the cell - an *unattached*
secret raises `BackendError: No user secrets exist for kernel id ... and label
HF_TOKEN` from Kaggle's own secrets service before Hugging Face is contacted,
which reads like a 401 and is not one. If the token really is needed, create the
secret in Add-ons -> Secrets **and** tick "attach" on the staging notebook, then
restart that session: secrets are per-notebook and session-scoped, so a session
started before the attach cannot see it. Run this on **CPU only** - it is pure
network and disk, so it should not spend the weekly GPU hours on an accelerator
it cannot use.

`pip download` resolves against the packages already in the image, so the
wheelhouse is only what unsloth adds - about 150 MB, matching the T4 run's
download log - not a second copy of torch. Save Version -> **Save & Run All
(Commit)**, then attach that output to the L4 notebook. The commit keeps that
notebook's Internet setting and can read attached secrets; the competition is not
attached to it, so nothing forces either off. If the commit fails, run the cells
interactively and use Save Version -> Quick Save with the advanced "save output
files" option.

Do **not** use Save & Run All on the *training* notebook afterwards: it would
retrain from scratch in a fresh offline session and burn another L4 slot. Capture
the adapter with Quick Save, or simply download the two adapter files from the
session's file browser and upload them as a dataset.

Cell F then finds both by itself:

- the wheelhouse: any `**/wheelhouse` directory of `.whl` files under
  `/kaggle/input`, installed with `pip install --no-index --find-links ...`
- the base: any directory under `/kaggle/input` holding a `config.json` whose
  `architectures` mention Gemma next to `*.safetensors` and `tokenizer_config.json`

`SFT_WHEELHOUSE`, `SFT_MODEL_DIR` and `SFT_INPUT_DIR` override the search, and
with neither staged Cell F falls back to the old PyPI + hub path and says so in
`[1/6]`. The base is ~18 GB against a ~19.5 GB notebook-output cap, so it wants a
staging session of its own: keep `/kaggle/working` holding the model and the
wheelhouse and nothing else, and if the version save still complains, split the
safetensors shards across two datasets and reassemble them in the training
session before Cell F runs.

If `pip install --no-index` fails with "No matching distribution found", the
wheelhouse is missing a dependency: rebuild it in an Internet session running the
same image, because the wheel tags are per-Python-version.


## Status update: stage 1 SFT ran, and the check that would have caught a bad adapter was broken

The 4x L4 Kaggle run finished on 2026-10-06. `BACKEND='auto'` behaved as
designed: the Unsloth loader failed its pre-flight (`ValueError: too many values
to unpack (expected 4)` from `repeat_kv`) after 2m18s of loading, released its
GPUs, and the plain transformers + peft + bitsandbytes loader trained on the
same 4-bit weights.

    [5/6] 100 examples, 13 steps, 6068s (1:31:38), 1.682140 -> 0.777603
    saved /kaggle/working/lora_out/final_adapter
    [6/6] adapters/main_lora/adapter_model.safetensors  509.4 MiB
          agent.yaml: adapter: main_lora (uncommented)

The loss falls monotonically over the first seven steps and then bounces around
0.54-0.78, which is what 13 steps of a rank-16 LoRA on 100 examples looks like:
the direction is set, the noise has not averaged out. The next step is not more
epochs, it is the A/B on the hold-out tasks (a fresh session, vLLM, this bundle
against the base) - that is the only measurement that says whether the adapter
helps rather than merely moving.

Two things that run exposed, both fixed:

- **The no-op check checked nothing.** `[6/6]` ended with
  `<name>: F32 (not checked)` for all 616 `lora_B` tensors, because it only
  looked at their dtype. Dtype cannot separate a trained adapter from an
  untrained one: peft initialises every `lora_B` to zeros, and a trained one is
  stored as F32 exactly like an untouched one. The one property that *is*
  decidable - is every `lora_B` still exactly zero - was the one it did not
  read. It now reads the values (peak `|value|` per tensor, via the IEEE-754
  bit patterns, still pure stdlib) and prints a verdict per tower:
  `REAL`, `NO-OP`, `PARTIAL`, `DIVERGED` or `SUSPECT`. The vision tower is
  judged separately from the language tower and is *expected* to be all zero,
  because `sft_train.jsonl` is text-only - calling that a failure would have
  flagged every good run.
- **Unsloth has to be imported before transformers**, not after: it says so
  itself (`Unsloth should be imported before [transformers, peft]`), and with
  `BACKEND='auto'` the old import order meant the first candidate was evaluated
  against a half-patched stack. The cell now imports it first when it is the
  loader it is about to try, and imports neither for `BACKEND='torch'`. The
  `requires_grad` warning in the training log (`float(loss)` -> `loss.detach()`)
  is fixed in the same pass.

`notebooks/cells/check_adapter.py` (**Cell Q**) is the same checker as a
standalone cell: paste it into any session, CPU only, and it prints a verdict for
every `adapter_model.safetensors` under `/kaggle/input` and `/kaggle/working`
(plus `adapter_config.json`'s `r`, `lora_alpha`, `target_modules` and base). That
is the cheap half of the QA - it says the adapter is not a no-op, not that it
helps. It is generated from Cell F by `notebooks/sync_cells.py`, which also
embeds every cell into `CELLS_TO_PASTE.md` and the notebook and verifies the
three copies are byte-identical (`python notebooks/sync_cells.py`; `--write` to
fix drift). The hand-rolled version of that sync is what let the notebook and the
paste doc disagree.

The first Cell Q run on Kaggle checked nothing, and how it failed is worth
recording: it printed a single `UNREADABLE` line for
`kernel-2c738d3c-....json`. ipykernel's own argv ends in
`-f /root/.local/share/jupyter/runtime/kernel-<uuid>.json` and that connection
file exists, so a `Path(a).exists()` filter adopted it as the only candidate -
which also meant the auto-search never ran, so the real adapter was never opened.
The filter now accepts only directories and `.safetensors`; an empty search lists
the `.safetensors` files that ARE there (usually the base model's shards, which at
least shows the mount is fine and the adapter is not attached); a `PATHS` entry
that does not exist is named rather than ignored; and a run in which every file is
`UNREADABLE` no longer ends in the "do not ship" verdict it cannot support.

The re-run on 6 Oct 2026, in the session that still held the adapter, returned
`REAL`: 410/410 language-tower `lora_B` non-zero, `|value|` 0.001061 .. 0.03161,
the 189 tensors outside the language tower still zero as expected, `r=16`,
`alpha=32`. The same numbers came from `lora_out/torch/checkpoint-13` and from
`submission_with_adapter/adapters/main_lora`, so the installed bundle really does
carry the trained adapter and not an empty shell. Three things came with it:

- The competition's own `sample_submission/adapters/{main_lora,tool_lora}` are
  all-zero no-ops too (`r=4`, `alpha=8`, `q_proj`+`o_proj`,
  base `google/gemma-4-31b-it-qat-w4a16-ct`). The "sample adapters are no-ops"
  claim rested on the wheelhouse's files before; now it rests on the official
  sample as well, and a non-zero adapter is already ahead of it on that axis.
- Our `adapter_config.json` names the *local* unsloth bnb-4bit dataset path as its
  base, while the harness serves `gemma-4-31b-it-qat-w4a16-ct`. So the A/B has a
  second question to answer, before any score: does patched vLLM 0.19.1 load
  these weights against the packed W4A16 base at all.
- The tensor count settles at 599 `lora_B` (410 language, 189 vision). The file's
  509.4 MiB is ~133.5M F32 values against the 133,481,728 trainable parameters
  the run reported, so the whole adapter is in there; the earlier 616 came from
  the version of the check that proved nothing, and nothing depends on it now.

Still open, in order:

1. The A/B on `training/data/sft_holdout.jsonl` in a fresh vLLM session. Nothing
   below it can be interpreted until this exists; a 509 MB adapter that loads and
   changes nothing on 24 held-out tasks is a real possible outcome.2. **The two backends built different sequences - resolved in this pass.** The
   Unsloth path built 102 and skipped none; the torch path built 100 and
   skipped two (`fastapi_14463`, `fastapi_13786`, "prompt alone exceeds
   max_seq_len=8192") because `load_tokenizer` used a plain `AutoTokenizer`
   while the Unsloth path went through Gemma 4's *processor*. Both loaders now
   render through the same parts-based `apply_chat_template` fallback
   (`_render` retries on the text tokenizer behind the processor, which is
   what a skip was), and right-truncation is gone (`build_sequence`
   left-truncates the prompt), so the skip no longer fires at all - the same
   102 sequences on either backend, pinned by `tests/test_truncation.py`.
   A future run trains on the full set on both backends.
3. Cell P still has not been run. It is the only thing that decides whether the
   >4-dim key comes from a mis-generated attention body or from a 4-D
   `hidden_states`, and therefore whether the ~2x faster Unsloth path is
   recoverable.

## The adapter does not load: vLLM rejects the vision tower (found by the first A/B attempt)

The first arm-A session got much further than the earlier one - the
`RuntimeError: Failed to infer device type` did not recur, the 31B QAT base loaded
across 4x L4 at `tensor_parallel_size=4` (88.7 s of shard loading, 222.6 s to a
warmed engine, 37,344 KV tokens) - and then died at the moment the adapter was
attached:

    ValueError: While loading /kaggle/working/submission/adapters/main_lora,
    expected target modules in {'down_proj', 'embedding_projection', 'gate_proj',
    'k_proj', 'o_proj', 'q_proj', 'up_proj', 'v_proj'} but received
    ['vision_tower.encoder.layers.0.mlp.down_proj.linear', ...]

Nothing about the weights is wrong. vLLM 0.19.1 `LoRAModel.from_local_checkpoint`
walks every tensor in `adapter_model.safetensors` and keeps
`module_name.rsplit('.', 1)[-1]` as a base name; anything outside the model's
expected set is fatal. Our 189 vision-tower modules are stored as
`base_model.model.model.vision_tower.encoder.layers.N.<proj>.linear.lora_A|B.weight`
- the vision tower wraps its Linear layers - so their base name is the literal
string `"linear"`. The message prints *full* module names, which makes it read
like a path-mapping problem; it is a base-name problem. The `skip_prefixes` hook
that could have rescued them is passed by the model class, not by the CLI, so no
server flag bypasses the check (`vllm-project/vllm#41702` is the same failure on
an unsloth-trained Gemma4, closed as not planned).

This was not an A/B artifact: the harness starts the same server with the same
adapter, so the scored run would have died the same way, after ~4 minutes of
loading.

The fix is to delete the keys vLLM cannot map, and here that is provably
lossless. A LoRA delta is `B @ A`; measured on the shipped file, all 189 vision
`lora_B` tensors are still at their zero initialisation (every byte `0x00`, hence
exactly `+0.0`), so their delta is exactly zero whether they load or not. Their
`lora_A` factors are non-zero random, which does not matter for the same reason.
Only the 410 language modules carry learning (`lora_B` max `|value|` 0.0316,
`lora_A` max 0.0210).

`scripts/prune_adapter.py` (stdlib only, no torch) enforces that proof: it refuses
to drop a `lora_B` tensor that is not all-zero unless `--force`, removes the rest,
rewrites the safetensors container, and then checks the artifact - name set,
`__metadata__`, header/data layout, dtype/shape, byte-identical payloads against
the original, and a replay of vLLM's own base-name rule.

| | before | after |
| --- | --- | --- |
| tensors | 1198 (599 A+B pairs) | 820 (410 pairs) |
| file bytes | 534,111,600 | 489,840,816 |
| sha256 | `ed0930d0...07434` | `96f8001c...7e7ab` |
| unpacked bundle | 509.39 MiB | 467.17 MiB |

The pre-prune file is kept outside the bundle at
`.freebuff/backup/main_lora/adapter_model.safetensors` (untracked, 534,111,600 B,
sha256 `ed0930d0...07434`) until arm A confirms the pruned adapter is accepted.
Re-running `python scripts/prune_adapter.py .freebuff/backup/main_lora` reproduces
the shipped file byte for byte, which is how the shipped one was produced.

What this does *not* settle: whether patched vLLM actually **applies** the
remaining language LoRA against the packed W4A16 base, given the
`base_model_name_or_path` mismatch. Loading without complaint is only the
precondition; the A/B is still the measurement.

### The next attempt failed earlier: an empty working copy, over a pre-prune mount

The prune cell was then pasted into a session whose `/kaggle/working/submission`
had never been rebuilt, and it died on
`FileNotFoundError: /kaggle/working/submission/adapters/main_lora/adapter_model.safetensors`
- a message about the adapter that hid the real cause, an empty working folder. Two
paths are in play and they are easy to confuse: `/kaggle/input/datasets/<owner>/<slug>`
is the attached Dataset (read-only), and `/kaggle/working/submission` is the working
copy the harness and vLLM read. The mount is read-only and the working copy does
not survive the session, so pruning can only ever happen in the working copy, and
that copy has to be rebuilt from the mount every time.

The attached Dataset was stale in the same way. `kaggle datasets list -m` reports it
at 470,580,044 bytes; compressing the pre-prune adapter at the level the CLI uses
gives 470,562,042 bytes, and the bundle's other files account for the ~12 KB left,
while the shipped pruned bundle packs to 452,696,050. So the mounted version is the
pre-prune one, and a session that copies it and starts the server reproduces the
original vision-tower crash.

`notebooks/cells/bundle_setup.py` ("Cell R" in `notebooks/CELLS_TO_PASTE.md`) is what
a session now starts with. It prints what is mounted, rebuilds the working copy from
the newest `agent.yaml` under `/kaggle/input` (from the folder, or from the `.zip`
the CLI uploads when the mount still shows the archive), prunes the adapter in that
session, and asserts the end state: 820 tensors, 489,717,760 payload bytes, no
`vision_tower` key. Only the payload total is asserted, never a hash: torch's
`save_file` lays the header out differently from the locally built file, so the file
bytes legitimately differ while every kept tensor is identical.

Fixing the Dataset instead is not possible from this machine: with
`KAGGLE_API_TOKEN` set, `kaggle datasets list -m` answers 200 while `files`, `status`
and `download` all answer 403 from `api.kaggle.com/v1/...`, so no version can be
uploaded or inspected from here. That upload has to happen in the Kaggle web UI.

`tests/test_cell_r.py` runs the cell in a sandbox with a numpy-backed
safetensors stand-in. On the real pre-prune file it loaded 1,198 tensors, proved the
378 vision `lora_B` are zero, kept 820, and reported every kept tensor identical with
payload 489,717,760.

### It happened a second time, so the cell now sets the arm itself

The same `FileNotFoundError` came back on 2026-10-07 from a different session - the
pasted traceback names `safetensors/torch.py` line 336, the earlier one line 359, so
it was a different image rather than the first failure re-sent. The prune cell had
been pasted again without the rebuild ahead of it. That is enough to stop treating
"run the copy step first" as something a person has to remember.

`bundle_setup.py` therefore covers both arms. The statement after its comment block
is `ARM = 'adapter'`, and section 3 branches on it:

- `ARM = 'adapter'` - arm A, what the cell always did: check every vision `lora_B` is
  zero, rewrite the file without the vision tower, re-read it and compare every kept
  tensor, assert the 489,717,760-byte payload.
- `ARM = 'base'` - arm B: `adapters/` is removed and the working copy's `agent.yaml`
  has its `adapter: main_lora` line replaced by `# adapter: none (base arm)`, so the
  hand-pasted strip cell is no longer needed either.

Sections 1 and 2 - finding the bundle and rebuilding the working copy - are identical
for both arms, which is the point: no session can reach the adapter before the folder
that holds it exists. When the adapter genuinely is missing in arm A the cell says so,
and now also names the other reading: "if you meant arm B, set ARM = 'base' at the
top".

`tests/test_cell_r.py` covers eight cases: `real`, `pruned`, `zip`, `zip-nested`,
`empty`, `no-adapter`, `base`, `base-zip`. The base cases assert `adapters/` is gone
and the adapter line is commented out; `real` and `pruned` assert the end state above
(820 tensors, 489,717,760 payload bytes, no vision key). All eight exit 0.

### Cell R ran for real on Kaggle on 2026-10-07, and the hash question answered itself

The session attached both the competition data and the Dataset, so section 1 listed two
folders and had to choose:

```
folder : /kaggle/input/competitions/gemma-4-developer-agent/sample_submission -> [...]
folder : /kaggle/input/datasets/bokhangnghunh/gemma4-devagent-submission -> [...]
```

It chose the Dataset, and section 3 reported the expected shape: 1,198 tensors,
533,926,912 payload bytes, 378 vision keys, then `dropped 378 ... kept 820 tensors,
every one identical`. Section 4 printed 489,840,816 bytes / payload 489,717,760 / 0
vision keys, then `OK: this is the adapter the A/B is meant to serve`.

Two things came out of that output.

**The competition mount carries a decoy bundle.** `sample_submission` has its own
`agent.yaml`, `adapters/`, `configs/`, `eval_config.yaml`, `prompts/` and `sub_agents/`
- it looks complete, and its adapter is the all-zero no-op. The cell originally picked a
folder by `agent.yaml` mtime alone, which is a coin flip between the two. It now ranks
any folder under a `sample_submission` path last, prints which one it rejected and why,
and - if the sample is all that is mounted - copies it with a `WARNING` that this would
score the base model. `tests/test_cell_r.py` pins both: `two-folders` (the sample
newer by an hour, the Dataset still chosen) and `only-sample` (the warning fires).

**The sha256 differs and that is not a problem.** The notebook's file is 489,840,816
bytes with a 489,717,760-byte payload, exactly the shipped file's numbers, but its hash
is `1db843f723b7428b...` against the shipped `96f8001c4b46e02a...`. Same size, and the
cell had already proved every kept tensor byte-identical to the one it read with
`torch.equal`. What is left that can differ is arrangement: the safetensors header is
JSON written in the order the tensor dict iterates, and the loader's dict order is not
part of the format's contract, so the key order - and with it the order of the payloads
behind them - is free while every decoded tensor is the same. The shipped file's order
does follow the backup's with the vision keys removed (checked), so the divergence is on
the write side, not in the content.

The rule that follows is the one the cell already implements: assert the payload total
(it counts tensor data and is layout-independent) plus a per-tensor `torch.equal` against
what was read, and never a hash. A hash assertion would pass locally and fail on Kaggle
while the file was, tensor for tensor, correct.

### It came back a third time, and the cause is no longer the mount

The same `FileNotFoundError` arrived again on 2026-10-07 - same file, same
`safetensors/torch.py` line 336 - this time after Cell R had been pasted into the
notebook. That detail is the diagnosis. Cell R rebuilds `/kaggle/working/submission`
and prunes in the same run, so a session that has run it in the adapter arm cannot
produce this traceback. The file is absent, and only two states make it absent:

- **the old prune cell ran in a kernel where Cell R had not run** (or had not run
  since a restart, because the working copy is per session), so the folder does not
  exist at all - that cell copies nothing and deletes nothing;
- **Cell R ran as the base arm**, `ARM = 'base'`, which removes `adapters/` on
  purpose, while the notebook still held the arm-A prune cell above it.

A third state is possible and the cell separates it from the other two. The mounted
Dataset version could itself hold no adapter in `adapters/main_lora/`, in which case
the copy succeeds, the folder appears in Cell R's section 2 listing, and the file is
still not there. That is what Cell R's own section 3 report answers: it prints
`missing: ...` and then the names `adapters/` actually holds.

The downloaded arm-B notebook identifies the state, and it is the harmless one. Its
copy cell carries execution count 2 and its output lists the working copy including
`adapters`, so the copy ran and succeeded. The prune cell right below it carries
execution count 4, so it was not the execution that followed the copy. The cell that
ran in between is no longer in the saved notebook - the download contains no Cell R at
all - and the operator confirms it was Cell R with `ARM = 'base'`. Nothing failed:
execution 2 copied a complete bundle, execution 3 removed the adapter because in the
base arm that is the point, and execution 4 was a cell whose only job is to read the
file execution 3 had deleted. The traceback was the base arm working.

`notebooks/gemma-4-developer-agent-khang-duong-arm-b.ipynb` was rebuilt the same day so
the pair cannot do that again: the copy cell and the prune cell are gone, Cell R sits
where they were with `ARM = 'base'` and a comment saying so, and a markdown note above
it records this session's execution counts. Nothing else in the file moved - 20 cells
in, 20 cells out, every other cell and output untouched - and it still validates as
nbformat 4.5.

Every reading has the same fix, which is why the cell and not the operator had to
change: the standalone prune cell has to leave the notebook. It was never a fallback
- its only job was to prune a file Cell R now creates, prunes and verifies in one run
- and its failure mode is a message about the adapter when the truth is a folder that
does not exist. In the arm-A notebook that is one edit before the next run: delete the
cell whose first line is `import shutil`, the one that assigns
`AD = Path('/kaggle/working/submission/adapters/main_lora')`, and paste Cell R where
it was.

There is a matching trap on the other side, now printed by the cell itself: a copy
cell left in the notebook undoes Cell R if it runs afterwards. In the base arm it
brings `adapters/` back with the Dataset, and in the adapter arm it brings back the
un-pruned file the server rejects. So the copy step is Cell R's job from now on, and
the old copy cell belongs next to the prune cell - deleted.

The ordering rule is unchanged and worth stating once more, because it is the thing
the traceback hides: `adapters/` is read from the session's working copy, the working
copy is rebuilt from the read-only mount, and the mount is still the pre-prune Dataset
(470,580,044 bytes). A session is therefore Cell R first, then Cell A, then the graph,
config and vLLM cells.

### The vLLM cell died on a harness import the earlier session had

The `## 4. Start vLLM Server` cell stopped on 2026-10-09 before vLLM was reached at
all:

```
ModuleNotFoundError: No module named 'swegemma.models.discovery'
```

The line numbers locate the fault exactly. Line 3 (`from adk_submission import
VllmConfig, VllmServer, discover_adapters`) and line 4 (`from swegemma.config import
ALLOWED_ADAPTER_EXTENSIONS`) both imported, and only line 5 - the
`validate_single_declared_model` helper - did not. Nothing about the submission is
implicated: the failure is upstream of `AGENT_DIR` and of vLLM.

It is not a notebook change either. The 2026-10-07 arm-A session ran that exact cell
from the same mounts and reached `vLLM server started on http://127.0.0.1:8000/v1
(tp=4)` - the notebook's own copy of the cell carries execution count 8 and that
output. So `swegemma` in that session exposed `models.discovery` and this one's build
does not. Two readings survive: the wheelhouse dataset version attached to the session
differs, or the wheelhouse install did not take and an older copy already in the image
is being imported. The `swegemma` version Cell A prints is what separates them -
`swegemma 0.2.7` on 2026-10-07 - so that line is worth reading before anything else
on the next session.

The helper did one thing: read the model name `agent.yaml` declares. The cell
therefore no longer depends on it. It imports it defensively and, when the module is
absent, scans `agent.yaml` for the top-level `model:` line and asserts there is
exactly one. `yaml.safe_load` cannot do that read: agent.yaml embeds
`!include prompts/system.md`, which safe_load has no constructor for, which is why the
fallback is a regex over the text. Both arms and both runners of the cell are
unaffected - `declared_model` still ends up in
`create_model_registry(aliases=[declared_model, TARGET_MODEL_NAME])`, and on
2026-10-07 it was the same string the helper returned.

If a future session still cannot see the module, the one-line probe is
`python -c "import swegemma, pkgutil; print(sorted(m.name for m in
pkgutil.walk_packages(swegemma.__path__, 'swegemma.')))"`, which lists what the
installed build actually exports.

`tests/test_declared_model_fallback.py` pins all of it without a GPU: the
fallback returns `gemma-4-31b-it-qat-w4a16-ct` from the real `submission/agent.yaml`,
the harness helper is still called when the module imports, an `agent.yaml` with two
`model:` lines or none aborts, the patched cell compiles, and only cell 11 of the
notebook differs from HEAD. That last comparison reads the git blob as bytes on
purpose - universal-newline decoding rewrites two lone CR bytes inside cells 4 and 7
and reports them as changed when they are not, which is how a first attempt at this
test produced a false failure.

### The fallback ran for real, and the arm-A session is replicated

On 2026-10-09 the patched cell ran on Kaggle and printed, in order: the one-line
notice (`swegemma.models.discovery is missing in this session; agent.yaml declares
'gemma-4-31b-it-qat-w4a16-ct'`), `MODEL_PATH exists: True`, and `vLLM server started
on http://127.0.0.1:8000/v1 (tp=4)`. That is the same three lines that ended the
arm-A session, plus the notice, so the module being absent cost nothing - same
served model, same tensor parallelism, same endpoint. The fallback notice is now
the permanent tell for which arm of the import the session took; had it not
printed, the harness helper would have been used, and seeing it printed rules out
any silent change in what the helper would have returned.

The version question stays open and now matters less: the cell works with either
build, but `swegemma.evaluate` drives cell 14, so Cell A's `swegemma ...` line
still decides whether a session is trustworthy for the eval, not just startable.
The probe stays in this document for the session that has GPU time to spend on
the answer.

### Arm B ran on 2026-10-09, and it confirms the LoRA's 1/7 was real; the versions did move

`notebooks/gemma-4-developer-agent-khang-duong-arm-b.ipynb` came back with the full
arm-B session: Cell R printed `== Cell R: arm 'base' ==`, chose the Dataset over the
sample submission, and reported `adapters/ was present: True | now removed: True` with
`agent.yaml adapter line: ['# adapter: none (base arm)']` - the base arm asserted and
correct. Cell A passed, the server started, and the eval cell ran with
`RUN_TAG = 'ab_base'`, the same ten `ALWAYS_INCLUDE` tasks. The total:

```
Resolved 1/10 tasks in this run (ab_base)
Locally trustworthy subset (7 tasks, wheels/snapshot confounds excluded): resolved 1/7
```

Arm A (`ab_adapter`) was 1/10 and 1/7. So with this iteration's prompts, the LoRA
changes nothing measurable: the same one task resolves with whatever model is served,
and the adapter's contribution is inside the noise of a 10-task sample. The honest
framing is that one A/B pair cannot prove the adapter is useless - it proves only
that 1/7 vs 1/7 is no evidence it helps, at this sample size. The iteration-5/6
prompt-side fixes (0/10 twice) plus the adapter equal to base at 1/10 both say the
remaining gap is prompt/harness strategy, not weights - which is what the calibration
section in docs/leaderboard_submission.md predicted for the hidden run.

The single resolved task was `rich_4077`, in both arms: arm A at 400 patch chars,
19 tool calls, 212.8 s; arm B at 423 chars, 17 calls, 190.5 s; both exit_code=0.
That reproduction strengthens the read: the task the base model solves,
the adapter does not change - and the per-task lines in each notebook pin it, since
they are the only `resolved=True` lines either file holds (checked by re-extraction,
not memory).

**The harness versions moved, and the 1/7 carries that footnote.** Cell A printed
`swegemma 0.2.11` and `adk_submission 0.2.13` - not the `0.2.7` / `0.2.12` of the
2026-10-07 arm-A session. Both arms-unlike-earlier-runs caveats apply: this run's
harness is newer than the calibrated one, so part of any difference from iteration 10
(1/10, 1/7) could be the harness rather than the prompts. But since the A/B**inside**
this session held the versions constant across both arms, the arm-vs-arm conclusion
(the adapter adds nothing measurable) stands unconfounded; only the run-to-run
comparison (1/10 pre-A/B vs 1/10 arm A) does not. The eval also still hit the
`[src-fix] WARNING: no sandbox setup script was patched` line, so httpx/requests
tasks may grade against unreleased wheels in both arms alike.

Session mechanics worth keeping: the arm-B notebook still carried execution counts
1-8 from the run and every output, and the fallback notice printed again - so the
run saved cleanly and Cell R's assertion, not the server cell, is what made it the
base arm. The Dataset mount is still the pre-prune version; Cell R pruned in-session
as designed.

### What the SFT set is, where it came from, and what a weakness-free upgrade looks like

`training/data/` holds the current training set (template
`iter15-sft-v5+prefix21`): 181 train examples (105 gold-patch rows and 76 verified
trajectory-prefix rows) + 24 frozen hold-out examples. The gold-patch base was
exported by `training/export_sft.py` from the competition's `tasks.jsonl` (only
tasks with replayable gold patches); the extra rows come from resolved training-pile
agent traces. The gold-patch examples use this iteration's system prompt, the
captured HARNESS_README 5.2 `build_agent_prompt` user turn, and assistant tool
calls replayed against task snapshots. The 76 added trajectory prefixes instead
preserve each resolved agent's real decisions and tool observations; their
`meta.template` distinguishes them from gold replay examples. The 24-task
hold-out remains unchanged.

What the prior A/B says about the earlier set, and the honest reading:

- **The earlier LoRA trained from a 102-example set did not move resolve rate
  off the noise floor (1/10 / 1/7, both arms).** That result does not measure the
  current 181-row set; the later data expansion has not yet been trained and
  scored.
- **Trajectory shape is still the recent data addition.** The 76 prefix rows
  teach decisions from resolved traces; they are not gold replays. The newest
  trace, `requests_6644`, passed its checkpoint test, although the diagnostic
  noted that it had no import smoke test and its edit differs from the gold patch.
- **What would actually improve the dataset, ranked by payoff per unit of work:**

  1. **Collect additional clean trajectories across repositories.** candidate-v23
     added one requests trace to the earlier fastapi-only prefix set. Continue
     broadening repository coverage and confirm patch quality beyond the checkpoint's
     narrow supplied test before adding future traces. Each prefix trains the real
     assistant step (content plus tool call) in its observed conversation history.
  2. **Failure-shape analysis.** Review unresolved returned traces for repeated
     search, late edits and unused verification, but treat these as hypotheses
     about the prompt and tool flow rather than training targets.

  The current fold/mint path validates the trajectory row schema and frozen
  hold-out; preserve these checks when adding another source trace.

Per-task `-> resolved=...` lines extracted from both notebooks' eval outputs, arms run
with the same prompts, tasks, and observational coverage (mean tool calls 17.3 vs 17.2,
mean patch chars 974 vs 935 - dead even):

| metric | arm A (adapter) | arm B (base) |
|---|---|---|
| Mean tool calls / task | 17.3 | 17.2 |
| Mean patch chars / task | 974 | 935 |
| Mean duration / task | 277.5 s | 235.3 s |
| Tasks hitting the ~4.5-min timeout window | 6/10 | 4/10 |
| Total run time (10 tasks, eval only) | ~46 min | ~39 min |

The duration gap is real but not clean evidence the adapter *slows* things: the
biggest single contributor is one task (`fastapi_15280`, 311 s in arm A vs 138 s in
arm B, exits as timeout-with-no-patch in A, turns-budget-exceeded-early in B), and
secondly, `requests_7427` (278 vs 184 s). Remove both and the arms are within ~5%
of each other. At the same time, six of arm A's ten tasks ended at the cap while only
four of arm B's did, and patch size is the same on average - so the weak-draft read is
that arm A spent clock with nothing extra to show for it, while arm B occasionally
finished sooner with the same blank result. That is consistency with a no-op adapter,
not proof of it: per-task latency in this harness is dominated by whether an agent
finds an early exit, which is a strategy artifact, not a model property.

Per-task deltas (tool calls, duration, patch chars), arm A -> arm B:

```
fastapi_15588  20->11 calls, 1713->1026 chars  (A burned its cap, B stopped at 11)
fastapi_15280  311->138 s, timeout to early-exit   (the whole run-time delta)
rich_4070     3090->5374 chars (B writes bigger patches on the same fail)
rich_4077      423 vs 400 chars, both resolve     (adapter had no bearing)
httpx_3672     1067 chars -> 0 chars, both fail   (B tried less, failed the same)
```

Everything else moves within noise. What the secondary metrics rule out: the adapter
does not make the agent cheaper in calls, more concise in patches, or faster per task.
Combined with resolution 1/7 vs 1/7, there is no dimension on which the LoRA earns its
~490 MB and its deployment complexity. The next experiment's zero-arm is the base arm;
an adapter re-earns its place only if a future iteration's retrained LoRA beats arm B
on a batch big enough to clear this example's noise.

## Status update at iteration 10 hidden (0.10): what training has to change

The calibration in [leaderboard_submission.md](leaderboard_submission.md) was
written before the score and says the >0.05 case has to re-derive its training
argument from the hidden rate alone, because the local sample is now known to
be pessimistic. This is that re-derivation, and the spec for the next
submission.

**The number.** Iteration 10 hidden = 0.10, about 6 of ~60 visible tasks. The
scored bundle served the adapter the submission dataset carried (the pruned
820-tensor file), with the iteration-10 prompts and config. Locally the same
bundle read 1/10, trusted 1/7, and the adapter-vs-base A/B read 1/10 vs 1/10 -
so the hidden pipeline resolved about six times the task count the local
sample predicted, while every local read said the adapter did nothing.

**What the hidden rate alone supports.**

- Resolution is real and headroom is large: ~90% of the visible set is
  unresolved behind the same prompts, config and deployment that just
  produced six resolutions. Nothing in the 0.10 says *why* the other ~54
  failed - the hidden pipeline exposes no traces - so the specific targets
  this plan has been naming (pacing, import discipline, one-shot patch shape)
  remain local-trace hypotheses, not hidden evidence.
- The prediction error has a direction: the local sandbox under-resolves, so
  local numbers can no longer serve as go/no-go. The A/B's "1/7 vs 1/7" is
  exactly the read this invalidates; local results stay useful as a floor and
  as per-task failure descriptions.
- The ladder's stage-1 trigger ("a trainable base + one hidden score read")
  is now fully satisfied: the base is the unsloth 4-bit Gemma-4 31B and 0.10
  is the read. Stages 2-5 are *not* unblocked by it: RFT/DPO/GRPO learn from
  your own rollouts and the hidden pipeline exports none, so their gates stay
  the local reward (RFT's formal trigger - one resolved rollout, >= 1/10 -
  was already met by rich_4077, but one trajectory is not a dataset; GRPO
  still parked below the repeatable 2/10).
- The only bundle-side levers are prompts/config and the adapter. Prompts and
  config are held for now, which leaves one controlled experiment: change the
  adapter, keep everything else identical, and the hidden delta against 0.10
  is attributable to the training change alone.

**Why the adapter is the change, and the only one.**

- The current adapter's hidden effect has never been isolated: 0.10 is the
  first hidden number and it already carries the adapter, so a retrained
  adapter submitted against it is the first A/B the hidden pipeline can
  actually score.
- The training side is refreshed and verified: the SFT export re-runs
  byte-identical to `training/data/`, and the v20 trainer with the
  left-truncation fix is attached and byte-verified against Kaggle's latest
  dataset version (see [iteration_log.md](iteration_log.md), 2026-10-11).
- Cost is bounded and known: one nvidiaL4 session using Cell F's single-load
  training path, one adapter in an existing slot (Gate 1 measured the KV cost
  as deployable), one submission.

**What the next submission should change.**

1. `submission/adapters/main_lora/` -> the adapter the 2026-10-11 DDP run
   wrote (trained, and byte-verified in the dataset). This file, nothing else.
2. Held identical on purpose: `prompts/system.md`, `prompts/analyzer.md`,
   `eval_config.yaml`, `configs/`, the package layout, and the `adapter:`
   wiring in `agent.yaml` (the scored iteration-10 bundle was already the
   adapter arm). A prompt edit made before this submission destroys the
   attribution.
3. Training side (not scored, but part of the change): attach the latest
   `gemma4-devagent-sft-data` version - the one created 2026-10-11 04:59 UTC -
   so the session trains on the iteration-10 system prompt with the
   truncated-tail fix active.
4. Read the local numbers first (the standing gate), then spend the one
   submission on the completed run; record the result against 0.10.

**Decision rule for the result.** One visible task is ~0.017 and ~60 visible
tasks carry the score, so a one-or-two-task swing is sampling noise; the
smallest move worth a verdict is about +0.03 (~2 tasks).

- **>= ~0.13 (~8+ tasks)**: the trained adapter moved the hidden score. Keep
  training and scale the data side first (the ranked list above, starting
  with the self-distillation pass); RL stays gated on the local reward.
- **0.083-0.117 (5-7 tasks)**: inconclusive at one submission - not a loss.
  The adapter-by-weights hypothesis is unconfirmed; the next change is the
  dataset/trajectory work, and the self-distillation item is also what RFT
  needs, so it is the next data-side move whatever this delta.
- **< ~0.083**: a regression; check the package and the served revision
  before concluding anything about training - a broken or stale adapter also
  scores low.
- Either way this becomes the new hidden baseline, recorded in
  [leaderboard_submission.md](leaderboard_submission.md) - one submission per
  day, spent only on a completed run.

**Fired 2026-10-13: the top band.** The swap scored **0.13** (ref 57125085,
`COMPLETE`), against iteration 10's 0.10 - a move of ~+2 visible tasks on
~0.017/task, which is the smallest move this rule resolves and the first band's
lower edge. So the reading is "the trained adapter moved the hidden score", at
the smallest margin that counts, and the branch that fired is: **keep training
and scale the data side first** - the ranked list above, starting with the
self-distillation pass - with RL still gated on the local reward.

What is now settled, and what is not:

- Settled: the adapter is a real hidden lever (0.10 -> 0.13 with prompts,
  config, layout and wiring held identical), so the training side deserves the
  next GPU days; and the local read cannot see it (the swap run read 1/10,
  trusted 1/7, the same as iteration 10). Local stays a floor and a per-task
  failure description, never a go/no-go.
- Not settled: whether *more* data helps. The swap changed provenance and shape
  together (pruned rank-16 -> trained rank-8 q/v), so this is "trained beats
  pruned", not a dose-response; the data-scale bet still has to earn its own
  hidden read.
- The 1/day limit and the pending-submission limit both stand, so the next
  submission goes in only after the next adapter is trained, byte-verified in a
  published dataset version and fingerprinted by Cell R in its own run.

### Stage 1 has run: the adapter exists (2026-10-11)

The bullet above is an artifact now, not a plan. The DDP session trained the
rank-8 q/v adapter on the regenerated 102-example set, Cell Q read it `REAL`
(110/110 non-zero lora_B), and the file the run wrote is the one in
`submission/adapters/main_lora/` and in the Kaggle dataset - byte-verified,
sha256 `b2e2f270...` (see [iteration_log.md](iteration_log.md)). v20's recipe
guard behaved too: the rank-16 `checkpoint-13` that killed the v19 session comes
back as a `stale_checkpoints/` directory instead of a shape mismatch.

What that changes here, and what it does not:

- **The next-submission spec is satisfiable today** - the adapter changes and
  nothing else does, with the dataset already holding the bytes, so no publish
  step stands between the run and the submission.
- **What is still unmeasured is behaviour.** Nothing yet shows the retrained
  adapter resolves more tasks: the local A/B could not see the *previous*
  adapter's effect at all (1/10 vs 1/10), and the hold-out A/B in a serving
  session - the gate this plan names - has not been run for this one either. The
  training is an input to the hidden comparison, not a result on its own; the
  submission and the decision rule below are how it gets read.
- **The data side keeps its priority.** `rich_4077`'s real 17-call trajectory is
  still the highest-value missing example, and RFT's prerequisite is still a
  local reward that resolves more than one of ten.

## 2026-11-14 - loop-v1: the corpus has to demonstrate the loop, because the prompt alone does not

The v37 run resolved 3/10 and the traces say why: 5 of 10 tasks never ran a test
at all, 2 wrote their own test file, and 1 (`rich_3934`) ran the graded test,
watched it fail, and shipped a 296-byte patch anyway. The prompt states the loop
in two places and it fires in three tasks. Meanwhile the corpus that trains the
adapter said the opposite - every row was one assistant turn holding 18
`write_file`/`edit_file` calls plus `submit_patch`, with no test run, no read and
no rerun. A corpus that carries the loss outvotes a prompt that carries none.

Two defects were provable before training anything:

- the system turn was 16,692 characters, from 2026-10-26, and the budget in the
  user turn read **4.5 minutes / 20 tool calls / 24 turns** while the scored
  config says 5.5 / 28 / 80. A model trained on that learns to pace itself to a
  budget the harness no longer gives it.
- the target taught "patch blind".

`training/refresh_sft_corpus.py` rewrote the system turn to the live
`system.md` (9,837 B, `90747161d292`) and the budget strings in all 205 rows,
and re-pinned `HARNESS_SYSTEM_SHA256` in `export_sft.py` to the new digest.
`training/build_loop_sft.py` then built **loop-v1**: from each gold task's
`test_patch` (the graded test file and its added source, both real) it emits five
turns - run the graded test, read it, apply the gold patch, rerun, submit - one
example per turn because `build_sequence` puts the loss on the final assistant
turn only. Observation JSON is copied from the v37 traces (`read_file` ->
`{status, filepath, content}`, `run_command` -> `{status, stdout, stderr,
exit_code}`, `submit_patch` -> `{status, patch_size, files_changed}`); the
observation bodies are synthesized and marked `synthetic_observations`, and they
are never part of the loss.

Published as `gemma4-devagent-sft-data` v8 (2026-11-14 06:31 UTC): `sft_train.jsonl`
is loop-v1, **525 rows over 105 tasks** (76 tasks have no test patch and were
skipped), `sft_gold_train.jsonl` keeps the old single-turn corpus for the A/B,
`sft_holdout.jsonl` is unchanged. `tests/test_loop_corpus.py` pins the shape (27
checks: five turns, opens with the graded test, answers every call id, live
prompt, 28 calls, target last).

One assumption is load-bearing and unverified until the first training run: tool
results arrive as `role: "tool"` with the matching `tool_call_id` (the assistant
turns already use OpenAI-shaped `tool_calls`). If `build_rows` raises on the
corpus, rebuild with `--observation-role user` and re-publish - that is a
one-command fix, not a redesign.

Decision rule for the adapter this produces, written before the score exists:
**>= 0.17** the loop corpus paid and the adapter arm returns; **0.13-0.15** it
ties base and the arm stays out; **<= 0.12** the adapter is dropped for good and
the remaining work is the prompt plus the class write-up. No adapter has ever
scored above 0.15, so anything under 0.17 is the null result our own history
predicts.

## 2026-11-14 - loop-v1 trained: 525 rows, 0 skipped, adapter REAL

Cell F on the loop corpus: `sft_train.jsonl -> 525 examples`, seq stepped down
to **512 with 0 skipped** - which also settles the open question from the last
entry: the multi-turn `role: "tool"` rows render through the served
`chat_template.jinja` (sha `94899c0f...`, the competition checkpoint's), so that
assumption held and no user-role rebuild is needed.

Training: r=8 alpha=16 q/v, 10,956,800 trainable; 66 steps/epoch x 4 = **264
steps**, 8,030 s (2 h 14 m), batch 1 accum 8. Loss fell 4.34 at step 1 to
0.02-0.30 over the last 30 steps - low enough to be memorisation as much as
learning, which is what the eval has to answer.

The installed adapter verifies REAL, not the zeroed kind: 110 `lora_B` tensors,
6,225,920 values, 41.8 MiB, sha256 `ad026bf4c9e131b13ac0ee54225888d8b50eabe8cc155fd19a1e1fcbb897305b`,
values 0.0067-0.0144 across layers.8-56, every language-model tensor non-zero.

One reporting trap for the record: Cell Q as written defaults to the competition
sample adapter under `/kaggle/input/competitions/.../sample_submission/` and
prints **VERDICT: NO-OP** there (2 tensors, r=4, all zero) - that is the
sample, not the trained file. Cell F's own `[6/6]` check is the one that read
the fresh adapter.

## 2026-11-15 - the loop-v1 adapter fails: the rule's low band fired

Eval `v37-loop1`: **1/10 resolved** (base: 3/10 on the same tasks), 36.6 s per
call, 5 timeouts, 7 empty patches, 84 malformed tool calls, and repeat storms of
`submit_patch` (76x, 61x, 44x). The adapter is real - Cell R verified 220 tensors
and the pinned sha before vLLM started - it is simply the wrong policy.

The cause is in the corpus design, and it is worth writing down so a future run
does not repeat it: one in five targets was `submit_patch`, four epochs at
lr 2e-4 took the loss to 0.02, and the model collapsed onto the most reinforced
action. A trajectory corpus needs each action to appear once per trajectory, and
needs an epoch count that leaves loss above the memorisation floor.

Decision rule, written 2026-11-14: **<= 0.12 -> drop the adapter for good**. It
fired. The adapter arm is closed; the remaining work is the base-arm prompt, the
v37 submission, and the class write-up, which now has a clean negative result
with a mechanism rather than a shrug.

## loop-v2: what the first adapter run taught, and the corpus it bought

loop-v1 trained 525 rows (105 tasks x 5 turns) for 4 epochs and landed at loss
0.02; the adapter then ran at 36.6 s/call with five timeouts, seven empty
patches, 84 malformed calls and `submit_patch` repeated 76x, 61x and 44x on
three tasks. Three things were wrong, and v2 fixes each of them where it is
cheapest - in the data and the recipe:

| loop-v1 | loop-v2 | why |
|---|---|---|
| 5 turns, the last one `submit_patch` | 4 turns, no submit target | 20% of targets were "submit"; that share is what the storms repeat |
| 4 epochs, loss 0.02 | 1 epoch | memorisation, not policy |
| LR 2e-4 | LR 8e-5 | a single epoch at 2e-4 on 420 rows is a much larger step than v1's average |

The corpus is 420 rows over 105 tasks, template `loop-v2`, system turn = the
live 9,837 B prompt at the 34-call budget (`470b8791`), so the policy sees the
budget it will be scored under. The four turns are exactly the behaviour the
v37 traces lack: run the graded test, read it, edit, run it again. One epoch is
about 2,000 s against v1's 8,030 s, so a negative result costs a fifth of the
GPU time.
