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

### Stage 1 recipe (written, not yet run)

`training/train_lora_sft.py` is the stage-1 script. It trains a rank-16 LoRA on
the assistant turn of `sft_train.jsonl` (loss masked to the tool calls, prompt
as context) and writes `final_adapter/adapter_model.safetensors` +
`adapter_config.json`, which is exactly what `submission/adapters/main_lora/`
wants.

- **Train base.** `unsloth/gemma-4-31B-it-unsloth-bnb-4bit` (default, about
  17-18 GB, QLoRA-ready) or `google/gemma-4-31B-it` (62 GB, BF16). Either has
  the same layer names and dimensions as the served W4A16 checkpoint, which is
  what makes the adapter loadable at inference. A smaller Gemma (E2B/E4B/12B)
  can be trained on 16 GB VRAM but its adapter shapes do not match the 31B base,
  so it is a learning exercise, not a shippable artifact.
- **Hardware.** 31B QLoRA needs about 22 GB VRAM: one Kaggle L4 (24 GB, this
  competition's accelerator) fits; an RTX 5070 Ti (16 GB) does not. The local
  card is enough only for E2B/E4B/12B experimentation.
- **Target modules (verified against the served checkpoint).** The seven
  projections the recipe names - `q_proj`, `k_proj`, `v_proj`, `o_proj`,
  `gate_proj`, `up_proj`, `down_proj` - all exist in the shipped W4A16
  checkpoint, under `model.language_model.layers.N.{self_attn,mlp}.<name>`.
  One asymmetry is worth knowing: the text tower has 60 layers, of which 50 are
  `sliding_attention` and 10 are `full_attention`, and only the 50 sliding
  layers carry a `v_proj` - the ten full-attention layers (5, 11, 17, ..., 59)
  have their own `q_proj`/`k_proj`/`o_proj` but no `v_proj` (the value
  projection is shared). PEFT skips modules it cannot find, so listing
  `v_proj` is harmless but leaves those ten layers adapted on `q/k/o` only.
  The stored tensors are compressed-tensors packed (`weight_shape` +
  `weight_packed` + `weight_scale`), which is why this checkpoint cannot be the
  QLoRA base.
- **Checkpoint and resume.** `--save-steps` writes `checkpoint-*` under
  `--out-dir` (use `/kaggle/working/...`, which persists as notebook output);
  `--resume` continues from the newest one in a later session. Session and
  quota limits on Kaggle are about 9-12 h per session and 30 h per week, so this
  matters if the run is ever made longer than the 102-example set.
- **Unverified.** No torch on the dev machine, so the script is syntax-checked
  and its masking logic is unit-checked against a stub tokenizer only. The one
  genuinely open question is the harness's `gemma4` spelling of an assistant
  tool call; `--tools-json` takes the real schema once a trace log shows it.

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

**2. Hugging Face token.** `unsloth/gemma-4-31B-it-unsloth-bnb-4bit` is gated.
Accept the licence on huggingface.co with the same account, create a read token,
and save it as the Kaggle notebook secret `HF_TOKEN` (Add-ons -> Secrets), then
toggle it on for this notebook. Without it the download returns 401.

**3. Attach both datasets** to the training notebook (Add Input -> Datasets ->
yours): `gemma4-devagent-sft-data` for the examples and
`gemma4-devagent-submission` for the bundle Cell F installs into. Cell F
searches all of `/kaggle/input` for `sft_train.jsonl`, so the mount path does
not matter.

**4. Run it in the dedicated training notebook.** Import
`notebooks/gemma4-developer-agent-lora-sft.ipynb` to Kaggle (File -> Import Notebook) and run it
there. That notebook is a markdown header, a prelude, and Cell F
(`notebooks/cells/train_lora_sft.py`, described under "Cell F - Train the LoRA
adapter" in `notebooks/CELLS_TO_PASTE.md`). Accelerator: `nvidiaL4`.

Keeping training out of the scored notebook is the point. `pip install unsloth`
can move torch/transformers off the versions the competition wheelhouse pinned,
so the two must not share a *session*; and a training cell sitting in the eval
notebook would also fire on every Save Version. Cell F at the bottom of the
existing notebook still works if you would rather keep one file, but it must
still be run in its own session.

The prelude covers the one thing the scored notebook gets for free: a fresh
session has no `/kaggle/working/submission`, and Cell F's install stage copies
the adapter into `<AGENT_DIR>/adapters/main_lora/`. So the prelude rebuilds that
tree from the mounted `gemma4-devagent-submission` Dataset, then checks the
commented `# adapter: main_lora` line is actually there for Cell F to enable -
failing in seconds beats failing after a multi-hour run.

**5. Smoke-test the plumbing first.** Set `LIMIT = 8`, run, and confirm the
`[4/6]` line reports 8 sequences built and the closing no-op check prints
`NONZERO` for at least one `lora_B` tensor. Then delete
`/kaggle/working/lora_out` and set `LIMIT = 0` for the real run - a fresh output
directory avoids resuming a step schedule that was computed for 8 examples.

**6. Read the `[4/6]` line, not just the loss.** Measured over the exported set:
the renderings run p50 ~6.1k / p90 ~8.6k / max ~16.6k tokens (chars/4 across
system + user + assistant; prompt-only p50 ~5.4k, max ~10.3k). `MAX_SEQ_LEN =
8192` costs 1-2 examples to `skipped` (the prompt alone no longer fits) and
partially truncates the tail of a further **12-23 of 102**, depending on the real
chars/token ratio (20 at ~3.6). The tail is the assistant turn - exactly the part
the loss is computed on - so a truncated example still trains on a partial patch. The first run is still worth doing at 8192 (it teaches
format and tool usage), but if `skipped` is large, raise `MAX_SEQ_LEN` to 12288
or pre-trim the reconstructed user prompt rather than the assistant turn.

**7. Resume across sessions - a correction to the Cell F notes.**
`/kaggle/working` persists for the life of the session; a *new* session starts
with an empty one. To continue from a checkpoint: Save Version before the
session dies (that turns the working directory into the version's output), then
in the next session add that version's output as an input and copy
`/kaggle/input/<slug>/lora_out` to `/kaggle/working/lora_out` before running
Cell F, because `OUT_DIR` is hard-coded to `/kaggle/working/lora_out`. For 102
examples one session should be enough.

**8. Install and ship.** `install_adapter` writes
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
0.19.1 in the competition image may silently ignore adapters, which is why step 8
checks behaviour instead of trusting the load.

## First real run (2x T4): what broke, and the fix

The first Kaggle run of Cell F died before training, on two independent problems.

**1. Accelerator.** The session came up on `2x Tesla T4` (14.6 GiB, compute 7.5,
no bf16) instead of `nvidiaL4`. Unsloth said so in its own banner -
`Bfloat16 = FALSE`, then `Using float32 precision for gemma4 won't work! Using
float32` - and sharded the 17.3 GiB of weights across two cards at float32. Cell
F's `ensure_gpu()` now hard-exits with that reason, so the mistake costs seconds
instead of a 20-minute download.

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
still covers exactly the prompt with the assistant turn as the only loss target.

Two things the same run exposed that this fix does NOT address: `LIMIT = 8` was a
smoke value, so the real run needs `LIMIT = 0`; and at `MAX_SEQ_LEN = 8192` the
prompt alone is about two thirds of the window, so a large share of the assistant
turn - the only part carrying loss - is truncated. Raising `MAX_SEQ_LEN` costs
activation memory, so the cheaper move is to keep the assistant turn whole and
left-truncate the prompt instead.

## Offline L4 sessions: stage the base model and the wheels

The competition's code requirements say, in as many words:

> Restricted Use - L4s are only available for notebooks attached to this
> competition.
> No Internet - All L4 sessions must have internet disabled.

L4x4 is the only bf16 accelerator on offer, so **the session that trains has no
network**, and two things in Cell F assumed one: `pip install unsloth` (PyPI) and
`FastModel.from_pretrained('unsloth/gemma-4-31B-it-unsloth-bnb-4bit')` (the
Hugging Face hub). The competition's own wheelhouse under `/kaggle/input` cannot
help - it is the solver sandbox's runtime (Starlette, pydantic, httpx, pytest),
with no torch, no unsloth and no bitsandbytes.

Stage both in a throwaway session that is **not** attached to the competition
(Internet ON, CPU is enough, no GPU quota spent):

    !pip download -q unsloth -d /kaggle/working/wheelhouse
    import os
    from kaggle_secrets import UserSecretsClient
    from huggingface_hub import snapshot_download
    os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')
    snapshot_download('unsloth/gemma-4-31B-it-unsloth-bnb-4bit',
                      local_dir='/kaggle/working/model')

The `UserSecretsClient` line is not optional: a Kaggle secret is not an
environment variable, and Gemma is gated, so `snapshot_download` needs the token
handed to it explicitly or it 401s. Run this on **CPU only** - it is pure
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
`[1/6]`. The base is ~17.4 GiB against a 20 GB notebook-output cap, so give the
model a session of its own if saving the version complains.

If `pip install --no-index` fails with "No matching distribution found", the
wheelhouse is missing a dependency: rebuild it in an Internet session running the
same image, because the wheel tags are per-Python-version.
