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
