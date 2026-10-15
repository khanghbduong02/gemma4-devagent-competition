# Adapter plan — person 2 (training owner)

**Branch:** `lora-sft-dataset-adapters`. **Baseline:** 0.13 (ref 57125085,
trained 220-tensor rank-8 q/v, sha256 `b2e2f270…`). **Dataset in tree:**
`iter11-sft-v2`, 102 train / 24 hold-out / 3 skipped (oversize).

## 1. What changed on this branch (ready to use)

`training/mint_trajectory.py` — converts a resolved ATIF-v1.7 trace into
per-step prefix SFT examples (`example k = [system, user, asst_1,
user(obs_1), …, asst_k]`). Design points:

- **Trainer unchanged.** Each prefix example trains exactly one assistant
  decision, which is what `build_sequence()` already masks for.
- **No `tool` role.** Observations are `user` turns (`Tool <name>
  returned:…`, capped at 2000 chars), so the Gemma 4 chat template renders
  them with no change.
- **Hold-out guard.** Refuses any trace whose id is in
  `training/holdout_tasks.json` — verified: `rich_4077` skips, a synthetic
  train id mints 20 examples ending in `submit_patch`.
- Only resolved traces mint (last tool turn must be `submit_patch`).

What it does NOT do yet: nothing is minted into `training/data/` — there is
no resolved **training-pile** trace on disk. All ten swap traces are
hold-out tasks. Minting any of them for training would break the
practice-pile rule.

## 2. The one data move that matters (in order)

1. **Mint real trajectories from the training pile (the whole game).**
   Run the current served helper over training-pile tasks only, keep traces
   that resolve (exit_code=0 + gold-test grade), mint with §1, append to the
   train set. Even 3–5 resolved traces ≈ 40–80 prefix examples that teach
   grep→read→edit→verify→submit pacing — the shape 0/102 current examples
   have. Weaker-arm trick applies: sample N completions per task, keep
   resolvers (cheap), STaR-restart on near-misses only if the batch is tiny.
2. **Chunk the 3 skipped giants back in.** `fastapi_14609` (103k),
   `fastapi_15745` (63k), `rich_3930` (308k) are excluded by
   `--max-patch-chars 40000`. Emit first-hunk-only (or first-file-only)
   partial targets as curriculum examples rather than leaving the three
   largest tasks at zero coverage. Small script, no GPU needed.
3. **Re-export with a template bump** (`iter12-sft-v3`): gold-patch set +
   minted prefix rows + chunked giants. Manifest records all three sources
   and counts. Re-run byte-compare against `training/data/` before publish.
4. **Publish dataset version** (`kaggle datasets version -p training\data
   --dir-mode zip`, backslash path, quoted), wait for `ready`, download and
   sha256-compare bytes (not sizes). Tell the serving session to attach the
   new version — Kaggle pins versions.

## 3. Recipe (frozen for the next A/B — change data OR recipe, never both)

Next submission is a **data A/B**: recipe frozen at served values
(`r=8, alpha=16, targets=q_proj+v_proj`, lr 2e-4, 1 epoch, batch 1 × 8
accum, max-seq-len ladder as-is). After it scores, the recipe sweep is one
change at a time: rank (8→16) → targets (+k/o/gate/up) → epochs (1→2) →
sequence budget. Each needs its own hidden read; local 10-task runs cannot
resolve them (both shipped adapters read 1/10 locally while hidden moved
0.10→0.13).

## 4. Runbook for training day (L4 session)

1. Attach (pinned): competition, wheelhouse, **latest**
   `gemma4-devagent-sft-data`, base-model dataset, `gemma4-devagent-submission`.
2. Cell D: print `SCRIPT_REVISION` (expect `v20-recipe-check`), dataset
   sha256/size, `N prompt-left-truncated` count.
3. Train (DDP cell; single-GPU Cell F fallback). Expect ~1–2 h for ~150–180
   examples.
4. Cell Q must read `REAL` (all `lora_B` non-zero); Cell R fingerprint must
   be `220 tensors / r=8` (or the new count if chunks added) — record full
   sha256. Any `stale_checkpoints/` move is the recipe guard working; do not
   bypass it.
5. Byte-verify the adapter into the submission dataset before leaving the
   session; power off when done. Never train and score in one session.

## 5. Verification before the submission is spent

Standing gate (Harness owner tooling, Measurement owner runs it): notebook
imports, four `metadata.kaggle.dataSources` present, Cell R fingerprint ==
the trained file, `agent.yaml` wiring unchanged, prompts/config untouched
(this A/B holds them). Then spend the one daily submission; record ref +
`submission-limits`; read against the rule in `docs/training_plan.md`
(≥~0.16 keep scaling data, 0.11–0.15 inconclusive, <~0.11 suspect the
bundle first).

## 6. What NOT to do

- Never mint the 10 swap traces for training (all hold-out). The guard
  enforces this; `--allow-holdout` output is marked `split=holdout` and is
  for inspection only.
- Never change prompts/config in the same submission as the adapter.
- Never gate on the local 10-task number — it is a floor (proves the bundle
  runs), the hidden delta is the measurement.
- `tool_lora/` stays empty: no consumer, single `adapter:` field, unverified
  dual-adapter serving. GRPO stays parked until the local reward repeats ≥2/10.
