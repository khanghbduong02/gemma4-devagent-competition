# Submitting iteration 10 to the real leaderboard once

**Status: dataset version created (2026-10-10) and verified; iteration 10 HAS
been run locally - 1/10, trusted 1/7 (see [iteration_log.md](iteration_log.md)).
The hidden submission is spent and scored: **0.10**, reported 2026-10-11,
which fires the >0.05 branch of the calibration below - the hidden pipeline is
materially easier than the local sandbox.**

Goal: spend the one-per-day submission on the iteration-10 bundle, then compare
the hidden score with the local run. The local result is now known; the
comparison tells us how much the hidden pipeline over- or under-scores the
same bundle before another training iteration is worth a GPU day.

## What the two numbers are

- **Local (our notebook)**: 10 public tasks from `tasks.jsonl`, run one after
  another with the subprocess sandbox on the Kaggle session itself. Small and
  deliberately hard: 5 "always include" dev tasks plus a round-robin fill.
  This is a development approximation - the sandbox, the wheelhouse and the
  snapshot handling all differ from the scored pipeline in small ways.
- **Hidden (leaderboard)**: the competition runs `submission.zip` against
  ~120 private-repo tasks. The public leaderboard score covers roughly 60 of
  them (1 resolved task is about 0.017). Hidden grading is the hosts' pipeline,
  where the environment gaps we see locally (released wheels shadowing
  src-layout repos, missing `inline_snapshot`/`httpbin`) are not present.

So the hidden rate is the only ground truth. The local number exists to make
one submission at the right moment, not to be the score.

## Preconditions checklist

- [x] `submission/` is the iteration-10 tree: `prompts/system.md` has the
      `## Pace: spend the clock like this` block with "20 tool calls" and "by
      call 4", and `eval_config.yaml` has `max_tool_calls: 20` / `max_turns: 24`
      (cell 5 asserts all four).
- [x] The Kaggle dataset `bokhangnghunh/gemma4-devagent-submission` is updated
      to that tree. Version created 2026-10-10 05:39 UTC (905,398,807 bytes,
      status `ready`) and downloaded back from Kaggle to verify the contents:
      `adapters/main_lora/adapter_model.safetensors` 489,840,816 bytes,
      sha256 `96f8001c4b46e02a...`, 820 tensors, 0 vision-tower keys;
      `agent.yaml` has `adapter: main_lora` enabled; `eval_config.yaml` shows
      `timeout_seconds: 120`, `max_time_minutes: 4.5`, `max_turns: 24`,
      `max_tool_calls: 20`. Nothing to run - this version is the one the
      eval session mounts.
- [x] `adapters/main_lora/adapter_model.safetensors` in that dataset is the
      **pruned** file: 820 tensors, 489,840,816 B, sha256
      `96f8001c4b46e02acadcf0fa91de34b4b43ea43050d7c0d93ce71968fb72e7ab`
      (verified, see above). This is what Cell R asserted again inside the
      adapter-run session before the vLLM server started.
- [x] The session opens by running **Cell R** (`notebooks/cells/bundle_setup.py`)
      with `ARM = 'adapter'`. In the 2026-10-10 adapter run it found the
      dataset mount (`datasets/bokhangnghunh/gemma4-devagent-submission`), built
      the working copy, and printed `already pruned - nothing to do`, so the
      scored adapter is what vLLM served.
- [x] Notebook cells re-pasted from the repo: cell 11 (`## 4. Start vLLM
      Server`, declared-model fallback), cell 5 (`verify_prompts.py`), cell 14
      (`eval_phase1.py`), cell 18 (`diagnose_traces.py`). Cell 11 no longer
      imports `swegemma.models.discovery` unconditionally - a session on
      2026-10-09 raised `ModuleNotFoundError` for it while `adk_submission` and
      `swegemma.config` imported fine, so if missing, the cell reads the
      declared model out of `agent.yaml` instead. This did NOT recur in the
      adapter/run session (a fresh version of the wheel was attached).
- [x] Read the `swegemma` version Cell A prints before starting the server. The
      adapter-run session served without an unexpected alias (the server came
      up; the fallback branch did not fire). Whether the *eval cell* can be
      read as calibration depends on this version line - record it in the log.
- [x] One Kaggle session with the competition data, the wheelhouse dataset and
      the Gemma model instance attached, `nvidiaL4` accelerator.
- [x] This is the only submission planned for the day (limit is 1/day; ~~do not
      spend it while the iteration is still changing~~ it is spent on this
      exact bundle).

## Steps

1. ~~Update the dataset~~ done (2026-10-10).
2. Open `notebooks/gemma-4-developer-agent-khang-duong-adapter.ipynb` on Kaggle
   (the version with the iter10 outputs baked in) - Cell R `ARM='adapter'` ran
   there; the eval cell ended with `Resolved 1/10 (... iter10)`,
   `Locally trustworthy subset (7 tasks, wheels/snapshot confounds excluded):
   resolved 1/7`, and cell 16 wrote `Created /kaggle/working/submission.zip`.
3. Save Version (a completed run), then on the competition page open
   Submissions -> Submit Prediction and pick this notebook version. (The
   public discussion thread describes this exact path; the UI wording may
   differ slightly.)
4. Submit once and wait. Scoring runs the hosts' pipeline, not the notebook;
   the leaderboard will show the resolution rate over the visible subset.

## Calibration: write the interpretation down before the score arrives

Fill this row when the score appears:

| Run | Sample | Resolved | Notes |
|---|---|---|---|
| iteration 10 local | 10 public | **1/10, trusted 1/7** | rich_4077 resolved in 124 s; src-fix NOT applied; 8/10 clock timeouts at 17.5 s/call |
| iteration 10 hidden | ~60 visible / ~120 | **0.10** = ~6 visible tasks (score / 0.017), ~12 of ~120 if the rate holds | vs iteration-10 local 1/10; fired the >0.05 branch - hidden pipeline materially easier, local sample now a pessimistic floor |

Rules of thumb, updated now that the local number is real:

- **Hidden 0.00**: the local 1/10 is predictive; the bundle does not resolve
  outside the rich/httpbin shapes. The next GPU day goes to SFT data
  regeneration + the DDP training run, not to prompt edits.
- **Hidden 0.017-0.05 (1-3 visible tasks)**: matches the local rate
  (1/10 = 0.1 locally, 1/60 = 0.017 hidden). The adapter is roughly neutral
  and the pace prompt bought only one task. Decision rule from
  [iteration_log.md](iteration_log.md): move to training, not more prompt work.
- **Hidden > 0.05**: the hidden pipeline is materially easier than the local
  sandbox (likely: no wheel shadowing, `inline_snapshot`/`httpbin` present).
  Treat the local sample as pessimistic for future decisions and re-derive
  the "what would training change" argument from the hidden rate alone.
- Hidden score per visible task is 0.017, so compare rates, not counts:
  a 0.05 hidden rate is ~3 of 60 visible tasks, and roughly twice that many
  across the full split.

Filled 2026-10-11: the score came back **0.10**, so the >0.05 case is the one
that fired - the hidden pipeline is materially easier than the local sandbox.
The local 1/10 is now a pessimistic floor rather than a rate estimate, and the
training argument has been re-derived from the hidden rate - see
[training_plan.md](training_plan.md), "Status update at iteration 10 hidden
(0.10)", for the next submission's spec and its decision rule.

## After the submission

- Record in [iteration_log.md](iteration_log.md): date, score, the local
  numbers from the same notebook version (already there), and whether
  `[src-fix] PATCHED` appeared (it did not - wheel confounds explain part of
  the local rate on all three requests/httpx tasks). (Recorded 2026-10-11:
  hidden 0.10, ~6 visible tasks.)
- Do not spend a second submission until a local change moves the trusted
  subset, or the src-fix changes the source of the local number.
- If the score is above zero, the hidden grading has demonstrated resolution;
  that is also the signal that makes a reward signal (RFT/GRPO) worth
  collecting at all.
- If the score is exactly zero, the conclusion of the calibration table
  becomes: the adapter is not a measurable lever at this budget; the next
  step is the SFT set regeneration + DDP training run on L4x4, and the
  one-per-day submission resumes only once that checkpoint lands.
