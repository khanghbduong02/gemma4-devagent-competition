# Submitting iteration 10 to the real leaderboard once

**Status: not submitted, and iteration 10 has not been run locally either** - the
table below is still blank. Nothing here is a result.

Goal: spend the one-per-day submission on the iteration-10 bundle, then compare
the hidden score with the local run (iterations 5-9: 0/10, trusted subset 0/7
at iteration 8). The comparison tells us how much the local harness understates
progress before any GPU time goes into training.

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

- [ ] `submission/` is the iteration-10 tree: `prompts/system.md` has the
      `## Pace: spend the clock like this` block with "20 tool calls" and "by
      call 4", and `eval_config.yaml` has `max_tool_calls: 20` / `max_turns: 24`
      (cell 5 asserts all four).
- [ ] The Kaggle dataset `bokhangnghunh/gemma4-devagent-submission` is updated
      to that tree. The last uploaded version is iteration 9's, so run:
      ```
      kaggle datasets version -p submission --dir-mode zip -m "Iteration 10: call cap 20 so budget_warning fires at call 10, edit by call 4"
      ```
      (`eval_config.yaml` and `prompts/system.md` both changed this iteration,
      so the version update is required, not optional: cell 5 fails against the
      old mount.)
- [ ] `adapters/main_lora/adapter_model.safetensors` in that dataset is the
      **pruned** file: 820 tensors, 489,840,816 B, sha256
      `96f8001c4b46e02acadcf0fa91de34b4b43ea43050d7c0d93ce71968fb72e7ab`.
      The unpruned 1198-tensor file makes vLLM 0.19.1 abort the server with
      `ValueError: While loading ... expected target modules in {...} but
      received ['vision_tower...linear', ...]`, i.e. the scored run dies about
      four minutes into model loading. Regenerate with
      `python scripts/prune_adapter.py submission/adapters/main_lora` (it refuses
      to drop a `lora_B` that is not exactly zero), then run the version command
      above.
- [ ] The session opens by running **Cell R** (`notebooks/cells/bundle_setup.py`,
      paste-doc section in `notebooks/CELLS_TO_PASTE.md`) instead of the hand-copied
      prune cell: it finds the bundle under `/kaggle/input`, rebuilds
      `/kaggle/working/submission` from it, prints what it found, and only then
      touches the adapter. Its `ARM = 'adapter'` line is what makes this the scored
      arm; `ARM = 'base'` removes the adapter instead, for the base arm of the A/B.
      The working copy does not survive a session, so this runs first, every time -
      running the prune cell alone dies on `FileNotFoundError` and points at the
      adapter rather than at the empty folder that is the real cause, so the
      standalone prune cell is obsolete - delete it, and keep Cell R only.
- [ ] Notebook cells re-pasted from the repo: cell 11 (`## 4. Start vLLM
      Server`, the declared-model fallback), cell 5 (`verify_prompts.py`),
      cell 14 (`eval_phase1.py`), cell 18 (`diagnose_traces.py`). Cell 14
      includes the src-layout sandbox fix; cell 11 no longer imports
      `swegemma.models.discovery` unconditionally, because a session on
      2026-10-09 raised `ModuleNotFoundError` for it while `adk_submission` and
      `swegemma.config` imported fine - if missing, the cell reads the declared
      model out of `agent.yaml` instead.
- [ ] Read the `swegemma` version Cell A prints before starting the server. The
      2026-10-07 session had `swegemma 0.2.7`; a different number is the signal
      that the wheelhouse build changed and the cell is running a newer or older
      harness than the one the run was calibrated against. The 2026-10-09
      session confirmed the server cell itself no longer cares: it printed the
      fallback notice and started the server exactly like arm A did
      (`vLLM server started on http://127.0.0.1:8000/v1 (tp=4)`). The version
      still decides whether the harness is trustworthy for the eval cell.
- [ ] One Kaggle session with the competition data, the wheelhouse dataset and
      the Gemma model instance attached, `nvidiaL4` accelerator.
- [ ] This is the only submission planned for the day (limit is 1/day; do not
      spend it while the iteration is still changing).

## Steps

1. Update the dataset (command above), once, if needed.
2. Open `notebooks/gemma-4-developer-agent-khang-duong.ipynb` on Kaggle and
   re-paste cells 5, 14 and 18.
3. Run all cells. Expected landmarks:
   - cell 5: `OK: iteration-10 prompts and configs are in place`;
   - cell 14: `[src-fix] PATCHED ...` (or an explicit reason why not), then the
     ten tasks (~50-90 minutes) and the trusted-subset line;
   - cell 16: `Created /kaggle/working/submission.zip` with a small size
     (prompt/config only, no adapter weights);
   - cell 18: per-task table, `[src-fix report]`, `[prompt capture]`.
4. Sanity-check the package: `python scripts/package_submission.py` locally
   validates root config, extensions and the 3 GiB limit - but it is created
   from the dataset, so the cell 5 assertions are the real content check.
5. Save Version (a completed run), then on the competition page open
   Submissions -> Submit Prediction and pick this notebook version. (The
   public discussion thread describes this exact path; the UI wording may
   differ slightly.)
6. Submit once and wait. Scoring runs the hosts' pipeline, not the notebook;
   the leaderboard will show the resolution rate over the visible subset.

## Calibration: write the interpretation down before the score arrives

Fill this table when the score appears:

| Run | Sample | Resolved | Notes |
|---|---|---|---|
| iteration 10 local | 10 public | ___/10, trusted ___/7 | src-fix PATCHED? first-edit call? |
| iteration 10 hidden | ~60 visible / ~120 | score ___ (tasks = score / 0.017) | vs iteration-9 local 0/10 |

Rules of thumb:

- **Hidden 0.00**: the local 0/10 is predictive. The next gain must come from
  prompt/tool changes or training, not from the assumption that the local
  harness is lying.
- **Hidden 0.017-0.05 (1-3 visible tasks)**: the local harness understates a
  little. The sample's unlearnable-string tasks (15588's exact message,
  15280's April Fool's string, 15661's seven-name interface) and the src-layout
  confounds are a real part of that gap; after the src-fix lands locally the
  two numbers should converge on the same story.
- **Hidden > 0.05**: the local harness understates materially. Expand the
  local sample (or trust the hidden number for decisions), and do **not** use
  the local 0/N as the GRPO signal gate.
- Hidden score per visible task is 0.017, so compare rates, not counts:
  a 0.05 hidden rate is ~3 of 60 visible tasks, and roughly twice that many
  across the full split.

## After the submission

- Record in [iteration_log.md](iteration_log.md): date, score, the local
  numbers from the same notebook version, and whether `[src-fix] PATCHED`
  appeared.
- Do not spend a second submission until a local change moved the trusted
  subset, or the src-fix changed the source of the local number.
- If the score is above zero, the hidden grading has demonstrated resolution;
  that is also the signal that makes a reward signal (RFT/GRPO) worth
  collecting at all.
