# Submitting the trained adapter to the real leaderboard

**Latest score (recorded 2026-11-22): ref `58648772`, `COMPLETE`, public 0.17**
for the v41 bundle - the v30 8,444-byte text at 28 calls, base arm,
`temperature: 0.4`. It is row 7's number to the decimal, so the sampler moved
nothing: 0.2 and 0.4 both score 0.17 on these bytes. That is the pre-registered
0.16-0.19 band, and its action is prompt size - the only monotone column in the
table. Cell R still defaults to `ARM = 'base'`: nine adapter submissions have
never beaten base; see [score_history.md](score_history.md).

**Submitted 2026-11-22 15:55Z, pending - v42, row 19, ref `58729477`.** Its
session had already run clean: **2 h 14 m**, 21 cells, 125 outputs, Cell A
printing `system.md: 6816 B sha256 7aa9d164` and `OK: v42 ... base arm`. One
knob differs from row 18 - the prompt pruned 8,444 -> 6,816 B (sha `7aa9d164`,
-19.3%, deletion only, no rule dropped and none added); the budget and sampler
are row 18's: 28 calls / 5.5 min / 80 turns / 240 s, thinking 4096,
`max_output_tokens` 6144, base arm, `temperature: 0.4`. Its frozen ten-task
read came back **3/10**, the first local read above 1/10 (v41 read 1/10 twice,
row 7's 0.17 bundle read 0/10). `submission-limits` now reads `Submissions
today: 1`, `Lifetime submissions: 19`, `Remaining today: 0`; the bands for its
score are in [score_history.md](score_history.md).

**Scored 0.12 (2026-11-20) - v40, ref `58576648`, row 17.** The same prompt text
with the call cap raised 28 -> 34 and the pace milestones re-timed to match
(verify 7-18, submit by call 26). Two local runs priced a call at 9.8-10.6 s, so
34 calls could not fit the 330 s clock: 2.9 tasks below row 7 and 1.7 below row
11. The cap is back at 28.

**Previous score (2026-11-03): ref `57962857`, `COMPLETE`, public 0.17**
for the v30 bundle - base model, no adapter, thinking 4096, 28 calls / 5.5 min /
80 turns / 240 s, 8,444-byte prompt. That is the highest of seven submissions and
the first to leave the 0.08-0.13 band the six earlier bundles sat in: +0.09 over
v29 (0.08) and +0.04 over the best adapter run (0.13). One task is 0.017, so it is
about five tasks against a public top of 0.24 (14 tasks), and ~15% of tasks flip
between two passes of the identical bundle. Every submission with its
configuration and what each step changed is in
[score_history.md](score_history.md).

**Scored 0.13 (was "ready to submit"): v31**, dataset version
source id `21695033`, 16,010 B bundle, `prompts/system.md` 9,163 B - v30 with two
rules rewritten from the 2026-11-03 traces (rule 8: a rejected call is one whose
last argument was cut off, retry shorter, then switch to `write_file`; rule 10: no
scratch files in the repo at all). Everything else is byte-identical to the 0.17
arm: base model, 28 calls / 5.5 min / 80 turns / 240 s, thinking 4096, `ARM =
'base'`. Its 2026-11-05 run resolved **2/10** locally (v30: 0/10) with malformed
calls 38 -> 6, clock timeouts 4 -> 2 and 10.0 s per call, and Cell A printed the
v31 label for the mount. That local read is a floor, not the A/B - the bands
written before the run are in
[iteration_log.md](iteration_log.md#2026-11-04---v31-the-v30-traces-name-two-tool-defects-worth-fixing-and-the-cap-is-not-one).

**Previous score (2026-11-02): ref `57898202`, `COMPLETE`, public 0.08** for the
v29 bundle (thinking capped at 1536, 20 calls / 4.5 min, adapter on). That was the
lowest pre-registered band and it is explained by the cap: run 5 held the same
adapter and configuration at 4096 and scored 0.12.

**The v30 bundle that scored 0.17** (published 2026-11-03) - the first bundle
built from the public record instead of from our own prose. Dataset version
`bokhangnghunh/gemma4-devagent-submission` (15 KB, **no `adapters/`**), base
model, 28 tool calls, 5.5 min, 80 turns, 240 s command timeout, thinking 4096,
8,444-byte prompt, first edit by call 6, `submit_patch` by call 22, at most two
test runs. Cell R defaults to `ARM = 'base'`; Cell A's pins moved with it, so
mounting the stale v29 dataset fails at Cell A instead of serving 1536/20/4.5
again. Change table, public evidence and the three reading bands are in
[iteration_log.md](iteration_log.md#2026-11-03---v29-scored-008-the-lowest-band-fired-and-the-six-submission-record-says-the-budget-was-the-lever).

**Latest training run: completed 2026-11-08.** `v36-trainer-step-visible` fixed
the OOM by making the Trainer own gradient checkpointing: the rehearsal at seq
512 peaked at 21.25 GiB and survived, and the vision tower was re-parked after
`prepare` had brought it back. Training then ran **24 optimizer steps, not the 92
the cell printed** - the Trainer computed 6 steps per epoch and finished four
epochs in 24 updates - with loss 3.1516 -> 0.9302. The adapter is 110 `lora_B`
tensors, 43,859,880 B, sha256
`427eefe5e50cdabd3cb3b4ce283db9dc7530c438590a2496391892ac73a5b0d3`, `REAL` in
Cell Q, and is installed at `submission/adapters/main_lora/`; no published
dataset version carries those bytes.

It is **not served**: `agent.yaml` ships the base model - the 0.17 arm - and 24
steps on the same 181 rows is the one-pass shape the five adapter runs already
measured at 0.10-0.13. Do not rerun Cell F to "finish" it; the next training run
needs the dataloader length and effective batch printed before `train()`.

The current serving notebook is prepared for that adapter. Submission Dataset
version 27 is published and ready (version 26 was the skill experiment); its
downloaded adapter bytes match the hash above. The returned 2026-10-27 serving notebook used dataset source ID `21325104`, and
Cell R verified the expected adapter SHA-256 above. Its `trained-v27` sample
reported **2/10 resolved**, but only **1/10** had a non-empty patch; that patch
was for `requests_6644`, already represented in SFT. The other resolved task,
`fastapi_14851`, returned an empty patch. The other patches either failed tests
(including environment/snapshot failures) or timed out. **No new training rows
were added and no competition submission was made.**

**Latest score (2026-10-28):** Kaggle ref `57730842` completed at public **0.12**
for the v27 candidate. Against the pre-registered rule in
[training_plan.md](training_plan.md), this is **inconclusive** (0.11–0.15), not
evidence to spend another training run on the same data or submit the identical
bundle again.

**The skill experiment was measured and failed (2026-10-30).** Submission
Dataset version 26 shipped `repo_navigation` plus a prompt sentence invoking
`run_skill_script`. The returned serving run (tag `trained-v27-holdout`) called
it **0 times in 10 tasks**: every tool mix the diagnostics cell prints is
`run_command` / `read_file` / `edit_file` / `write_file` / `submit_patch`, so the
harness exposes no such tool and the skill was dead weight in the prompt. The run
resolved **1/10** (`requests_6644`, already in SFT), 8/10 tasks hit the
4.5-minute clock, and 6/10 submitted no edit at all. The measured cost is
**15.6 s per model call** (170 calls over 2654 s), so only ~16 of the 20 allowed
calls fit the clock, and `read_file` sprawl ate the budget: 12 read calls on
`fastapi_14851`, three identical reads of `fastapi/routing.py` on
`fastapi_14258`; the first edit landed at call 11 and 15 there, at call 20 on
`requests_6629`, and never on two tasks.

**v28 bundle was measured and did not move the score (2026-11-01).** The skill
directory is gone and the instruction was rewritten around the clock, with
**edit inside call 3** and `submit_patch` by call 12. On the ten pinned
hold-out tasks it scored **2/10 resolved, 6/10 non-empty patches, 4/10 no edit**
(all four stopped by the clock). Seven of those tasks had been run by the
scored 0.13 bundle before, and on that paired subset v28 is **identical** to it
- same resolved count, same non-empty count, and `rich_4077` returns the same
422-byte patch. Pacing instructions have now failed to move a task twice, so
the prompt is not the lever. Tables in
[iteration_log.md](iteration_log.md#2026-11-01---v28-measured-on-the-pinned-hold-out-the-clock-is-thinking-not-calls).

**v29 bundle was measured on 2026-11-02: the thought cap works, the freed time
went into more calls.** Mounted from the newest submission dataset (Cell A
`thinking_budget 1536`; mounted `system.md`/`sampling.yaml` hash to the v29
publish), `v29-think` on the ten pinned hold-out tasks cut the largest single
step from 4,136 tokens / 136 s to at most 1,988 tokens, and two of the four
tasks that died searching in v28 submitted an edit (`fastapi_15023`,
`fastapi_15661`); non-empty patches rose 6/10 -> 7/10 and empty patches fell
4/10 -> 3/10. But the time did not come back: 185 calls in 2,316 s of agent time
against v28's 166 calls in 1,953 s (mean 11.8 -> 12.5 s), five tasks still hit
the clock, and **resolved fell 2/10 -> 1/10** (`rich_3676` lost, `rich_4077`
kept). The empties changed cause: `fastapi_15280` and `rich_4079` now stop at the
**20-call cap** (184 s, 125 s, nothing edited), and `fastapi_15589` lost its
5,358-byte patch with no edit attempted at all. The prompt's 2-read cap and
edit-in-call-2 rules were ignored, and `fastapi_15588` spent 16 `edit_file`
calls, 12 failed and 8 identical. Ten tasks cannot resolve a one-task swing, so
the hidden score is the A/B; the empty count moved, which is the pre-registered
spend condition. **Bands: >= 0.13 keep the cap and move to data; 0.10-0.12 the
cap is neutral and the next change is tooling/data; <= 0.083 revert the cap and
make a repeated failing edit illegal, not more prose.** Per-task table and ingest
notes in
[iteration_log.md](iteration_log.md#2026-11-02---v29-measured-the-cap-cut-the-monologue-not-the-call-count).
**Status 2026-10-13: the adapter swap is spent and scored - ref 57125085,
`COMPLETE`, public **0.13**, up from iteration 10's 0.10. This is the previous
hidden baseline. The pre-registered decision rule in
[training_plan.md](training_plan.md) put `>= ~0.13` as "the trained adapter
moved the hidden score", so that branch fired; the next change is data scale,
not a prompt edit. Details in "The adapter swap scored 0.13" below.**

**History: iteration 10 was spent and scored (0.10, reported 2026-10-11), so
the >0.05 branch of the calibration below fired - the hidden pipeline is
materially easier than the local sandbox.**

The historical run details below document previous submissions. The current
candidate and actions to take are at the top of this file.

## What the two numbers are (historical)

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

## Current run checklist (2026-10-27)

- [x] Copied the completed adapter and config from the training return into
      `submission/adapters/main_lora/`; the adapter SHA-256 matches the download.
- [x] Collected candidate-v23 local evaluation and preserved the returned
      notebook outputs, traces and per-task checkpoints.
- [x] Minted 21 verified-prefix rows from the non-empty, passing requests_6644
      patch; excluded the resolved-but-empty fastapi_14851 patch.
- [x] Published the updated SFT dataset as v34 (181 train rows, frozen 24 hold-out)
      and downloaded v34 for byte-for-byte comparison against all four local files.
- [x] Published `bokhangnghunh/gemma4-devagent-submission` v25. Kaggle reports
      `ready`; the uploaded adapter is 43,859,880 bytes and has SHA-256
      `df330efdeeec51de22678043dfaf49184bf1776ec6008f501cfae5cbf60f145c`.
      Downloaded v25 and byte-verified the adapter/config; archived `old/` files
      are excluded.
- [x] Updated the serving notebook's Cell R to verify the exact adapter SHA-256,
      adapter config, and recipe; it halts before serving on mismatch. Its saved
      output predates this change and must not be treated as verification.
- [x] Ran the serving/evaluation notebook with the mounted candidate; the returned
      notebook records dataset source ID `21257148` and Cell R's expected adapter
      fingerprint and recipe.
- [x] Earlier adapter check: 1/10 overall, 1/7 locally trustworthy; its only
      resolver (`rich_4077`) was hold-out. Latest candidate-v23 result: 2/10,
      both locally trustworthy, with the requests_6644 trace added to training.
- [x] Preserved the returned run outputs, traces and checkpoints in the serving
      notebook. The results zip matches the local submission tree byte-for-byte.
- [x] Candidate-v23 used a fresh tag, training-pile tasks only, and the repaired
      sandbox source-layout patch; its returned outputs confirm the patch applied.
- [x] No competition submission was made.
- [x] Reviewed the 2026-10-27 `trained-v27` return: Cell R's SHA-256 matched;
      only `requests_6644` had a usable non-empty passing patch, and it was
      already in SFT. The empty-patch `fastapi_14851` result was not minted.
- [x] Prepared an optional fixed 5 FastAPI / 5 Rich hold-out evaluation.
      It is not a prerequisite for scoring v27; leave it unrun unless a later
      local diagnostic is specifically needed.
- [x] Verified the v27 serving run used submission source ID `21325104` and its
      returned ZIP matched the bundle; its completed competition result is ref
      `57730842`, public score 0.12 (2026-10-28).

## Historical preconditions checklist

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
- [x] That version was the **scored** one - the pruned rank-16 adapter, 820
      tensors, 489,840,816 B, sha256 `96f8001c...7e7ab` - and it is *not* what
      the dataset holds now. Since 2026-10-11 the latest version carries the
      adapter the DDP run trained (220 tensors, 43,859,880 B, sha256
      `b2e2f270...`), byte-verified against `submission/` on this machine. The
      next submission swaps that file in and changes nothing else.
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


## Calibration: write the interpretation down before the score arrives

Fill this row when the score appears:

| Run | Sample | Resolved | Notes |
|---|---|---|---|
| iteration 10 local | 10 public | **1/10, trusted 1/7** | rich_4077 resolved in 124 s; src-fix NOT applied; 8/10 clock timeouts at 17.5 s/call |
| iteration 10 hidden | ~60 visible / ~120 | **0.10** = ~6 visible tasks (score / 0.017), ~12 of ~120 if the rate holds | vs iteration-10 local 1/10; fired the >0.05 branch - hidden pipeline materially easier, local sample now a pessimistic floor |
| adapter swap local (2026-10-12) | 10 public | **1/10, trusted 1/7** | same single task (`rich_4077`) as iteration 10, against a different adapter; timeouts 8/10 -> 6/10 |
| adapter swap hidden (2026-10-13) | ~60 visible / ~120 | **0.13** = ~8 visible tasks | ref 57125085, `COMPLETE`; only the adapter changed vs the 0.10 bundle, so +~2 visible tasks is attributable to the training change |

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

## Next submission: the adapter swap (2026-10-11)

The steps above describe the **spent** iteration-10 submission. This is the one
to run next, and it exists because 0.10 (see the calibration table) leaves the
adapter as the only unmeasured lever: prompts, config and layout are held, so a
hidden delta against 0.10 is attributable to the training run alone.

**State, all verified on this machine**

- `submission/adapters/main_lora/adapter_model.safetensors` is the trained rank-8
  q/v adapter, 43,859,880 B, sha256 `b2e2f270...`, 110/110 lora_B non-zero - the
  file the training session's Cell Q called `REAL`, and the same bytes the
  dataset holds (downloaded and compared, see
  [iteration_log.md](iteration_log.md)).
- Everything else in `submission/` is the scored iteration-10 tree, unchanged:
  `prompts/system.md`, `eval_config.yaml`, `agent.yaml` with `adapter: main_lora`
  enabled, `configs/`, `sub_agents/`.
- The dataset was re-published from `submission/` on 2026-10-12 as **version
  17** so the newest version is unambiguous; its version note carries the
  fingerprint. The staged copy excluded `adapters/main_lora/old/` (a backup that
  would otherwise ship a duplicate 41.8 MiB adapter) and `dataset-metadata.json`
  (Kaggle keeps the dataset's own metadata out of the file tree). v17 is `Ready`,
  downloads cleanly, and is byte-identical to both `submission/` and v16, file
  for file. The **weights are unchanged by this publish** - the real change in
  this swap is v15's 820-tensor rank-16 file becoming the 220-tensor rank-8 one.

**Steps**

1. Open `notebooks/gemma-4-developer-agent-khang-duong-adapter.ipynb` on Kaggle
   (import the committed file if the Kaggle copy predates this commit).
2. Attach the four inputs this file's earlier sessions used - the competition,
   `metric/gemma-4-developer-agent-wheelhouse`,
   `bokhangnghunh/gemma4-devagent-submission`, and
   `google/gemma-4/Other/gemma-4-31b-it-qat-w4a16-ct/2` - with `nvidiaL4` and
   internet off. **The SFT dataset is training-side only and is not attached
   here**: `gemma4-devagent-sft-data` carries the trainer and the 102 examples,
   which the scored bundle never reads.
3. **Set the submission dataset to its newest version - 17, created
   2026-10-12T03:21:23Z, whose note names the fingerprint.** An imported notebook
   pins dataset *version* ids, and the ids in `metadata.kaggle` were captured
   before version 16 existed (from the 2026-10-10 session), when the newest
   version was 15: the *scored* 820-tensor bundle. Kaggle honours the pin, so an
   import that is not re-pointed serves iteration 10's adapter again and the swap
   is lost without an error. No public API exposes a version id, so this click
   cannot be made from the repo. Versions 16 and 17 hold the same trained bytes;
   anything numbered 15 or lower does not.
4. Run Cell R with `ARM = 'adapter'`. Expect the mount
   `datasets/bokhangnghunh/gemma4-devagent-submission` and the trained file:
   **220 tensors**, `payload 43,827,200 bytes`, `r=8 on ['q_proj', 'v_proj']`,
   sha256 `b2e2f270...`. If it prints **820 tensors** / `r=16` / an 842-character
   target pattern, the session is holding version 15: switch the version in the
   sidebar and re-run Cell R - do not start vLLM until the line says 220.
5. Run Cell A (bundle + harness versions - record `swegemma` / `adk_submission`),
   then start vLLM, then the eval cell with `RUN_TAG` set to an adapter-swap tag.
   The local number is a floor, not a gate, but record it.
6. Save Version (a completed run), then Submissions -> Submit Prediction on that
   notebook version. One submission; the limit is one per day.
7. Send the log lines back: Cell R's tensor count and sha256, the local
   `Resolved x/10` with its trusted subset, and the hidden score when it lands.

**Reading the score.** The decision rule is written in
[training_plan.md](training_plan.md), "Status update at iteration 10 hidden
(0.10)" - ~0.017 per visible task, so a one-or-two-task swing is noise; >= ~0.13
means keep training and scale the data, 0.083-0.117 is inconclusive at one
submission, and below ~0.083 means check the package and the served revision
before concluding anything about training.
**Observed in the local run of 2026-10-12, before the submission is spent**

- The re-point happened. The returned notebook carries `datasetVersion`
  `20612894` in place of `20529783` (the wheelhouse `20507977`, the competition
  and the model instance are unchanged), and Cell R then printed **220 tensors**,
  `payload 43,827,200 bytes`, `r=8 on ['q_proj', 'v_proj']`, sha256
  `b2e2f270...` - the trained adapter, not version 15's 820-tensor file. Step 4's
  fingerprint is satisfied, so vLLM served the swapped adapter.
- Cell A (cell 5) read `swegemma 0.2.11`, `adk_submission 0.2.13`,
  `google-adk 1.36.1`, `vllm 0.19.1`, and reported the iteration-10 prompts and
  configs in place with every `!include` resolved - the scored tree, not a
  rebuilt one.
- The eval cell ended `Resolved 1/10 tasks in this run (iter10)` and `Locally
  trustworthy subset (7 tasks, wheels/snapshot confounds excluded): resolved
  1/7`, resolving the same single task as iteration 10 (`rich_4077`). Timeouts
  fell 8/10 -> 6/10, `[src-fix]` still did not patch (read-only mount), so the
  three src-layout tasks stay confounded and outside the trusted subset.
- That is the local floor moving nowhere, which is what this file already says
  the local number cannot decide. **The submission is not spent yet**, and the
  hidden delta against 0.10 is still the whole measurement - see the decision
  rule in [training_plan.md](training_plan.md).
- One tag to change on the next run: `RUN_TAG` was left at `iter10`, so the
  eval cell's own detail output came out as `eval_details_iter10` and the
  diagnose cell's section header read `Outcome per task (eval_details_iter10)` -
  the same name iteration 10's details had. A fresh tag (`adapter-swap`) keeps
  the two runs' per-task tables apart in one session.

**Status 2026-10-13: step 6 was executed and the submission errored twice** -
not in the notebook and not in the bundle. The section below has the refs, the
evidence and the rules that came out of it; the run itself was made on Kaggle
with `RUN_TAG = 'adapter-swap'` (the only source diff between the submitted
version and the committed notebook).

## The adapter-swap submission errored twice: the "Kaggle Error" class (2026-10-13)

Both attempts are `SubmissionStatus.ERROR`, `totalBytes: 0`, with Kaggle's
generic text - "A system error. Please try resubmitting to resolve the error and
contact Kaggle Support if it persists.":

| ref | created (UTC) | source | status | bytes |
|---|---|---|---|---|
| 57097020 | 2026-10-12 05:40:47 | Notebook Gemma 4 Developer Agent - Khang Duong \| Version 26 | ERROR | 0 |
| 57101501 | 2026-10-12 08:37:12 | Notebook Gemma 4 Developer Agent - Khang Duong \| Version 26 | ERROR | 0 |
| 57035315 | 2026-10-10 07:34:35 | (no description) | COMPLETE | 43,208 |

**This is not the bundle.** The same error text is the competition's dominant
failure, and the hosts pinned the explanation: discussion #747519 ("Update on
'Kaggle Error' Submissions & Queue Delays", 2026-10-08) - L4 queue overloading
marked submissions "Kaggle Error" after >15 h of waiting *even when they
eventually ran*; the queue allowance was extended, affected runs are being
reprocessed automatically, and a pending-submission limit was added (one
scoring submission at a time, separate from the 1/day limit). The threads still
open on 2026-10-12/13 (#743683, #746480, #748500) show the backlog is not gone:
scoring takes 22-46 h, runs sit at "Notebook Running" for one to two days, and
further submissions are blocked while one is pending. Both refs above fit the
pattern - created 05:40 and 08:37 UTC, ERROR later the same day, 0 bytes.

**What it did not cost.** `kaggle competitions submission-limits
gemma-4-developer-agent` reports `Submissions today: 0`, `Lifetime submissions:
1`, `Remaining today: 1`: errored submissions do not consume the one-per-day
quota, and the only counted submission is the 0.10. Nothing was lost but time,
and the swap can still go in today.

**Rules this produced**

1. Read the failure before believing it: `kaggle competitions submissions` is a
   table and hides the reason; the text is on the SDK object -
   `api.competition_submissions('gemma-4-developer-agent')[i].to_dict()['errorDescription']`.
2. Check the quota before planning: `kaggle competitions submission-limits
   <comp>`. A "system error" submission costs nothing; a scored one costs a day.
3. Resubmit **once** and leave it. While a submission is pending a second is
   refused; a score can take up to two days.
4. Do not re-run the notebook first to "produce" the artifact: submissions
   queue for an L4 and sit at "Notebook Running" because the pipeline runs the
   submitted notebook version itself, so the scored artifact is not the
   session's outputs.
5. Two CLI traps cost this investigation real time. `kaggle kernels pull`
   returns the notebook **without outputs and with every `execution_count`
   null**, even for a version that certainly ran - it cannot be used to conclude
   that a submitted version failed to run. And `kaggle kernels files` /
   `kaggle kernels output` return nothing useful for these private notebook
   kernels (a ~800-byte nbconvert log, no output files). Neither says anything
   about the run.

**Which version can be submitted (2026-10-13).** Any saved version: the UI is a
version dropdown and the CLI flag is `-v`, and the *number* changes nothing
about the failure - both attempts came back with 0 bytes received, before any
content ran. What does differ per version is the pin. A version saved before
the re-point carries `datasetVersion` 20529783 (the 820-tensor rank-16 adapter
that scored 0.10), so its rerun serves the old adapter and the swap is lost
with no error; a save made from the imported or returned notebook carries
20612894. The kernel is at **version 28**, so the failed attempts were version
26, two saves back; the latest version was read here and carries 20612894, and
its sources differ from the committed notebook only in
`RUN_TAG = 'adapter-swap'`. Version-qualified reads are not possible from this
machine - `kernels pull <ref>/<version>` returns 403 on the new gateway and 404
on the legacy one, and no endpoint lists a version's pins - so any single older
version (24-27) has to be checked in the UI: switch to it and read the Data
panel, or its saved Cell R output, which prints `220 tensors` + sha256
`b2e2f270...` for the trained adapter and `820 tensors` / `r=16` for the old
one.

**Leaderboard context (2026-10-12).** The top scores are 0.24/0.24/0.22 while
our one scored entry is 0.10, and discussion #748051 ("The top of the
leaderboard is dominated by those who trained LoRA's", 2026-10-10) - plus the
community answer on #748500 that nobody gets there by tweaking prompts - is the
same conclusion this file reached: the adapter is the lever. The hidden delta
for the trained adapter is still unmeasured; a "Kaggle Error" is not evidence
about it either way.

## The adapter swap scored 0.13 (2026-10-13)

`kaggle competitions submissions gemma-4-developer-agent`:

| ref | created (UTC) | source | status | public |
|---|---|---|---|---|
| 57125085 | 2026-10-13 00:51:11 | `submission.zip` | COMPLETE | **0.13** |
| 57101501 | 2026-10-12 08:37:12 | Version 26 | ERROR | - |
| 57097020 | 2026-10-12 05:40:47 | Version 26 | ERROR | - |
| 57035315 | 2026-10-10 07:34:35 | (no description) | COMPLETE | 0.10 |

`submission-limits` reads `Lifetime submissions: 2` (the two COMPLETE rows) and
`Remaining today: 1`: the two ERROR attempts cost no quota, as the section above
predicted.

**The verdict, read off the rule that was written before the score.** ~0.017 per
visible task over ~60 visible tasks puts 0.10 at ~6 tasks and 0.13 at ~8: a move
of about +2 visible tasks, which the rule named as the smallest move worth a
verdict. Its bands were `>= ~0.13` = the trained adapter moved the hidden score,
`0.083-0.117` = inconclusive, `< ~0.083` = regression. 0.13 is the first band at
its lower edge, so this is a real move at the smallest margin the rule resolves -
not a large one, and not evidence of a large one.

**Why the delta is the adapter's.** The scored 0.10 bundle and the scored 0.13
bundle are the same tree - `prompts/system.md`, `prompts/analyzer.md`,
`eval_config.yaml`, `configs/`, the package layout and `agent.yaml`'s
`adapter: main_lora` wiring all held - and the submitted version's sources differ
from the committed notebook only in `RUN_TAG = 'adapter-swap'`. Only the served
weights changed: version 15's 820-tensor rank-16 pruned file became versions
16/17's 220-tensor rank-8 trained file, `b2e2f270...`, and Cell R's fingerprint
in that run's own outputs proves the trained file is what vLLM mounted.

**What it does not prove.**

- Not a dose-response: the swap changed the adapter's *provenance and shape*
  together (pruned rank-16 -> trained rank-8 q/v), so it measures "trained beats
  pruned", not "more data beats less".
- Not that the local read means anything: this swap's local number was 1/10,
  trusted 1/7 - identical to iteration 10's, same single task `rich_4077` - while
  the hidden score moved. The local A/B's earlier "the adapter is neutral" read
  is now known to be a floor artifact.
- Not a prompt or config result: neither changed, so both numbers carry the same
  prompts, cutoffs and `Pace` block.

**Next.** The fired branch is "keep training and scale the data side first" - the
ranked list in [training_plan.md](training_plan.md), starting with the
self-distillation pass; RL stays gated on the local reward. The next submission
is the same swap shape: retrain on the scaled data, replace
`submission/adapters/main_lora/`, hold prompts and config, and read the delta
against 0.13. Top scores are still 0.24/0.24/0.22, so the remaining gap is data
and training rather than packaging - which is what discussion #748051 claimed
before we had a score of our own on the vector.

## The iter12 adapter is published: v19 carries it, v18 is a misfire (2026-10-17)

The DDP/Cell F session trained a new rank-8 q/v adapter on the 105-example
`iter12-sft-v3` data (`submission/adapters/main_lora/` in this checkout already
holds it; the v16 file is kept at `adapters/main_lora/old/`, which never ships).
`bokhangnghunh/gemma4-devagent-submission` now has two new versions:

- **v18 (2026-10-17 ~07:53 UTC): BROKEN, never attach.** Published without
  `--dir-mode zip`, so the CLI skipped every subdirectory and the version holds
  only `agent.yaml` + `eval_config.yaml` - no adapter at all. It exists in
  history and cannot be removed; the version note says so.
- **v19 (2026-10-17 ~07:54 UTC): the one to attach.** Published with
  `--dir-mode zip` from a staging tree that diffs against v17 by the adapter
  alone (no `old/`, no metadata, no empty dirs). Status `ready`; downloaded
  back and compared file for file: tree identical, adapter sha256
  `1261e329384262066f2dede7b83d70ac483e4368352aba09464078cd7408fe51`
  (220 tensors, 110/110 non-zero lora_B, `REAL` in Cell Q).

**The pin still needs the manual click.** The committed serving notebook carries
`datasetVersion` 20612894 (the v17 era). No version-id endpoint was found from
this machine - `datasets view` does not exist in this CLI, the v1 `view` REST
path 403s, and the dataset page is a JS shell to curl - so the new version's id
cannot be written into the notebook here. Re-point the submission dataset to
its newest version in the session's Data panel after import, and require Cell R
to print 220 tensors / `r=8 on ['q_proj', 'v_proj']` / sha256 `1261e329...`
before starting vLLM. Anything showing `b2e2f270...` mounted v17; `agent.yaml`
still declares `adapter: main_lora`, unchanged.

## v19 scored 0.12 (2026-10-17, confirmed 2026-10-19)

**The record.** From `kaggle competitions submissions gemma-4-developer-agent`
(2026-10-19): ref **57328955**, `2026-10-17 23:28:52 UTC`, status
`SubmissionStatus.COMPLETE`, publicScore **0.12**. `submission-limits` reads
`Submissions today: 0`, `Lifetime submissions: 3`, `Remaining today: 1` - the
three counted submissions are the 0.10, the 0.13 and this one; the two ERROR
refs cost nothing. The served file is v19 (`1261e329...`), confirmed by the
scoring session's own Cell R before this submission was cut.

**Reading against the rule.** ~0.017/task over ~60 visible tasks puts 0.13 at
~8 tasks and 0.12 at ~7: a one-task step down, inside the rule's own noise
band (a one-or-two-task swing is sampling noise; the smallest verdict-worthy
move is ~+0.03). 0.12 sits between the inconclusive band top (0.117) and the
"moved" threshold (0.13) - so the verdict is **inconclusive, not a
regression and not a win**: no evidence v19 is worse than v17, no evidence it
is better. The fired branch stays "keep training and scale the data side
first" ([training_plan.md](training_plan.md)), starting with the
self-distillation pass; RL stays gated on the local reward.

## Retrained adapter (676cb68b) scored 0.10 (2026-10-25)

**The record.** From `kaggle competitions submissions gemma-4-developer-agent`
(2026-10-25): ref **57615865**, `2026-10-25 03:53:51 UTC`, status
`SubmissionStatus.COMPLETE`, publicScore **0.10**, `errorDescription: None`.
`submission-limits` reads `Submissions today: 1`, `Lifetime submissions: 4`,
`Remaining today: 0`. The served revision is proven: the version-41 notebook's
own Cell R prints 220 tensors / `r=8` / sha256
`676cb68bb18d1b0371556003930734b830e4a03c9d5a6e0c72b4f19e1cf95614`, and the
dataset's latest version (2026-10-20 19:49 UTC, 43,859,880 B) holds the same
bytes - so this 0.10 judges the retrained adapter, not a stale pin. Local from
the same run: `Resolved 1/10 (iter10)` / trustworthy 1/7, the unchanged floor.

**Reading against the rule.** 0.10 is ~6 visible tasks, inside the 0.083-0.117
inconclusive band: one task down on v19 (0.12), two down on the 0.13 swap -
inside, respectively at the edge of, sampling noise. Verdict: **inconclusive,
not a regression (`< ~0.083`) and not a win.** The retrain (105 + 55
fastapi-only prefix rows, 160 examples) bought no hidden move; the data side
still needs diverse resolved traces before the next submission. Full entry in
[iteration_log.md](iteration_log.md).
