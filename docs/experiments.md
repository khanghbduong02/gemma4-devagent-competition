# Everything we tried, with every number

One page per question: what we changed, what the local read was, what the
leaderboard said, and what the traces showed. Seven scored submissions, two
failed ones that cost no quota, more than twenty local evaluation runs and four
training runs, between 2026-10-09 and 2026-11-05.

Companion documents: [`score_history.md`](score_history.md) (submissions only),
[`iteration_log.md`](iteration_log.md) (chronological, with the full evidence),
[`leaderboard_submission.md`](leaderboard_submission.md) (how to submit),
[`training_plan.md`](training_plan.md) (data plan).

---

## The short version

Twenty-four attempts, seven scored submissions, one sentence: **changing what
the agent is told and what it is allowed to spend moved the score by 0.09;
changing the model's weights moved it by 0.03.**

| what changed | local read | leaderboard |
|---|---|---|
| four LoRA retrains at one config (runs 1-5) | 1/10 every time, the same task | 0.10 / 0.13 / 0.12 / 0.10 / 0.12 |
| six budget knobs + rebuilt prompt + rules (v30) | 0/10 | **0.17** |
| two repaired rules on top of v30 (v31) | 2/10 | not submitted yet |
| thinking 4096 -> 1536 (run 6) | 2/10 | 0.08 |

Three things follow, and they are the whole lesson:

- **The local read cannot rank submissions.** v30 read 0/10 and scored our best
  0.17; v28 read 2/10 and was never submitted.
- **The token budget is the lever.** 28 calls / 5.5 min / full thinking is worth
  more than any prompt wording we tried, and cutting thinking to 1536 cost 0.04.
- **Tool-call hygiene is the second lever.** v31's two rules cut malformed calls
  38 -> 6 and took the local read 0/10 -> 2/10. Its score is pending.

---

## 1. How to read the two numbers

**The submission score** is the only A/B. Kaggle re-runs the submitted notebook
version and grades ~58 visible tasks; one task is worth **0.017**, the public top
is **0.24** (14 tasks), and roughly **15% of tasks flip between two passes of the
identical bundle** (≈0.03 = 2 tasks of pure noise).

**The local read** is our own 10-task hold-out (`training/holdout_tasks.json`, 5
fastapi + 5 rich, never trained on). It answers "does the agent produce a patch
that passes the task's own tests here", and it is **a floor plus per-task failure
descriptions, never a gate on a submission**. The reason is in the record: v30
read **0/10** locally and scored **0.17**, the best number we have, while v28 read
**2/10** and was never submitted. Nine non-empty patches and no resolves is a
real signal about *what* fails, not a prediction of the score.

Local reads are only comparable within the same cap and sample. Iteration 3's
2/10 came at a **30-minute / 50-call** allowance; everything from iteration 5 on
runs at 4-5.5 minutes and 20-28 calls. The table below marks the config, because
"0/10" from iteration 6 and "0/10" from v30 are not the same measurement.

| local read era | sample | calls | clock | comparable with |
|---|---|---|---|---|
| iterations 0-2 | 2 tasks | not enforced | - | nothing - 2 tasks |
| iteration 3 | 10 tasks (wide) | 50 | 30 min | nothing later |
| iterations 5-6 | 10 mixed tasks | 100 | 5 min / 4 min | each other |
| iterations 7-9 | 10 mixed tasks | 30 | 4-4.5 min | each other |
| iteration 10 onward | 10 pinned hold-out | 20 | 4.5 min | v28, v29 |
| v30, v31 | 10 pinned hold-out | 28 | 5.5 min | each other |

---

## 2. The whole record at a glance

| # | date | arm | what changed | local | submission |
|---|---|---|---|---|---|
| 1 | 10-09 | iter 0 baseline | first prompts, 2 tasks | 0/2 | - |
| 2 | 10-09 | iter 1 | 13 new prompt rules (budget, escapes, heredocs) | 0/2 | - |
| 3 | 10-10 | iter 2 | `max_output_tokens` 16384→8192, hard-rules block | 0/2 | - |
| 4 | 10-10 | iter 3 | 10-task wide sample, new eval cell | **2/10** *(30 min/50 calls)* | - |
| 5 | - | iter 4 | planned (malformed-call rule, grep-first) | never run | - |
| 6 | 10-10 | iter 5 | four knobs at once, analyzer v5 | 0/10 | - |
| 7 | 10-10 | iter 6 | loop containment, 100 calls / 4 min | 0/10 | - |
| 8 | 10-11 | iter 7 | fit the fix inside the clock, 30 calls | 0/10 | - |
| 9 | 10-11 | iter 8 | edit-or-submit, defer-not-delete | 0/10 (0/7) | - |
| 10 | 10-11 | iter 9 | edit by call 6, import smoke test | 0/10 | - |
| 11 | 10-11 | iter 10 | call cap 20 + pace, 820-tensor adapter | 1/10 (1/7) | **0.10** `57035315` |
| 12 | 10-11 | v20 train | first real LoRA (rank-8, 220 tensors) | - | - |
| 13 | 10-12 | adapter swap | trained 220-tensor rank-8 served | 1/10 (1/7) | **0.13** `57125085` |
| 14 | 10-13/14 | iter 11-12 | trajectory collection, nothing mintable | 0/10, 0/10 | - |
| 15 | 10-19/20 | iter 13-14 | trajectory collection, first mints | 1/10, 2/10 | - |
| 16 | 10-17 | v19 | adapter retrained on iter14 SFT | 1/10 | **0.12** `57328955` |
| 17 | 10-24 | iter 15 | trajectory collection, gate holds | 0/10 | - |
| 18 | 10-25 | 676cb68b | adapter retrained again | 1/10 | **0.10** `57615865` |
| 19 | 10-29 | v27 | skills dir removed, prompt reworded | 1/10 | **0.12** `57730842` |
| 20 | 10-30 | v26 skill | `repo_navigation` skill + instruction | 1/10 (0 skill calls) | - |
| 21 | 11-01 | v28 | prompt pacing rewrite, 20-call config | **2/10** (6 non-empty) | - |
| 22 | 11-02 | v29 | thinking capped 1536, prompt rewritten | 1/10 | **0.08** `57898202` |
| 23 | 11-03 | v30 | six knobs rebuilt from the public record | 0/10 (9 non-empty) | **0.17** `57962857` |
| 24 | 11-04 | v31 | rule 8 escalation + rule 10 no-scratch | **2/10** | **pending** |

Two submissions ended `SubmissionStatus.ERROR` (`57097020`, `57101501`,
2026-10-12, notebook Version 26): a failed submission is not a spent one, they
cost no quota and are excluded. Lifetime: 7 scored of 9 attempts.

---

## 3. The prompt-loop era: iterations 0-10

Everything here changed `submission/prompts/system.md` and re-ran ten tasks. The
consistent finding: **the traces told us real defects, the prose did not fix
them, and the config did.**

### Iteration 0 - baseline (2 tasks, both fail)

Sample `tasks[:2]`. What the traces showed, in the agent's own words and errors:

- `fastapi_15588`: **14 failed `edit_file` calls**, mostly `\0` escaping in a
  docstring, for a cosmetic change that consumed ~8 of 50 calls.
- `fastapi_15661`: the task was underspecified, so the agent **invented
  `scripts/release.py`** and then ran `git checkout .`.
- `search_similar_code` with single keywords returned unrelated files.
- `write_file` to `/tmp` is blocked by the sandbox; the agent tried it twice.
- Only `\n` was rejected in SSE fields; `\r` is also a line terminator (this is
  the actual bug in the task, and the agent missed it).

Already visible: a failed edit is not a random event, it is a loop, and nothing
in the prompt could break it.

### Iteration 1 - 13 new rules, still 0/2

Added shared-budget awareness, `budget_warning` handling, short anchors, a
`python replace` fallback, heredoc scratch files, a ban on destructive git,
"run nearby tests", "cover `\r`", and `git add -N` for new files (that last one
was wrong: `submit_patch` already runs `git add -N .`, removed in iteration 3).

| task | steps | calls | failed edits | resolved |
|---|---|---|---|---|
| fastapi_15661 | 15 | 13 | 0 | False - `ContextWindowExceededError` |
| fastapi_15588 | 58 | 51 | **19** | False |

Two lessons paid for here: `max_model_len` is 32768 while `sampling.yaml`
reserved 16384 output tokens, so a 16385-token prompt crashed the server (the
agent never got to work); and the failed-edit count went **up**, 14 → 19, because
the rule said "use short anchors" without saying what to do when even that fails.

### Iteration 2 - the escape bug, and the one real win

`max_output_tokens` 16384 → 8192, plus a "Hard rules" block at the top.

| task | steps | calls | failed edits | patch | resolved |
|---|---|---|---|---|---|
| fastapi_15661 | 61 | 53 | 0 | 1,996 B new file | False (exit 2) |
| fastapi_15588 | 23 | 19 | 0 | 1,354 B | False (exit 1) |

**19 failed edits → 0 and 58 steps → 23.** The cause was concrete and worth
remembering: the model was copying the *JSON-escaped display* of strings out of
tool results, so its patch contained `"\\0"`, `"\\n"`, `"\\r"` - it tested for a
literal backslash and never rejected a real null. One rule ("escape sequences are
single backslash") fixed every one of them.

`fastapi_15588` then passed **18 of 24 tests**. The 6 failures were one thing: the
hidden test matches the message `"SSE '<field>' must be a single line"` and the
agent wrote `"must not contain newline characters"`. Behaviour correct, wording
wrong, and the wording is nowhere in the problem statement - not reachable from
the prompt.

### Iteration 3 - the wide sample, and the 2/10 that is not a benchmark

Ten tasks across repos, new eval cell with per-task checkpoints.

**2/10 resolved** (`fastapi_15589`, `rich_4077`), failed edits 0-1 per task, zero
git resets, all 10 submitted, no crashes. But this ran at **30 min / 50 calls** -
5-6× the budget of every run after it - so it is not a rate.

Of the 8 failures, 4-5 were sandbox gaps and 3 were hidden-interface guesses:

- `inline_snapshot` missing → collection errors on two tasks (not fixable by us);
- `fastapi_15661`: the hidden test imports `RELEASE_NOTES_HEADER` from
  `scripts.prepare_release` - the agent created the right module name but not the
  constant;
- `httpx_3672`: the hidden test uses `httpx.Stream`, which the patch never
  exported.

### Iterations 5-9 - five rewrites, no movement

| iter | the change | local | what the traces then said |
|---|---|---|---|
| 5 | `include_thoughts` false, 5-min wall, 100 calls, 120 s command (four at once) | 0/10 | 6/10 at the wall, 46 malformed calls in one task, 3/10 empty |
| 6 | loop containment, 100 calls / 4 min | 0/10 | 9/10 ended at the 4-min cap mid-exploration; 4/10 never edited; one **662,823-character** rewrite |
| 7 | fit the fix inside the clock, 30 calls | 0/10 | 184 calls, 12.8 s/call, 6/10 timeouts, 4/10 no edit, 0 patches deleting >40 lines |
| 8 | edit-or-submit, defer-not-delete | 0/10 (0/7) | 8/10 timed out, 5/10 empty; the only tasks that edited by call 4 had spent 3-5 reads |
| 9 | edit by call 6, import smoke test | 0/10 | 6/10 timeouts, 4/10 empty (all four timeouts), 11.4 s/call |

The 662,823-character rewrite is the example to keep: the agent regenerated an
entire file because a rule said "defer rather than delete" without bounding what
"defer" may write. Iteration 7's fix was a size limit, not a new rule.

Iteration 8 also produced the sharpest correlation we have between processes and
outcome: **tasks that spend 7-16 reads before their first edit edit late or never;
tasks that edit by call 4 spend 3-5 reads.** That is a search-order property, and
no prompt text has moved it since (v30: median first edit at call 11).

### Iteration 10 - the cap experiment, and the first hidden number

Call cap 20, `max_turns` 24, a `## Pace` block saying "by call 4", 820-tensor
rank-16 adapter served. **1/10 resolved, trusted 1/7**, 8/10 timeouts, 3/10 empty.

The budget warning worked (7/10 tasks reached `submit_patch` or had the calls to
get there; empty-patch timeouts 4 → 3) *and the number did not move*. Hidden
score: **0.10** (`57035315`).

This is the first place the record shows the thing that decides everything later:
**the agent's call composition does not respond to prompt text.** Milestone rules
("edit by call 4/6", "at most two reads") were measured and ignored - actual read
counts 10, 11, 2, 9, 11, 11, 6, 6, 3, 9 against a cap of 2.

---

## 4. The adapter era: five LoRA runs, one configuration

The shape stayed fixed across all four training runs: rank 8 over q/v, 220
tensors, 43,827,200 payload bytes - what changed was the data they were trained on
(SFT rebuilt from captured traces, then the iter14 set, then the prefix-55 set).
The final adapter (trained 2026-10-27, trainer revision `v27-local-only`) records
181 examples and 23 steps, and is identified in-session by Cell R printing
`220 tensors / r=8 / df330efd...`
(`df330efdeeec51de22678043dfaf49184bf1776ec6008f501cfae5cbf60f145c`).

**Read "23 steps" as zero training, not as a small run.** 181 rows at batch 1 with
gradient accumulation 8 is 23 optimizer steps *per epoch*, and `EPOCHS` was 1.0 -
one pass, 23 updates on a rank-8 adapter over q/v at lr 2e-4. That is not a weak
fine-tune, it is a no-op: five different weight files each trained for 23 steps
and all five landed in the same 0.03 band because none of them had moved far from
the base weights. So "the data was never the missing piece" (§5) is only half the
story - the data also never got a chance to be read more than once. On 2026-11-06
the trainer went to `EPOCHS = 4.0` (~92 steps, revision `v28-epochs4`), the only
change, so that the next adapter run is the first one that can show a training
effect at all.

Runs 1-5 all served a LoRA at **byte-identical configuration** (20 calls / 4.5 min
/ 24 turns / 120 s / thinking 4096 / the same 16,716-byte prompt); what varied was
the weight file, and in run 5 the prompt and the skills directory:

| run | adapter | local | hidden |
|---|---|---|---|
| 1 | pruned 820-tensor rank-16 | 1/10 | 0.10 |
| 2 | trained 220-tensor rank-8 (v20) | 1/10 (1/7) | **0.13** |
| 3 | v19 retrained rank-8 | 1/10 | 0.12 |
| 4 | 676cb68b retrained rank-8 | 1/10 | 0.10 |
| 5 | v27 candidate (skills removed) | 1/10 | 0.12 |

**Five runs, one local number, a hidden spread of 0.03 = two tasks.** A
public 820-tensor rank-16 LoRA of the same shape scored 0.0. The local read was
identical (1/10, the same task `rich_4077`) for both the 820-tensor and the
220-tensor adapter, which is what a floor looks like.

The adapter swap was still worth doing once - it proved the pipeline (pin,
mount, `ARM = 'adapter'`, hash assertion) - but the record says plainly:
**another training run on the same 181 rows cannot move this.** Nothing since has
contradicted that.

---

## 5. The training data: what the LoRA actually saw

Three words first, because everything below is these three:

- **SFT (supervised fine-tuning)** - teaching by worked examples. Show the model
  a job and the answer a good agent gave, and nudge it toward that answer. No
  exploration, no score in the loop.
- **LoRA** - the thing being nudged. We do not retrain Gemma's billions of
  weights; we train one small add-on file beside the frozen model. Every
  "adapter" in this record is that file: the one we shipped is 43,827,200 bytes,
  220 tensors. Delete it and you have plain Gemma 4 back.
- **gold patch** - the answer key. `tasks.jsonl` ships, for 129 tasks, the exact
  diff that makes that repo's tests pass.

So the dataset is 181 pairs of *what the agent reads* and *what it should do
next*, written in the same shape the agent produces at run time.

### Given, versus added

**Given** (we did not make any of this):

- the tasks - `repo`, `base_commit`, `problem_statement`, `hints_text`,
  `test_patch` and the gold `patch`, 129 of them, in the competition's
  `tasks.jsonl`;
- the code each task starts from, in the competition's snapshot tar;
- the harness's opening message. We captured it from a returned trace rather than
  writing one, because a rebuilt prompt is a different prompt (§5, below).

**Added** (everything else in a row):

- **our rulebook as the system turn** - `submission/prompts/system.md`, 9,163
  bytes of it, unchanged and unsubstituted;
- **the translation of a diff into calls** - `edit_file` per file, `write_file`
  for new files, `submit_patch()` last. The competition gives a patch; the agent
  has to emit calls, so the patch is rewritten into the calls that produce it;
- **a replay check** - every emitted call is applied to the task's own starting
  code before the row is written, so a diff that would not apply never becomes a
  lesson. Three patches over the 40,000-character cap were chunked back in, and
  the final split is 105 train + 24 hold-out, nothing skipped;
- **row `meta`** - patch sha256, call count, per-file edit counts, `verified`;
- **76 rows we rolled out ourselves** - the first calls of a run that really did
  solve the task, plus the call the agent actually made next. The only rows not
  derived from the answer key;
- **the 24-task hold-out** and the manifest (counts, budget, sha256s), so the set
  is reproducible and memorising is detectable.

What is *not* in there: invented tasks, rewritten bug reports, synthetic tests.
Every row traces to one of the 129 official tasks.

One mismatch to note: the rows carry the **20-call** budget `eval_config.yaml` had
at export time, not the 28-call budget the agent runs with now. Re-export before
any future retrain, or the examples teach a budget that no longer exists.

### How one row is made

`training/export_sft.py` writes three turns per task:

1. **The rulebook.** `submission/prompts/system.md` **verbatim** - the
   `{problem_description}` placeholder is still inside it, because that byte
   string is what the harness sends (sha256 `a53c8e31...`).
2. **The job.** The harness's real opening message: repo, bug report, hints, the
   budget read from `submission/eval_config.yaml`, the instructions block
   captured from a returned trace (sha256 `4e17c536...`), the code-graph section
   when that repo has a graph, and the file layout.
3. **The answer.** One turn of `write_file` / `edit_file` calls that replay the
   gold patch, then `submit_patch()`. There are no simulated tool results: the
   patch is the outcome we want the agent to produce, not a transcript of a run.
4. **The check.** Every edit is replayed against the task's own snapshot before
   the row is written, so `verified: true` means "this diff applies to the code
   the agent actually starts from" - true for 181 of 181 rows. Patches over
   40,000 characters are dropped.

### One row, in plain words: `fastapi_15030`

> You are the developer agent. Here is your rulebook. Here is the repo, the bug
> report, and your budget: 28 tool calls. Act.
>
> *What we want back:* add `docs_src/server_sent_events/tutorial001_py310.py`,
> change `fastapi/routing.py` in eight places, and so on across nine files -
> eighteen calls, then `submit_patch()`.

That is a 24,242-character median row (largest 57,001): a 16,692-character
rulebook, a 7,213-character job, and the calls. No screenshots, no score, no
"good job" - just the job and the moves that solved it.

### The same row as the file stores it

The last turn is a list, and each entry is one call: `name` is the tool, and
`arguments` is its input as a JSON **string**, not a dict - that string is what
the harness parses, so teaching it the wrong shape is what makes a call
malformed.

```json
{"role": "assistant", "content": "", "tool_calls": [
  {"type": "function", "function": {"name": "write_file", "arguments":
   "{\"filepath\": \"docs_src/server_sent_events/tutorial001_py310.py\",
     \"content\": \"from collections.abc import AsyncIterable, Iterable\n\nfrom fastapi import FastAPI\n...\"}"}},
  {"type": "function", "function": {"name": "submit_patch", "arguments": "{}"}}]}
```

A large patch becomes `edit_file` calls against existing files
(`fastapi/routing.py` took 8 edits) and `write_file` for new ones, and the row
records that split: `"files": [{"path": "fastapi/sse.py", "is_new": true,
"edits": 1, "write_file_fallback": true}, ...]`.

### What went into the four training rounds

| set | rows | what it is |
|---|---|---|
| gold-patch examples (`iter12-sft-v3`) | 105 | the answer key for one task, rewritten as the calls that produce it |
| trajectory prefixes (`trajectory-prefix-v1`) | 76 | the first few calls of a run that *did* solve the task, plus the call it made next - from `fastapi_14851/14873/14786` and `requests_6644` |
| hold-out (`sft_holdout.jsonl`) | 24 | fastapi 13 / rich 8 / requests 2 / httpx 1, frozen at iteration 9, never trained on |

The hold-out is the guard against memorising: 24 tasks withheld so we could tell
whether the model learned *the shape of a fix* or just *the answers*. Trained as
181 rows, 23 steps, rank 8 over q/v: 220 tensors, 43,827,200 bytes, `df330efd...`,
shipped as dataset version 16. That 23 is one epoch, not a schedule (§4), so the
shipped adapter is the base model with a rounding error on top of it. It is
reported here rather than quietly rewritten because it changes what "the data did
not help" is allowed to mean: the data has still never been seen twice.

It did not move the leaderboard - the four retrains all sit inside the 0.03 band
(§10). Training on more of the same did not help because the data was never the
missing piece: the agent was being scored on a prompt and a budget (§4), and no
weight file can change either.

### The two things the data got wrong

1. **The prompt was rebuilt instead of captured.** Until 2026-10-14 the system
   turn, the instructions block and the layout framing were reconstructed from
   prose, and all three were wrong on 102/102 examples: the harness passes
   `system.md` verbatim (placeholder included), section 5 is `## Instructions:`
   with different text, and the statement is printed unmodified. Diffing a
   returned trace's `source: system` / `source: user` steps caught it; both
   blocks are now pinned by sha256 and the export refuses to run if they drift.
2. **More prefixes from one task are not more data.** The 55-prefix round
   (2026-10-20) came from exactly three fastapi traces and moved nothing, so the
   mint pass was narrowed to resolved, diverse runs - the next round added 21
   prefixes and still landed inside the noise. Training on the same tasks again
   is where this line of work stops.

---

## 6. Trajectory collection: iterations 11-15

Purpose was not scoring; it was to harvest traces that a *resolved* task could
teach from. The gate: a run may mint a training row only when the task resolved
with a **non-empty** patch and is not already represented in SFT.

| iter | local | what it produced |
|---|---|---|
| 11 | 0/10 | nothing mintable - all failures were env or hidden-interface |
| 12 | 0/10 | nothing mintable |
| 13 | 1/10 | the first mint |
| 14 | 2/10 | shelf reached 3 traces; SFT + prefix55 → the iter14 dataset |
| 15 | 0/10 | pure training sample, gate held, shelf empty |

Examples of why the gate is strict: `requests_6644` was the one task that
resolved in the v27 run, and it **was already in SFT** - so a resolved task can be
worth zero new data. In the same run the other "resolved" result had an empty
patch. Two of ten rows, neither usable.

This is the bottleneck behind "the budget is the lever, data is the wall": at a
0-2/10 local rate, minting enough new traces to retrain is a multi-week loop.

---

## 7. Pacing: v28 and v29, and the arithmetic we had to retract

**v28** (2026-11-01, `v28-pace`, ten pinned tasks): **2/10 resolved**
(`rich_3676`, `rich_4077`), 6/10 non-empty, **4/10 with no edit at all - all four
ended at the clock** (273-276 s), not at the cap.

That run killed a number the log had been planning against. The recorded "15.6 s
per call" is a mean over a bimodal distribution:

- generation runs at **25-36 tokens/s**, so a normal call (40-300 thought tokens)
  costs **1.5-5 s**;
- the 11 calls in this sample that thought ≥1000 tokens held **804 s of the
  1,953 s of task time (41%)**, in single blocks of up to **136 s**;
- on the four no-edit tasks those blocks were **74%, 85%, 85% and 55%** of the
  clock.

The tasks were not "too slow to make 16 calls". They were making one two-minute
decision, and the clock took them mid-decision.

**v29** (2026-11-02) capped thinking at 1536 to cut those blocks. It worked
mechanically - largest single step 4,136 tokens / 136 s → ≤1,988 tokens, no task
spent 55-85% of its clock in one block - and it *cost the score*:

| | v28 | v29 |
|---|---|---|
| resolved | 2/10 | 1/10 (`rich_3676` lost) |
| non-empty patches | 6/10 | 7/10 |
| empty patches | 4/10 | 3/10 |
| calls / task-seconds | 166 / 1,953 | 185 / 2,316 |
| mean s per call | 11.8 | **12.5** (rose) |
| clock-outs | 4 | 5 |
| hidden | - | **0.08** |

The freed time did not come back: with thinking capped, the same tasks made more
calls at a *higher* cost per call, and five still ended at the clock. Hidden
0.08 is **0.04 below run 5** - the same adapter, the same config, only the cap and
the prompt changed. That is the cleanest controlled experiment in the whole
series, and it says: **do not starve the reasoning budget.**

---

## 8. v30: the rebuild that left the band

v30 (2026-11-03) changed six things at once, on purpose, copying the shape of the
public 0.18-0.24 bundles instead of our own failure census:

| knob | v29 (0.08) | v30 (0.17) |
|---|---|---|
| adapter | `main_lora` rank-8 via vLLM | none - `adapters/` absent, `LoRA off` |
| tool calls | 20 | 28 |
| clock | 4.5 min | 5.5 min |
| turns | 24 | 80 |
| command timeout | 120 s | 240 s |
| thinking | 1536 | 4096 |
| prompt | 14,818 B from our traces | 8,444 B from the public record |

Local read: **0/10 resolved, 9/10 non-empty patches, 4/10 clock-outs**, 222 calls
in 2,807 s, 12.6 s per call. So the local floor did **not** move - and the hidden
score went **0.08 → 0.17**, +0.09 ≈ 5 tasks, the largest step in seven attempts.

What the traces said about the nine patches that failed:

- **First edit lands late**: calls 26, 29, 4, 10, 13, 9, 2, 6, 3, 18 - median 11,
  against a prompt that asks for calls 4-6.
- **Nothing is verified**: `pytest` appears in **one trace of ten** (call 10 of
  `fastapi_15588`); the other nine submitted an edit they never ran.
- **A scratch file can be the whole patch**: `rich_4077` wrote `repro.py` at the
  repo root and submitted a 14-line patch containing only that file;
  `rich/file_proxy.py` was never touched.
- **A malformed call can eat a task**: `rich_4070` made 41 tool calls (under a
  28-call cap) of which **34** were the same `edit_file` whose `old_string` never
  arrived - `Invoking 'edit_file()' failed as the following mandatory input
  parameters are not present: old_string` - spent 280 of 330 s on them, never
  submitted.

Two predictions died here, both useful: removing the adapter did **not** make
calls faster (12.6 s/call vs 12.5 s), and the prompt that finally moved the score
was **smaller and built from other people's results**, not from our own failure
list.

---

## 9. v31: the surgical repair, and what it actually fixed

v31 (2026-11-04/05) changed exactly two prompt rules, from the v30 traces above.
Nothing else in the bundle moved: base model, 28 calls / 5.5 min / 80 turns /
240 s, thinking 4096. `prompts/system.md` 8,444 → 9,163 B.

- **Rule 8** (malformed calls): names the mechanism (the call was cut off and its
  **last** argument never arrived), demands a *shorter* retry (1-3 line anchor),
  and after a second failure forbids `edit_file` on that file for the rest of the
  task in favour of `write_file` with the whole file.
- **Rule 10** (scratch files): no scratch files in the repo at all; test with one
  `python3 -c "..."`, and if a file is created anyway, `rm` it in the next call.
- Cell E now counts both defects itself, so the run reports whether the fix
  landed.

Local read (2026-11-05, `eval_details_v31-patch-hygiene`):

| | v30 | v31 |
|---|---|---|
| resolved | 0/10 | **2/10** |
| malformed calls | 38 / 269 | **6 / 220** |
| scratch files in repo | 10 (6 tasks) | 7 (3 tasks) |
| clock timeouts | 4 | **2** |
| empty patches | 1/10 | 3/10 |
| mean s per call / task | 12.6 / 281 | **10.0 / 221** |

Per-rule verdict, task by task:

- **Rule 8 worked where it was aimed.** `rich_4070` - 35 malformed calls in v30 -
  made 29 calls, **0 malformed**, 11 edits and submitted 4,549 characters. It
  still failed, because the patch deleted 13 import lines from `rich/console.py`.
- **Rule 8 does not cover `write_file`.** All 6 remaining rejections are one task,
  `fastapi_15661`: six identical malformed `write_file` calls, 338 s, empty patch.
  The model moved the defect to the other writer.
- **Rule 10 did not hold.** `rich_3934` submitted `repro.py` again (same zero as
  v30); `fastapi_15589` wrote three and still timed out with 2,284 B of real
  patch. Both *ran* the file as their test and ran out of clock, so "`rm` it
  afterwards" is the wrong instruction - the file should be written to `/tmp`,
  where it cannot appear in the workspace diff at all.
- **Two tasks now pass**: `rich_3676` (28 calls, 1,762 B) and `rich_4077`
  (17 calls, 324 B on `rich/file_proxy.py`).

v31's score is the open question; the bands were written before the run:
**≥0.20** the fix paid, **0.14-0.20** neutral (within the 3-task noise), **≤0.14**
re-point at the v30 dataset version and re-measure.

---

## 10. What every arm had in common, and what that proves

1. **Weights are worth ≤0.03.** Five LoRA runs at one config scored
   0.10/0.13/0.12/0.10/0.12, and the local read did not move at all - 1/10 with the
   same single task resolved - between the 820-tensor and the 220-tensor file.
   Training again on the same data is not a lever.
2. **Starving thinking costs 0.04.** Run 5 → run 6 is a controlled A/B: same
   adapter, same config, 1536 instead of 4096.
3. **Prompt prose does not change call composition.** Six rewrites (iterations
   6-9, v28, v29, v30's prose) left first-edit call, read counts and milestone
   adherence where they were. The one prompt change that moved the score also
   changed five config values and shrank the prompt by half.
4. **The clock is the only hard stop.** The call cap is soft: `rich_4070` made 41
   calls under a 28-call cap, `fastapi_15023` 32. Cutting 28 → 24 would have
   changed neither.
5. **Wall-clock time is spent in single thinking blocks, not in many calls.**
   41% of v28's task time sat in 11 calls; capping them moved the time elsewhere
   instead of freeing it.
6. **The local read is a floor.** 0/10 locally scored 0.17; 2/10 (iteration 3, at
   30 minutes) was never submitted. A local A/B cannot resolve 0.03, which is why
   no submission has ever been gated on one.

## 11. The failure modes we paid for, ranked

| # | failure | example | cost |
|---|---|---|---|
| 1 | empty patch at the clock | v30: 4/10 tasks; `fastapi_15661` 338 s, nothing submitted | a whole task |
| 2 | one huge thinking block | v28 `fastapi_15280`: 2 blocks, 85% of the clock, no edit | a whole task |
| 3 | malformed-call loop | v30 `rich_4070`: 34 identical rejected calls, 280 s | a whole task |
| 4 | scratch file as the patch | v30 `rich_4077` (`repro.py` only), v31 `rich_3934` (same) | a whole task |
| 5 | imports deleted | v31 `rich_4070`: 13 import lines out of `console.py` | a whole task |
| 6 | hidden-interface guesses | iter 3: `RELEASE_NOTES_HEADER`, `httpx.Stream` | unavoidable |
| 7 | wrong message wording | iter 2: `must not contain newline characters` | unavoidable |
| 8 | whole-file regeneration | iter 6: 662,823-character rewrite | one task + a rule |
| 9 | invented files | iter 0/2: `scripts/release.py`, `scripts/prepare_release.py` | a whole task |
| 10 | env gaps in the sandbox | iter 3: `inline_snapshot`, `httpbin` fixtures | not ours |

## 12. What we have not tried

- **Rule 8 generalised to `write_file`.** Six of v31's remaining six rejected
  calls are that one hole. Cheapest known fix, one edit.
- **Scratch probes in `/tmp` instead of `rm` afterwards.** A path outside the repo
  cannot enter the workspace diff, so the rule needs no memory.
- **Anything tool-level.** The harness is fixed; we only control prompt + config.
  The sub-agent (`code_analyzer`) was measured as dead weight (8-15 calls against
  a 6-call cap, delegation in 7/10), and the skill experiment got **0 skill calls
  in 10 tasks** (v26, 1/10) - both were removed rather than tuned.
- **A smaller call cap (24).** Rejected with evidence, not taste: the cap does not
  enforce itself, so the number changes nothing.
- **New training data.** Blocked by the minting gate: 0-2 resolved per 10-task
  run, and resolved tasks are often already in SFT.

---

## 13. Where the numbers live

| question | file |
|---|---|
| every submission, ref and score | [`score_history.md`](score_history.md) |
| chronological evidence, run by run | [`iteration_log.md`](iteration_log.md) |
| how to submit, step by step | [`leaderboard_submission.md`](leaderboard_submission.md) |
| data plan and the decision rule | [`training_plan.md`](training_plan.md) |
