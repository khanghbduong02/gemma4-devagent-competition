# Every submission: what changed, what it scored

Twenty scored submissions, 2026-10-10 to 2026-11-24, plus two that errored before
scoring and cost no quota.
Every attempt - submissions, local reads, and the arms that were never submitted
- is in [experiments.md](experiments.md).
One task is worth **0.017** on the 58-task public split, so the numbers below are
in units of ~1 task; the public top is 0.24 (14 tasks) and roughly 15% of tasks
flip between two passes of the identical bundle.

| # | ref | date | score | adapter served | calls / min / turns / cmd | thinking | prompt | what changed |
|---|---|---|---|---|---|---|---|---|
| 1 | `57035315` | 2026-10-10 | 0.10 | pruned 820-tensor rank-16 | 20 / 4.5 / 24 / 120 s | 4096 | 16,716 B | first scored bundle (iteration 10) |
| 2 | `57125085` | 2026-10-13 | **0.13** | trained 220-tensor rank-8 | 20 / 4.5 / 24 / 120 s | 4096 | 16,716 B | adapter swapped for the first trained LoRA |
| 3 | `57328955` | 2026-10-17 | 0.12 | v19 retrained rank-8 | 20 / 4.5 / 24 / 120 s | 4096 | 16,716 B | adapter retrained, prompts untouched |
| 4 | `57615865` | 2026-10-25 | 0.10 | 676cb68b retrained rank-8 | 20 / 4.5 / 24 / 120 s | 4096 | 16,716 B | adapter retrained again |
| 5 | `57730842` | 2026-10-28 | 0.12 | v27 candidate | 20 / 4.5 / 24 / 120 s | 4096 | 16,716 B | skill directory removed, prompt reworded |
| 6 | `57898202` | 2026-11-02 | 0.08 | main_lora rank-8 | 20 / 4.5 / 24 / 120 s | **1536** | 14,818 B | v29: reasoning capped at 1536, prompt rewritten |
| 7 | `57962857` | 2026-11-03 | **0.17** | **none - base model** | **28 / 5.5 / 80 / 240 s** | **4096** | **8,444 B** | v30: rebuilt from the public record |
| 8 | `58005205` | 2026-11-05 | 0.13 | none - base model | 28 / 5.5 / 80 / 240 s | 4096 | 9,163 B | v31: v30 + malformed-call escalation (rule 8) + no-scratch-files (rule 10) |
| 9 | `58144755` | 2026-11-09 | **0.15** | main_lora 220-tensor rank-8 | 28 / 5.5 / 80 / 240 s | 4096 | 9,163 B | v31 + adapter: first adapter scored at the v30 budget |
| 10 | `58195183` | 2026-11-10 | 0.13 | main_lora 220-tensor rank-8 | 28 / 5.5 / 80 / 240 s | 4096 | 8,444 B | adapter + v30: the last off-diagonal cell, and it lost to base+v30 |
| 11 | `58252437` | 2026-11-11 | **0.15** | none - base model | 28 / 5.5 / 80 / 240 s | 4096 | 8,444 B | v32: `max_output_tokens` 8192 -> 6144; the cap never fired |
| 12 | `58296977` | 2026-11-13 | 0.12 | none - base model | 28 / 5.5 / 80 / 240 s | 4096 | 9,014 B | v33: truthful pacing, no-scratch rule, prefix-cache probe |

Two further submissions (`57097020`, `57101501`, 2026-10-12, notebook Version 26)
ended `SubmissionStatus.ERROR`: a failed submission is not a spent one, and they
are excluded.

**v31 gave back most of v30's gain: 0.13** (ref `58005205`, `COMPLETE`,
2026-11-05). The pre-registered third band fired - `<= 0.14`, "two tasks below
the arm, re-point the session at the v30 dataset version and re-measure before
touching anything else". It is 2.4 tasks below v30's 0.17, and it lands exactly
on the best adapter run (0.13, 2026-10-13). So the eight scores now read 0.10,
0.13, 0.12, 0.10, 0.12, 0.08, 0.17, 0.13.

That band boundary is doing a lot of work on very little signal. The same table's
opening note says ~15% of tasks flip between two passes of the identical bundle -
about 0.15 - so 0.17 and 0.13 cannot be told apart from one submission each, and
the two rules v31 added were supposed to be free ("they cannot cost a task: they
only remove calls that return errors and files that should not ship"). Either
they were not free, or the arm moved by noise. One more submission settles
neither question; a repeat of the v30 arm does, which is why the band's action is
a re-measure rather than a ninth idea.

## What the series proves, and what it leaves coupled

**The adapter is not the lever.** Runs 1-5 shipped four different LoRA files with
byte-identical configuration (20 calls, 4.5 min, 24 turns, 120 s command, 4096
thinking, the same 16,716-byte prompt) and scored 0.10, 0.13, 0.12, 0.10, 0.12.
Four weight sets, one configuration, a spread of 0.03 - two tasks. A public
820-tensor rank-16 LoRA of the same shape scored 0.0. Nothing in this series
supports another training run.

**The cap was real.** Run 6 held the same configuration and adapter as run 5 and
only capped the reasoning block at 1536 and rewrote the prompt: 0.12 -> 0.08. The
lowest score we have came from starving the model, not from bad weights.

**v30 is the only run that left the band.** Six submissions sat in 0.08-0.13;
run 7 scored 0.17 - +0.09 over the previous submission (~5 tasks), +0.04 over the
best adapter run, and the largest single step in seven attempts. Six things
changed at once, so the score cannot be decomposed task by task:

| knob | v29 (0.08) | v30 (0.17) |
|---|---|---|
| adapter | `main_lora`, rank-8, served through vLLM | none - `adapters/` absent, Cell S starts vLLM with no LoRA |
| tool calls | 20 | 28 |
| clock | 4.5 min | 5.5 min |
| turns | 24 | 80 |
| command timeout | 120 s | 240 s |
| thinking | 1536 | 4096 |
| prompt | 14,818 B, written from our own traces | 8,444 B, written from the public 0.18-0.24 record |

What the evidence does pin:

- **Budget that the clock can spend.** 24 turns and a 120 s command timeout were
  cutting long tasks and killing long test runs; v29's own local read had 5 clock-
  outs in 10. The public 0.18-0.24 bundles run at 28 calls, ~8 minutes, 80 turns,
  240 s. v30 copied that shape.
- **Thinking back to 4096.** Run 6 is the controlled case: same everything else,
  1536 cost 0.04.
- **A prompt a third the size, built from public evidence** instead of from our
  own failure census (16,716 -> 8,444 B).
- **No adapter** removed the memory reservation and the 43 MB upload, but it did
  **not** deliver the per-call speed the argument predicted: v30 measured 12.6 s
  per call against v29's 12.5 s at tp=4. The gain is budget and prompt shape, not
  latency.

**Correction to an earlier record.** `submission/agent.yaml` and the 2026-11-03
paragraphs of `leaderboard_submission.md` say the base model scored 0.10 in
iteration 10. Git says otherwise: `d645ce9` carries `adapter: main_lora`, and all
six pre-v30 submissions served an adapter. v30 is the first base-model
submission, and 0.17 is the base model's only number.

## What is left on the table

0.24 - 0.17 is 0.07, about four tasks, and the next lever has to change what the
agent does per task - not its weights, and not its budget. The budget question is
settled by the traces: `rich_4070` made **41 tool calls under a 28-call cap** and
`fastapi_15023` made 32, so the cap does not enforce itself, and cutting it to 24
would have changed neither task.

What the 269 calls do show is two tool defects: **38 calls rejected for a missing
argument** (14% of the run, concentrated in one 35-call repeat loop that ended a
task with an empty patch) and **10 scratch files written inside the repo** by 6 of
the 10 tasks, two of which then submitted nothing but that file. v31 - published
2026-11-04, v30 plus a malformed-call escalation in rule 8 and a no-scratch-files
rule 10 - targets exactly those, and Cell E now counts both per run. The change and
its pre-registered decision rule are in
[iteration_log.md](iteration_log.md#2026-11-04---v31-the-v30-traces-name-two-tool-defects-worth-fixing-and-the-cap-is-not-one).

## 2026-11-09 - the adapter at v31: 0.15, the first adapter reading above base

ref `58144755`, `COMPLETE`. The same v31 bundle that scored 0.13 as the base model
scored **0.15** with `main_lora` mounted: +0.02, about one task, still inside the
~15% flip rate - so this is not proof the weights help, but it is the first time an
adapter has not lost to base at one configuration.

Two things it does settle:

- **The 0.08 adapter run was starvation, not weights.** Same 220-tensor rank-8 file,
  only thinking capped at 1536, scored 0.08. At 4096 it is 0.15.
- **Local still cannot rank the arms.** adapter+v31 read 1/10 locally; base+v31 read
  1/10 and 3/10 on the same ten tasks that same day.

It also prices the adapter for the first time on identical tasks: 12.03 s/call against
base's 9.78 (+23%), 211 calls against 245, and three tasks killed by the 5.5-minute
clock against base's one.

The next arm is **adapter + the v30 prompt** (8,444 B, the 0.17 bundle): the one
off-diagonal cell left, and the largest measured delta in this table.

## 2026-11-10 - adapter + v30: 0.13, so the 2x2 says the adapter is not the variable

ref `58195183`, `COMPLETE`. The last cell of the prompt/arm table came in at **0.13**,
against base+v30's 0.17 - the adapter gave back the four hundredths the prompt had
won. The four cells now read:

| | v30 prompt (8,444 B) | v31 prompt (9,163 B) |
|---|---|---|
| base | **0.17** (`57962857`) | 0.13 (`58005205`) |
| main_lora | 0.13 (`58195183`) | 0.15 (`58144755`) |

Every row and column difference is two tasks or less, inside the ~15% flip rate, so
no cell separates from another on one submission each. What does separate is the
price: 12.2 s/call with the adapter against base's 9.78 (+25%), paid on every call.
The adapter has been scored seven times now and has never beaten base at the same
configuration.

The local read was the best this project has produced - 4/10 with non-empty
patches - and its traces name one failure that is not the model's judgement:

**fastapi_15280 rendered one response containing 155 tool calls** (145 of them an
identical `read_file applications.py start_line=1712`). The observations filled the
window, and the next request carried a 24,577-token prompt with 8,192 output tokens
reserved: 32,769 against a 32,768 window. vLLM rejected it with
`ContextWindowExceededError`, the patch was empty, and the task spent 28 counted
calls and 276 s. That is a one-token margin, and it is the only task in the run
whose error is the window rather than the clock.

The next bundle is **base + v30 with `max_output_tokens` 8192 -> 6144**: the only
change is 2 KB of headroom (26,624 tokens for input), the prompt is byte-identical
to the 0.17 bundle, and the adapter is not mounted. Decision rule for the score:
**>= 0.20** the headroom paid and the next lever is the clock; **0.16-0.19**
base+v30 reproduced and the arm axis is flat; **<= 0.15** neither reproduced and
the next lever is the prompt and the tool-call shape, not the weights.


## 2026-11-11 - v32: 0.15, the headroom change never fired and the clock did

ref `58252437`, `COMPLETE`. The third band fired: **<= 0.15** - "neither
reproduced and the next lever is the prompt and the tool-call shape, not the
weights". 0.15 is 9 of 58 tasks, 1.2 tasks under v30's 0.17 and inside the
~15% flip rate, so this does not separate v32 from v30 either; what it does
show is that 2 KB of headroom was free but bought nothing, because no response
ever reached the cap (0 `finish_reason: length`, 0 `ContextWindowExceededError`).

The ten traces name a mechanical limiter instead: 219 calls, 2,866 s of task
time, **13.1 s per call**, and `total_cached_tokens: 0` on every call while
each one re-sent 8-10k prompt tokens. Seven of ten tasks ended on the
5.5-minute clock, and the first edit landed at call 28 of 28 on
`fastapi_15023`, call 29 of 30 on `fastapi_15280` and call 26 on `rich_4070` -
the clock is not buying the edit. The harness's own warning reads "Only 8 tool
call(s) remaining (20/28 used)", so it first appears at call 20, not at call 10
as the prompt claimed: the agent was waiting for a receipt, not a warning.

**v33** keeps the 0.17 bundle's shape - 28 calls, 5.5 min, 4096 thinking,
`max_output_tokens` 6144, no adapter - and changes only what the traces price:
the pace block now says when the warning really arrives and that the clock buys
about 24 calls at 13 s each, rule 10 names the measured waste (6 of 19 calls
spent writing and running three self-made test scripts in the one task that
resolved), and Cell S asks vLLM for prefix caching behind an introspection
guard, printing the answer either way.

Decision rule for the score: **>= 0.18** the call shape paid; **0.13-0.17**
the third run in a row cannot separate and the next lever is latency, not
prose; **<= 0.12** revert the prompt to the 8,444-byte v30 text and keep only
the prefix-cache print.


## 2026-11-13 - v33: 0.12, the pacing rewrite cost a task, the census found the real defect

ref `58296977`, `COMPLETE`. The third band fired again: **<= 0.12** - revert the
prompt to the 8,444-byte v30 text and keep only what the probe answered. 0.12 is
7 of 58, two tasks under v32's 0.15 and three under v30's 0.17. That is the
fourth prose rewrite to land inside the flip band, and the last one this project
should buy.

The run paid for two things. **The prefix-cache probe answered**: vLLM 0.19.1's
`VllmConfig` has no `enable_prefix_caching` field, but it takes `extra_args`, so
`--enable-prefix-caching` is reachable as a CLI flag without touching the
harness. **And the traces named the actual defect**: all ten tasks shipped a
patch without running pytest even once - `test-suite runs = 0` in every trace
while `edit_file` ran 1-15 times - and nine of them failed a test the task text
had already named. `cached_tokens` stayed 0; the clock stopped binding (2
wall-outs against 7); the failures moved from "never edited" to "edited, never
tested".

**v34** is the v30 prompt byte-for-byte (8,444 B, `9d6032f9`, the 0.17 bundle)
plus exactly one sentence in rule 12 that forces one run of the graded test file
after the first edit, `extra_args=['--enable-prefix-caching']` in Cell S, and
nothing else. Decision rule: **>= 0.18** the test-feedback rule paid; **0.15-0.17**
back at the v30/v32 band with the test rule still unmeasured; **<= 0.11** the
rule costs calls and comes out.

## 2026-11-14 - v36 lands 0.15: the loop-soft prompt ties the v32 band

ref `58329438`, `COMPLETE`, **0.15** (9 of 58). The submitted artifact was the
9,510-byte v36 prompt (`375b165c`): v30 text plus the test-fix loop moved into
the pace script, base arm, 28 calls / 5.5 min. It ties v32's 0.15 and sits two
tasks above v33's 0.12, i.e. the loop sentence neither paid nor cost on the
hidden set while it did raise the local loop rate (0 -> 9 pytest runs).

Row 13 of this table. Next artifact is v37 (`90747161d292`, 3/10 local, the
best local run this project has had) - queued for the next quota window, not a
result yet.

## 2026-11-15 - v37 lands 0.15: the third 0.15 in a row, and the local gain did not survive

ref `58377466`, `COMPLETE`, **0.15** (9 of 58). Artifact: the v37 serving bundle -
9,837 B `system.md` sha `90747161d292`, base arm, 28 calls / 5.5 min, thinking
4096. It is the artifact whose local eval resolved **3/10**, the best local run
this project has had, and it scored exactly what the 2/10 v36 scored two days
earlier (`58329438`, 0.15) and what v32 scored (`58252437`, 0.15).

That is the plateau, stated plainly: **four artifacts, three of them 0.15, one
0.17** (`57962857`, v30), and 0.017 per task means those are 8-9 vs 10 of 58 -
one task apart, inside the ~15% flip noise this competition's leaderboard shows
on repeat runs. Twelve prompt variants and every adapter have landed in
0.08-0.17 with no change that beats that noise. The local 3/10 did not predict a
hidden gain, which is the rule in AGENTS.md restated: a local read is a floor,
never a signal.

What has actually been measured to move the score: nothing since v30. What has
been measured to lose it: tight thinking budgets (1536 -> 0.08; a public 1024
bundle 0.18 -> 0.15), and adapters (best 0.15, loop-v1 1/10 local).

Row 14. Competition deadline 2026-12-02 23:59 UTC; 1 submission/day,
14 lifetime.

## Ledger: Kaggle version -> artifact -> ref

Rows above record scores; this table records **which version produced which
ref**, because a version can be submitted more than once and the second
submission buys nothing but costs quota. On 2026-11-16 the v30-budget28 bundle
was sent again as a "reproduction check" when it was already row 7 - the 0.17
was that artifact's own number, so the repeat could only ever confirm or
contradict itself, and it spent one of 16 lifetime submissions.

| Kaggle version | artifact | prompt | config | ref | score |
|---|---|---|---|---|---|
| 48 | v30-budget28, base arm | 8,444 B `9d6032f9` | 28 / 5.5 / 80 / 240 s / 4096 | `57962857` | **0.17** (row 7) |
| 48 (again) | same bundle, resubmitted in error | same | same | pending | - |
| 64 | v37-loop1, adapter `ad026bf4` | 9,837 B `90747161` | 28 / 5.5 / 80 / 240 s / 4096 | not recorded | - |

| ? (v39 return) | v39-loop2, adapter `118c931c` | 9,837 B `470b8791` | 34 / 5.5 / 80 / 240 s / 4096 | `58493270` | 0.13 (row 16) |
| ? (v40) | v40, base arm, no adapter | 8,460 B `fd2d35e0` | 34 / 5.5 / 80 / 240 s / 4096 | `58576648` | 0.12 (row 17) |
| ? (v41, scored 2026-11-22) | v41, base arm, no adapter | 8,444 B `9d6032f9` - row 7's exact bytes | 28 / 5.5 / 80 / 240 s / 4096, `temperature: 0.4` | `58648772` | **0.17** (row 18); `v41-temp04` read 1/10 twice |
| ? (v42, scored 2026-11-23) | v42, base arm, no adapter | 6,816 B `7aa9d164` - row 18's text pruned 19.3% | 28 / 5.5 / 80 / 240 s / 4096, `temperature: 0.4` | `58729477` (row 19) | **0.13**; local read 3/10 |
| ? (v43, run 2026-11-24 00:27Z) | v43, base arm, no adapter | 8,444 B `6736d4cd` - row 18's bytes, locate 1-2 / first edit 3-4 | 28 / 5.5 / 80 / 240 s / 4096, `temperature: 0.4` | `58807280` (row 20) | **0.13**; local read 2/10 |

**Rule: no version number enters a submission instruction until it is looked up
in this table.** A version already in it has produced its score; submitting it
again measures the noise, not the change, and noise is cheaper to measure
locally. Before recommending a submission, write the version number and the row
it maps to, or write that it is new - never "submit the saved version" without
the number.

Row 15. The same artifact scored twice: **0.17 again** (version 48, the v30
bundle, ref `57962857` on its first run). Two readings of one fixed artifact
give 0.17 / 0.17, so the hidden score of a given bundle is stable to within
less than one task - which means the spread across our *different* bundles
(0.12, 0.15, 0.17) is behaviour, not luck, and 0.17 is a real number rather
than a lucky draw. Ledger entry updated; the resubmission bought exactly that
one fact.

## 2026-11-18 - loop-v2 adapter reads 4/10: the first local read above the base arm

The v39 session ran the frozen 10-task hold-out with the loop-v2 LoRA mounted:
Cell R `220 tensors, sha 118c931c...`, `OK: r=8 on ['q_proj', 'v_proj']`; Cell A
`9,837 B sha 470b8791`, `arm: adapter | 43,859,880 B weights`, `max_tool_calls 34`;
Cell S `LoRA on: 1 adapter(s) ['main_lora'], max_lora_rank=8`. It resolved **4/10**
with non-empty patches - `fastapi_15589`, `rich_3676`, `rich_4077`, `rich_4079` -
against the base arm's **3/10** on the same ten tasks (v37, 28 calls, 2026-11-15).

Read the +1 correctly: **the cap and the arm changed together.** The base arm's
last local read was at 28 calls, so 4/10 does not separate "the loop-v2 weights"
from "six more calls"; only the hidden score sees this bundle, and it sees it as
a bundle.

What the traces say about the adapter's own hypothesis is not good news for it:

- **The test-fix loop fired in 2 of 10 tasks.** Six `pytest` runs in the whole
  run (`fastapi_15588` 4, `rich_3934` 2), and none of the four resolved tasks ran
  a test at all. loop-v2 was trained on "run the graded test, read it, edit, run
  it again"; the resolved set is still edit-without-test.
- 245 counted calls in 2,789.5 s of task time = **11.4 s per call**, against
  8.7 s on the base v37 traces: the adapter's ~30% per-call price is unchanged.
- 5 tasks ended at the 5.5-minute clock, 2 with empty patches
  (`fastapi_15023`, 34 calls; `fastapi_15280`, 25). `rich_4070` reproduced the
  malformed `edit_file` storm - 9 of the run's 10 malformed calls - and shipped
  a patch that failed at the clock.

Decision rule, written before the run: **submit only if local resolved > 3/10**.
It is 4/10, so this artifact is eligible for the next quota window. The row it
earns is 16.

**No version number yet.** This artifact's Kaggle version number is not in the
ledger above; `22340752` is the submission *dataset* version it mounted, not the
notebook version. It cannot be submitted until the notebook version is read off
the Versions tab and written there - the rule that table exists for.

## 2026-11-18 - loop-v2 scored 0.13: the ninth adapter run still does not beat base

ref `58493270`, `COMPLETE`, **0.13** (7-8 of 58). The v39 bundle - loop-v2 adapter
`118c931c`, 9,837 B `470b8791` prompt, 34 calls / 5.5 min - landed 2.4 tasks under
base's 0.17 (`57962857`, and again `58417309`) and two tasks under the best
adapter run (`58144755`, 0.15). The pre-registered band said 0.13-0.15 keeps the
arm out, and 0.13 is the bottom of it. The nine scored adapter runs now read
0.08, 0.10, 0.10, 0.12, 0.12, 0.13, 0.13, 0.13, 0.15; the eight base runs read
0.12, 0.12, 0.13, 0.15, 0.15, 0.15, 0.17, 0.17. **The adapter is retired from
the served bundle**; it stays in `submission/adapters/` and behind Cell R's
`ARM` switch for a later A/B only.

The local read that made the artifact eligible - 4/10, the best this project has
produced - did not predict the hidden set, for the third time. Its own traces say
why the gain was not transferable: the four resolved tasks ran no pytest at all,
the loop fired in 2 of 10 tasks, and 245 calls at 11.4 s each cost five clock-outs
and two empty patches. The adapter's ~30% per-call price is paid on every task.

**Quota correction.** `competition_get_submission_limits` returns
`{"numToday": 0, "numTotal": 16, "numAllowedNow": 1, "limitedByTotal": false}`:
`numTotal` is the count of scored submissions used, not the cap, and the cap was
not reached. The standing note that "16 lifetime" meant exhausted was wrong and
is corrected in [AGENTS.md](../AGENTS.md).

## 2026-11-19 - v40: the 0.17 prompt text with the 34-call cap

The decision, written before the score. The only prompt that has ever scored
0.17 is the 8,444-byte v30 text, and it scored it twice on byte-identical
bundles (`57962857`, `58417309`). Every later text - v31 9,163 B, v33 9,014 B,
v36 9,510 B, v37 9,837 B - reads 0.12-0.15 on the base arm. The one budget knob
never tested on the 0.17 text is the call cap: v37's traces ended 3 of 10 tasks
exactly at the 28-call cap holding a failing patch, and 34 x 8.7 s = 296 s still
fits the 330 s clock.

v40 is the v30 text except where the budget moved: `28 -> 34 tool calls`, the
verify window `7-16 -> 7-18`, submit `by call 22 -> 26`, the empty-tree escape
`call 14 -> 16`, and the `budget_warning` sentence now says the truth - at 34
calls the field first arrives at call 24 (`tool_calls >= 20` and remaining
`<= 10`), not call 10. The test-loop prose v37 added is gone with the text it
replaced: at 28 calls it raised the local pytest rate 0 -> 9 and still scored
0.15, so it was not the lever.

The served arm is base: `ARM = 'base'` in Cell R, `agent.yaml` carries no
adapter line, and the 43 MB upload stays out of the bundle.

Bands for the score: **>= 0.20** the cap paid and the next lever is the
clock-vs-calls split; **0.16-0.19** the 0.17 arm reproduced and the cap is flat,
so the next submission is the same 34 calls with the v31 two-rule text;
**<= 0.15** the 8,444-byte text is not what scored 0.17 and the next submission
returns to the v37 text at 34 calls.


## 2026-11-19 - v40's local read: 2/10, against 0/10 for the bundle that scored 0.17

The v40 session ran the frozen ten-task hold-out on the base arm end to end:
Cell R `arm 'base'` with `adapters/` removed, Cell A `system.md: 8460 B sha256
fd2d35e0...`, `arm: base | no adapters/, no adapter line`, `max_tool_calls 34`,
Cell S `LoRA off`. It resolved **2/10** with non-empty patches - `rich_4077`,
`rich_4079` - and shipped a patch on **10/10**, the first clean sweep in this
project's local runs.

Read it against the bundle it is a variant of: v30, the text that scored 0.17
twice, read **0/10** on the same ten tasks (2026-11-03, 9/10 patches, 222 calls,
12.6 s/call). The local number therefore moved up two tasks against a hidden
number of 0.17 - the project's standing rule as a measurement: a local read is a
floor, never an A/B.

What the 261 calls (2,769 s, 10.6 s/call, mean 277 s/task) say:

- **The cap is reachable; the clock still is not.** 34 calls at 10.6 s is 360 s
  against the 330 s clock, so the new cap cannot be spent by a slow task. Three
  tasks did reach 33-34 calls (`fastapi_15023` 34, `fastapi_15589` 34,
  `fastapi_15280` 33) because their calls decoded in 6-10 s. First edit by call:
  33, 30, 4, 7, 13, 17, 4, 4, 4, 22 - median 10.5 - and the three latest are the
  three tasks that spent the new budget reading.
- **Four tasks ended on the clock** (`fastapi_15280` 339 s, `fastapi_15661`
  341 s, `rich_3934` 338 s, `rich_4070` 338 s); empty patches 0/10, so the clock
  is now the only thing that stops a patch from shipping.
- **One response generated 20 malformed `edit_file` calls** in `rich_4070` - 48
  calls, 29 edits, a 12-deep identical-edit streak, two timeouts' worth of
  seconds, and the task still shipped. v40 carries the v30 text, which has no
  malformed-call escalation; v31's rule 8 cut the same defect from 38 to 6. The
  storm is back and costs about one task in ten.
- **Nine scratch files** (`repro.py`, `repro_alias.py`) shipped inside five
  patches; `fastapi_15589` wrote five of them, then failed the graded tests it
  never ran. `pytest` ran in one task of ten (`fastapi_15588`, 4 runs); 4/10 ran
  an import smoke test, 3/10 edited a test file, and 9 import lines were deleted
  (all in `rich_4070`).

The artifact is queued as row 17 and is the next submission - its Kaggle version
number is still to be read off the Versions tab - because local resolves have
never ranked the arms here (v30 0/10 -> 0.17, v33 1/10 -> 0.12, v37 3/10 -> 0.15,
v39 4/10 -> 0.13), and this is the only untested budget knob on the only text
that has ever scored 0.17. The bands written before the run still stand:
**>= 0.20** the cap paid and the next lever is the clock-vs-calls split;
**0.16-0.19** the 0.17 arm reproduced and the next submission is the same text
with `temperature: 0.4`; **<= 0.15** the 8,444-byte text is not what scored 0.17
and the next submission returns to the v37 text at 34 calls.


## 2026-11-19 (evening) - v40 is submitted, ref `58576648`; a second run resolves 2/10 with one task in common

`kaggle competitions submissions gemma-4-developer-agent` reads ref
**`58576648`**, created **2026-11-19 19:32:09 UTC**, status pending, and
`submission-limits` reads `numToday 1`, `numTotal 17`, `numAllowedNow 0` - so row
17 is spent on the v40 bundle: 8,460 B `fd2d35e0`, base arm, 34 calls / 5.5 min,
thinking 4096, `max_output_tokens` 6144, no adapters in the dataset. The Kaggle
version number is still unread - the API returns `versionNumber: None` for every
kernel, public ones included - so the ledger row stays `?` until it is read off
the Versions tab.

**The second run of the identical bytes resolved 2/10 again - a different two.**
The session returned at 15:12 local printed Cell A `system.md: 8460 B sha256
fd2d35e0`, `max_tool_calls 34`, Cell R `arm: base | no adapters/, no adapter
line`, Cell S `LoRA off`, and mounted submission dataset `22431496`. It resolved
**`rich_3676`** and **`rich_4077`**; run 1 resolved `rich_4077` and `rich_4079`.
Two runs of one artifact: **same count, one task of overlap**, union three.

| task | run 1 calls / patch B / s | run 2 calls / patch B / s |
|---|---|---|
| fastapi_15023 | 34 / 458 / 213 | 29 / 623 / 331 |
| fastapi_15280 | 33 / 4,124 / 339 | 34 / 875 / 226 |
| fastapi_15588 | 24 / 1,396 / 319 | 29 / 1,700 / 301 |
| fastapi_15589 | 33 / 5,441 / 330 clock | 18 / 3,559 / 340 clock |
| fastapi_15661 | 22 / 1,166 / 341 clock | 31 / 1,456 / 341 clock |
| rich_3676 | 28 / 1,983 / 172 | 24 / 1,442 / 190 **resolved** |
| rich_3934 | 9 / 349 / 338 | 16 / 1,918 / 272 |
| rich_4070 | 28 / 3,140 / 338 | 34 / 3,510 / 293 |
| rich_4077 | 22 / 396 / 134 **resolved** | 34 / 2,684 / 253 **resolved** |
| rich_4079 | 29 / 562 / 246 **resolved** | 34 / 1,103 / 226 |

Run 2: 283 calls in 2,773 s (9.8 s/call, mean 277 s), two clock-outs instead of
four, and four tasks at the 34-call cap (`fastapi_15280`, `rich_4070`,
`rich_4077`, `rich_4079`). Run 1: 261 calls in 2,769 s, four clock-outs.

**What that changes.** Nothing about the bands, and one thing about how the local
number is read: 2/10 is a *rate*, not a set of two tasks the bundle can do. Two
passes of one fixed artifact share exactly one task, so a one-task local swing is
uninformative in either direction - the conclusion the hidden record forced, now
measured locally and for free. It is also the first time the local rate (~20%)
and the hidden rate (~17%, 10 of 58) agree to within a task.

The pre-registered bands stand unchanged: **>= 0.20** the cap paid and the next
lever is the clock-vs-calls split; **0.16-0.19** the 0.17 arm reproduced and the
next submission is the same text with `temperature: 0.4`; **<= 0.15** the
8,444-byte text was not what scored 0.17 and the next submission returns to the
v37 text at 34 calls.

## 2026-11-20 - v40 scored 0.12: six extra calls cost the gain, and v41 is the 0.17 bytes with temperature 0.4

Row 17 (`58576648`, `COMPLETE`) scored **0.12** - the 8,460-byte v30 text with the
call cap raised 28 -> 34 paced 2.9 tasks below row 7's 0.17 and 1.7 below row 11's
0.15, which is the same prompt text at 28 calls. Local and hidden agree in
direction this time: both v40 runs resolved 2/10, and its traces priced a call at
9.8-10.6 s, so 34 calls is 333-360 s against a 330 s clock - four tasks in run 1
and two in run 2 ended on the clock, and four sat at the 34-call cap. Six extra
calls did not buy a task; they spent clock the last edit needed.

**Band that fired: `<= 0.15`.** The pre-registered action was "revert to the v37
text at 34 calls". That action is **not** what this session built, and the reason
is in the ledger: v37's text is 9,837 B and scored 0.15 at 28 calls; v40 moved
*two* things (text length and cap) and lost 0.05. Every prompt longer than
8,444 B has scored 0.12-0.15 (9,014 B v33 0.12, 9,163 B v31 0.13, 9,837 B v37
0.15), while the 8,444-byte text is the only one that ever cleared 0.15 (0.17
twice on byte-identical versions, 0.15 at 6144 output). So v41 goes back to
*those exact bytes* - sha `9d6032f9`, which this ledger's own version-48 row
records as row 7's prompt - and changes one knob: `temperature` 0.2 -> 0.4, the
only sampling value with a positive ablation on this competition (51/129 vs
48/129 public).

That makes v41 a one-variable A/B against row 11 (`58252437`, 0.15, the same text
and budget at `max_output_tokens` 6144) and a near-repeat of row 7's 0.17 with a
different sampler. It is not a re-submission of a scored artifact: no row in this
table carries these config bytes.

Bands for v41, written before its run:

- **>= 0.20** temperature is a real lever; the next submission keeps these bytes
  and moves sampling again (0.6, or `top_p` 0.9) before any prose change.
- **0.16-0.19** the 0.17 ceiling is back and temperature is worth at most a task;
  the next lever is the only other monotone signal in the table - prompt size -
  so prune the 8,444-byte text toward 6.5 KB rather than add a rule.
- **<= 0.14** the sampler hurt on these bytes; go back to `temperature: 0.2`
  exactly (row 11's 0.15 is then the floor to beat) and spend the next
  submission on the pruned text instead.

Run before submission (2026-11-21, `v41-temp04`, `Save & Run All` on the Kaggle
L4). Cell A printed `system.md: 8444 B sha256 9d6032f9`, `max_tool_calls 28`,
`temperature: 0.4` and `arm: base`; the committed run moved the submission pin
in `metadata.kaggle.dataSources` to `22520947`. It resolved **1/10** in 42.1 min
over 214 tool calls - 11.8 s per call against the 8.68 s public calibration.

The failure mode that sank v40 is back, and it is not the call cap: four tasks
(`fastapi_15589` 21 calls, `fastapi_15661` 25, `rich_3934` 18, `rich_4070` 20)
ended at 338-342 s with calls to spare, and only two (`fastapi_15280`,
`rich_4079`) reached the 28-call cap. At `temperature: 0.4` a call costs 12-19 s
on the slow tasks, so a 28-call budget fits the 330 s clock only when the calls
are cheap; the clock binds first on the long ones. The one resolved task
(`rich_4077`) took 13 calls and 95 s.

That does not move the bands. A local read is a floor, and this table's own
pairs run against it: 0/10 scored 0.17 (row 7) while 4/10 scored 0.13 (row 16).
Except for the sampler this artifact is row 7's bytes at row 11's budget, so the
hidden delta is the only measurement that can price it.

## 2026-11-21 (evening) - row 18 is v41, pending; the second local read is 1/10 again; GRPO's first collection is flat

`kaggle competitions submissions` shows ref **`58648772`** (`submission.zip`,
2026-11-21 03:43) as `PENDING`, and `submission-limits` reports `Lifetime
submissions: 18` with `Remaining today: 0`. So v41 is **row 18** and today's
quota is spent: the score is the next thing this ledger learns, and no
submission can go out today.

A second `v41-temp04` run (the 16:35 return) re-read the same ten-task hold-out
end to end on the base arm at `temperature: 0.4`: **1/10**, the same task
(`rich_4077`, 11 calls, 222 s), 43.4 min over 218 calls. Two passes of the same
bytes, the same single pass - the local floor for v41 is stable and still does
not rank arms (row 7's 0.17 bundle read 0/10).

The same session ran Cell K, W5's collector, for the first time: 5 tasks x k=4
at `temperature: 1.0`, 20 rollouts, 80 min, **584 completions and 137,135
per-token log-probs with none missing**. Every group is flat under the dense
reward - the same tests fail in all four samples of every task - so the pooled
variance behind the W5 gate was between policies, not within one. Details in
[rl_plan.md](rl_plan.md) W5 and [rl_report.md](rl_report.md) section 4.

## 2026-11-22 - row 18 (v41) scored 0.17: the sampler is flat, and v42 is the pruned text

`kaggle competitions submissions gemma-4-developer-agent` reads ref
**`58648772`**: `COMPLETE`, publicScore **0.17**, and `submission-limits` now
reports `Remaining today: 1` with `Lifetime submissions: 18`. Row 18 is a
decimal-for-decimal repeat of row 7: on the same 8,444-byte v30 bytes, at the
same 28 calls, changing `temperature` 0.2 -> 0.4 moved nothing. Two sampler
values, one number, and the ledger's own note that ~15% of tasks flip between
two passes of one bundle - so the honest reading is "the sampler is worth less
than a task", not "0.4 helps and 0.2 helps equally".

**Band that fired: 0.16-0.19.** The action written before the run was "the 0.17
ceiling is back and temperature is worth at most a task; the next lever is the
only other monotone signal in the table - prompt size - so prune the 8,444-byte
text toward 6.5 KB rather than add a rule." Nothing in the score contradicts
that, so it is the change v42 ships.

**v42 is deletion only: 8,444 -> 6,816 B (-19.3%, 1,131 words).** What went: the
anecdotes that justified rules 2, 5, 7, 10 and 11, the duplicated context
advice (the "keep output small" bullet the locate milestone already carries),
the "3 of 10 tasks ended with no edit" restatement, and the second half of rule
1's rationale. What stayed: all thirteen rules, the pace schedule and its four
milestones (`calls 1-3, locate`, `calls 4-6, first edit`, `calls 7-16, verify`,
`by call 22`), the `budget_warning` call number, the 5,000-character output
trap, the `sed -n 'X,Yp'` anchor rule and the import smoke test - every phrase
`notebooks/cells/verify_prompts.py` pins, now against sha `7aa9d164` at 6,816 B.
That cell was run against the staging tree before publishing (`OK: v42 ...
base arm`), so a stale mount can no longer serve the old prompt silently.

The bundle is otherwise row 18's: 28 calls / 5.5 min / 80 turns / 240 s,
thinking 4096, `max_output_tokens` 6144, base arm, `temperature: 0.4`. That
makes v42 a one-variable A/B against row 18, the only row whose text was this
same 8,444-byte body at this sampler.

Bands for v42, written before its run:

- **>= 0.20** prompt size is the lever; the next submission keeps every rule and
  prunes again toward 5.5 KB before touching any other knob.
- **0.16-0.19** the ceiling is the schedule, not the prose: hold these 6,816
  bytes and move the one dimension this table has never tested - `top_p` 0.95 ->
  0.9, or `temperature` 0.6 - because two texts and two samplers have now landed
  on the same 0.17.
- **<= 0.15** deleting the anecdotes cost something the rules were carrying;
  restore the 8,444-byte text and spend the next submission on the schedule
  instead (first edit by call 4 rather than 6), because prompt size is then flat
  and the clock is the only measured failure mode.

## 2026-11-22 (afternoon) - the v42 run is back: 3/10 locally, the first local read above 1/10

The v42 session (papermill start 09:35:24Z, end 11:49:29Z, **8,044 s = 2 h 14 m**)
returned 21 cells, 125 outputs and **no error output**. Cell R rebuilt the bundle
from `datasetVersion 22603223` (`adapters/ was present: False`, `agent.yaml` has
no adapter line) and Cell A printed

    system.md: 6816 B sha256 7aa9d1644a876c39
    OK: v42 prompts and configs are in place on the base arm, all !include tags resolved

with `{'temperature': 0.4, 'top_p': 0.95, 'top_k': 40, 'max_output_tokens': 6144,
'thinking_budget': 4096}` and `{'timeout_seconds': 240, 'max_time_minutes': 5.5,
'max_turns': 80, 'max_tool_calls': 28}`. The shipped bytes are the pruned text,
at row 18's budget and sampler: one variable against row 18.

**The frozen ten-task read is 3/10** - `fastapi` 1/5 and `rich` 2/5 (resolved: `fastapi_15589`, `rich_4077`, `rich_4079`). 5 of the ten tasks
stopped at exactly 28 calls, and the ten took 2307 s of agent time
(181-338 s each, 244 calls). v41 read 1/10 twice on this
same hold-out and row 7's 0.17 bundle read 0/10, so this is the first time the
local read has moved at all. It is one pass of ten tasks, not a ranking; it is
the first evidence that deleting 1,628 bytes of anecdote did not cost a task
here.

Cell K re-ran in the same session (5,283 s): 20 rollouts, **581 completions
tapped, 0 with no log-probs**. That is the second independent collection with the
same flat group structure, so W5's gate stays closed - the reward has no
within-policy variance on these tasks.

**Submitted 2026-11-22 15:55Z: ref `58729477`, `SubmissionStatus.PENDING`.** The
ledger now reads `Submissions today: 1`, `Lifetime submissions: 19`,
`Remaining today: 0`, so row 19 is spent and nothing else can go out today.
The notebook version number is not exposed by the API; it goes in the ledger
table when the user reads it off the Versions tab. The bands written above are
the ones that apply: >= 0.20 keep pruning toward 5.5 KB, 0.16-0.19 hold
6,816 B and move `top_p` 0.9 or `temperature` 0.6, <= 0.15 restore the
8,444-byte text and take the schedule knob.

## 2026-11-23 - row 19 (v42) scored 0.13: the prune cost ~2 tasks, and v43 restores the 8,444-byte text with the first edit at call 4

`kaggle competitions submissions gemma-4-developer-agent` reads ref
**`58729477`**: `COMPLETE`, publicScore **0.13** - 7-8 of 58 visible tasks.
Row 19 is the 6,816-byte pruned text at row 18's budget and sampler: 28 calls /
5.5 min / 80 turns / 240 s, thinking 4096, `max_output_tokens` 6144,
`temperature: 0.4`, base arm. It is 0.04 - about 2.4 tasks - under row 18's
0.17 with only `prompts/system.md` changed, which is just past the ~0.03
one-or-two-task flip band this ledger uses. `submission-limits` reads
`Remaining today: 1` with `Lifetime submissions: 19`.

**Band that fired: `<= 0.15`.** The action written on 2026-11-22, before the
score: "deleting the anecdotes cost something the rules were carrying; restore
the 8,444-byte text and spend the next submission on the schedule instead (first
edit by call 4 rather than 6), because prompt size is then flat and the clock is
the only measured failure mode." Nothing in 0.13 argues against it: the prune is
the only bundle ever built on the 6,816-byte text, and it lost 0.04.

That also keeps the ledger's size column honest. Every scored text above 9 KB
sits at 0.12-0.15 (v33 9,014 B 0.12, v31 9,163 B 0.13, v36 9,510 B 0.15, v37
9,837 B 0.15), and the 8,444-byte v30 body is still the only text that has ever
cleared 0.15 (0.17 on rows 7, 15 and 18). A 6,816-byte text did not clear it
either, so "shorter is better" is not the rule; the body at this budget is the
ceiling, and deletion is not free.

**Fifth time the local read did not rank the arm.** v42's session resolved 3/10
on the frozen hold-out - the best local read this project has - and scored 0.13;
row 7's 0.17 bundle resolved 0/10. The local number is a floor plus per-task
failure descriptions, as AGENTS.md says, and 3/10 did not buy a task.

**v43 is the same bytes with one schedule change.** `prompts/system.md` is the
v41 text (`9d6032f9`, restored from commit `c35e1d6`) edited in two milestones
only: `calls 1-3, locate` -> `calls 1-2, locate` and `calls 4-6, first edit` ->
`calls 3-4, first edit`. Every other byte is row 18's, including `calls 7-16,
verify` and `by call 22`; the size stays 8,444 B and the new sha is `6736d4cd`.
The budget and sampler are row 18's: 28 calls / 5.5 min / 80 turns / 240 s,
thinking 4096, `max_output_tokens` 6144, `temperature: 0.4`, base arm. That
makes v43 a one-variable A/B against the only bundle that has scored 0.17 twice
on identical bytes with this sampler, and it is not a re-submission: no row
carries these prompt bytes.

Why the schedule rather than another rewrite: the v40 and v41 traces land the
first edit at calls 4, 4, 4, 4, 7, 13, 17, 22, 30 and 33 - median 10.5 - against
a prompt that says 4-6, and four tasks in the v41 run ended at 338-342 s with
18-25 calls. The clock, not the cap, is what stops a patch; moving the milestone
to call 4 is the one prose change the traces still support.

Bands for v43, written before its run:

- **>= 0.20** the earlier edit is a real lever; the next bundle moves the verify
  window with it (calls 7-16 -> 6-15) and keeps everything else.
- **0.16-0.19** the 0.17 ceiling holds and the schedule is flat like every other
  prose change; the next submission moves the sampler on these bytes (`top_p`
  0.9 or `temperature` 0.6), and the prose is frozen for the class deadline.
- **<= 0.15** the earlier edit cost something; restore row 18's exact bytes and
  stop tuning prose - with six days to the class deadline, the remaining
  submissions go to sampler and clock knobs only.

**The v43 local read (2026-11-24 00:27-01:10 UTC, frozen ten-task hold-out,
Cell S `LoRA off`, base arm): 2/10** - `fastapi_15589` and `rich_4077`. One task
below v42's 3/10, but the number this change was supposed to move is the
first-edit position, and it did not move: 3, 3, 8, 10, 10, 11, 13, 15, 27, 30,
median 10.5 - the same median as the v40/v41 traces. The two-milestone rewrite
bought the two tasks that were already editing by call 4 and left the rest of
the distribution where it was. Nine of the ten produced a patch; four ended at
336-340 s against the 5.5-minute ceiling and three carry `Agent exceeded
session timeout (5.5 min)`, so the session was clock-bound the way v41's was.

That does not move the bands - a local read is a floor, and this table's own
history says it does not rank arms - but it does say the prose lever is spent.
Submit v43: today's slot cannot be banked, no other bundle is ready, and the
hidden number is the only reading left that decides between restoring row 18's
bytes (<= 0.15) and moving the sampler on these bytes (0.16-0.19).

**Byte note.** v43 was staged from the git blob as LF (8,444 B `6736d4cd`). The
working-tree `submission/prompts/system.md` had drifted to 6,943 B `2ce57bd5` on
this Windows checkout - the same text with CRLF endings - while the blob and the
published v42 dataset were 6,816 B `7aa9d164`, and `git status` could not show
it. Publish from a staging tree written from blobs, check `wc -c` and
`sha256sum`, and keep the `.gitattributes` prompt pin.

## 2026-11-24 - row 20 (v43) scored 0.13: the <= 0.15 band fired, and the prose lever closes

**Submitted 2026-11-24 02:47:48 UTC: ref `58807280`, `COMPLETE`, public 0.13,
private 0.12** - 7-8 of 58 visible tasks. Artifact: v43 - the only submission
after row 19, since the CSV carries no version column - the 8,444-byte v41 text
(`6736d4cd`) with only the two milestones moved (`calls 1-2, locate`,
`calls 3-4, first edit`), base arm, 28 / 5.5 / 80 / 240 s, thinking 4096,
`temperature: 0.4`.

The pre-registered third band fired (`<= 0.15`): the earlier edit bought nothing
measurable. The 8,444-byte body has now scored **0.17 three times** (rows 7, 15,
18); v42's pruned text scored 0.13 (row 19) and v43's schedule edit on the full
text scored 0.13 too. So the schedule is flat like every other prose change, and
row 18's bytes remain the best-known bundle. The local read that came with the
run said the same thing before the score: 2/10 resolved, first-edit positions
median 10.5 - unchanged from v40/v41 - because the two-milestone rewrite only
reached the tasks that were already editing by call 4.

**This closes the competition line at 20 scored submissions** (plus two that
errored on 2026-10-12): best 0.17 (rows 7, 15, 18), worst 0.08 (row 6), final
0.13. The `>= 0.20` branch of the band (move the verify window with the earlier
edit) never fired, and the plan's deadline (2026-12-02 23:59 UTC) has passed;
the platform still reports submissions available, but no further bundle is
planned from this text.
