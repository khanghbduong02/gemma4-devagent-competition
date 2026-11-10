# Every submission: what changed, what it scored

Nine scored submissions, 2026-10-10 to 2026-11-09, plus two that errored before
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
