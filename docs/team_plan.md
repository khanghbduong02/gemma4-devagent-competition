# Team plan: four people, four levers, one submission a day

**v4, 2026-10-14.** v1 parked GPU hours on CPU work; v2 was organised by job
function. This version gives **each person one thing to improve**: the prompts,
the training (data + recipe + adapter), the harness around the model, or the
measurement itself. Three of the four change the build and take turns at the
daily submission; the fourth owns the scoreboard that says which change was real.

Every number here is either from this repo (re-measured where marked) or from a
Kaggle page quoted in section 9.

## 0. Start here, in plain language

**The gap.** Ours is **0.13**; the best teams are at **0.24**. That is about
**six or seven tasks** out of roughly sixty, and it is the whole game.

**The two resources, and which one is scarce.**

| | What it is | How much we have |
|---|---|---|
| **Computer time** | each person's own Kaggle account gets about **30 hours a week** of fast GPU time | 4 accounts = about **120 hours a week** |
| **Real scores** | the *team* may send **one answer per day**, and each answer takes hours to be scored | about **7 scores a week** - the scarce thing |

So nobody needs to worry about wasting computer time. What we must not waste is
the **one shot a day**: each submission should carry exactly one person's change.

**Who does what: one person per lever.**

1. **Prompts owner** - owns *how we tell the helper what to do*: the instruction
   file, the pacing rules, and the sampling settings. Their question: "does the
   helper spend its 20 actions better?"
2. **Training owner** - owns *everything that decides what the model learns*:
   the examples we train on, the training recipe, and the shipped adapter file.
   Their question: "is the model itself getting better at this?"
3. **Harness owner** - owns *everything around the model*: the tool list, the
   action/time limits, the serving and memory settings, and the rehearsal that
   checks the package before it is sent. Their question: "is the environment
   giving the helper a fair chance?"
4. **Measurement owner** - owns *whether we can tell a change was real*: the
   fixed practice test, how noisy it is, the ledger, and the submission process.
   Their question: "is the number we are about to trust actually trustworthy?"

**The one rule that makes this work.** Four people changing four things at once
would make the daily score meaningless - we would never know which change did it.
So: everyone works on their own copy, and the **submitted build always differs
from the last submitted build by exactly one person's change**. The daily shot
rotates: prompts one day, training the next, harness the next, then round again.
Everyone still works every day; only the *submission line* is serial.

**The daily rhythm.** Evening: your change is finished, has its 10-task scored
run (the fixed practice test), and is ready. Morning: the day's build goes out as **one**
submission - the Measurement owner sends it and records the fingerprint and the
platform reference. When the real score comes back, compare it to the rule in
[training_plan.md](training_plan.md) and write down what it means. If it dropped
past the noise, the change that caused it is put back the way it was, on its
owner's next turn - the undo is that day's shot.

**If you remember three sentences:** the real score is the only measurement and we
get one a day; each of us owns one lever and only one lever per submission; every
file has exactly one owner, and the practice pile is never used for training.

## 1. Where we stand

We fine-tuned Gemma 4 on examples built from the competition's own 129 real
tasks, submitted it, and moved the hidden score from **0.10 to 0.13** - roughly
6 to 8 of ~60 visible tasks. The leaders are at 0.24.

At ~0.017 of score per visible task, 0.24 - 0.13 = 0.11 is **about six or seven
fixes**, not a different league.

## 2. The analogy and the three things worth bragging about

**The analogy.** Imagine training a locksmith by showing them thousands of doors,
each paired with the key that opens it - and never once showing them someone
searching a keyring. That is our training set: it has the answer, it has none of
the *looking*. And the grading isn't "did you know the key", it's "how well did
you spend 20 attempts".

**Three real wins:**

1. **We caught our own data lying.** The prompt we were training on had been
   reconstructed from documentation prose and was wrong on all 102 examples.
   We found it by diffing against ten returned traces, fixed it, and pinned both
   hashes in `training/export_sft.py` so it cannot silently drift again.
2. **We made the artifacts prove themselves.** The published dataset is verified
   by comparing bytes, not file sizes; the notebook we import is tested to be the
   same file we committed. One of those boring checks already saved a submission.
3. **We found the exact failure mode.** Across the ten traced tasks (179 tool
   calls): 96 `run_command` (49 of them greps, 25 heredoc scratch files), 53
   `read_file`, 22 `edit_file`, 3 `write_file`, **5 `submit_patch`** - and **5 of
   the 10 never submitted at all**, while 4 of 10 hit the 20-call cap. The one
   task that resolved edited at call 9 and spent calls 10-19 verifying.

**The honest limits:** we're mid-field; the score moves ~0.017 per task so a
two-task swing is noise; and the local practice test **cannot** tell our good
version from our bad one. The real score is the only measurement, one per day.

## 3. What four accounts actually buy - and what they don't

| Resource | Limit | Scope | Source |
|---|---|---|---|
| GPU hours | ~30 h/week, "sometimes higher" | **per account** | Kaggle, Efficient GPU usage |
| Session length | 12 h (GPU/CPU), 9 h (TPU) | per session | Kaggle, Notebooks |
| TPU hours | 20 h/week - a *separate* quota | per account | Kaggle, TPU docs |
| Submissions | **1/day** | **per team** | competition rules, section 9 |
| Final selections | 2 | per team | competition rules, section 9 |
| Team size | **max 5** | per team | competition rules, section 9 |
| Teams per person | **exactly 1** | per person | competition rules, section 9 |

**Do not try to farm the limit with four accounts.** The rules say "you may join or
form only one Team" and **"Privately sharing code or data outside of Teams is not
permitted."** Four solo accounts trading work is the prohibited thing, not a
loophole. Form one team of four (the cap is five).

Two facts that shape the week: **submitting costs no GPU hours** (Kaggle re-runs
the submitted version on its own machines), and **errored submissions are
ambiguous** - Kaggle's help says errors count, while this competition's own record
shows two `ERROR` rows that cost nothing. Check `kaggle competitions
submission-limits <comp>` after every attempt instead of assuming.

### 3.1 Access: keep everything private, add collaborators

You do **not** need to make anything public. Kaggle's documentation: "Notebook
collaborators won't automatically have the same access to any private Datasets as
you unless they are explicitly invited to collaborate on the Dataset." Team
membership is not a share.

| Resource | Who needs it | How |
|---|---|---|
| `bokhangnghunh/gemma4-devagent-sft-data` | Training | dataset -> Settings -> Sharing -> add each username, **Can view** |
| the wheelhouse dataset | everyone who runs a notebook | same |
| `bokhangnghunh/gemma4-devagent-submission` | Harness, Prompts | same; **Can edit** if they maintain it |
| the base-model dataset (`mitahi1810/gemma-4-31b-it-unsloth-bnb-4bit`) | everyone | same |
| the training notebook | Training | notebook -> Collaborators -> **Can edit** |
| the serving notebook | Prompts, Harness | notebook -> Collaborators -> **Can edit** |

1. **No CLI or API for collaborators** - one manual click per person per resource.
2. **Each person runs their own copy of a notebook from their own account**, so
   the hours charged are theirs. Whose hours are charged when a collaborator runs
   someone else's notebook is **not documented**.
3. **Everyone must enter the competition individually** before they can attach it
   and get the fast L4 GPUs; those sessions run with Internet off.

### 3.2 Two things we are deliberately not doing

The repository has two adapter folders (`main_lora`, `tool_lora`) and two training
styles (SFT - learn from good examples - and GRPO - learn from trial and error).
`tool_lora` is an **empty folder** whose only consumer was removed in iteration 7
after 0/10 calls in two runs; there is nothing to train it for, and whether the
harness even supports two adapters at once is **unverified** (`agent.yaml` has a
single `adapter:` field, and there is no harness README here). **GRPO has no code
at all** - it appears in docs and once as prose in `training/freeze_holdout.py`'s
hold-out manifest - and its reward ("did the tests pass") needs the same grading
machinery the Training owner builds. So GRPO is the Training owner's *later*
project, entered through one measured trial, not a fifth workstream. If the
measured trial is over ~6 h per update, the answer is a smaller policy or an external box, per
[training_plan.md](training_plan.md).

## 4. One owner per lever

Each owner writes their change and proves it on the same fixed practice test.
The three build owners take turns providing the day's build; the Measurement
owner sends it and records it. Nobody edits another owner's files; if you need a
training run, you ask the Training owner.

| Lever | Files the owner controls | What they change | How they prove it | GPU hours |
|---|---|---|---|---|
| **Prompts** | `submission/prompts/system.md`, `submission/configs/sampling.yaml` | the instructions, the pacing rules, thinking on/off | same build, two prompt versions, same 10 tasks | 5-10 h |
| **Training** | `training/export_sft.py`, `training/data/`, the training-pile task list, `training/train_lora_sft.py`, the training notebook, the DDP cell | which examples, what a target answer looks like, real attempts from our runs; rank, which parts learn, sequence length, epochs; later GRPO | structural checks first, then adapters trained on old vs new data with the recipe frozen | 25-40 h |
| **Harness** | `notebooks/cells/*`, `submission/agent.yaml`, `submission/eval_config.yaml`, `notebooks/cells/measure_adapter_kv.py`, `.freebuff/test_notebook_import.py` | tool list, action/time limits, memory and serving settings, the rehearsal | measured memory budget, latency curve, timing sweeps, a rehearsal that passes | 10-20 h |
| **Measurement** | the practice-test definition (which 10 tasks, how a run is tagged), the result tables, and the ledger in section 8 | what we track and how we record it; no part of the shipped build | the variance study (same build three times) and a ledger line with a platform reference for every score | 5-10 h |

### How a change is verified - the same ladder for everyone

1. **Free checks first.** Does the artifact say what it claims - dataset count
   and bytes, adapter tensor count / rank / sha256, the captured prompt pins?
   Nothing else is worth measuring before this passes.
2. **The 10-task scored run (~1 h).** Every change gets one of these before it
   queues: run the helper over the same 10 tasks on the current build and score
   them locally. This is the everyday check, separate from the daily submission.
   Tag it with the owner, the date, and **the build it measured** (adapter
   fingerprint, prompt hash, what the harness changed). An unlabelled number is
   void, because it cannot be compared to anything. If another lever shipped
   between your run and your turn, re-run on the updated build: what goes out is
   the current bundle plus your change, never an older mix.
3. **Your turn at the daily shot.** One submission, one change from the last
   submitted build. The practice score is a floor, never a gate: it cannot
   resolve a small change (both shipped adapters read the same 1/10 locally while
   the hidden score moved 0.10 -> 0.13), so do not hold a finished change back
   because the 10-task run looks flat. The hidden score is the measurement.

**Prompts owner.** The traces say the helper loses on pacing, not on fixing: five
of ten runs never submitted anything, and the "first edit by call 4" rule fired in
only 3 of 10. So the lever is instructions that change behaviour under a 20-action
budget. Work: write one variant at a time, run the same 10 tasks with it, and keep
the per-task table of who passed and how many actions it took. Their GPU work is
the eval passes: about 1 hour per variant, several variants a week.

**A prompt result is only valid against the build it was measured on.** The
served model is base + adapter, so when the adapter changes, the prompt baseline
must be re-run before the next comparison - record the adapter fingerprint next
to every prompt table. The coupling runs the other way too: `export_sft.py`
refuses to export until the captured prompt blocks match its pins, so the day
`system.md` changes, the training-data pipeline stops until someone captures the
new blocks from a real run, diffs them, and updates the pin. Two consequences:
announce prompt changes the same day, and expect them to re-baseline everyone.

**Training owner.** The corpus and the recipe are the two variables of one loop:
mint attempts, convert them to examples, publish a dataset version, train,
measure. The merge is deliberate - two people on one loop meant a handoff and a
queue nobody owned, and the only thing the split allowed was changing both
variables at once, which the one-change rule already forbids. (If you later want
a dedicated recipe-sweep program, split it back: the seam is the published
dataset version - corpus before it, recipe after.)

Two jobs keep this owner busy. **The corpus:** today's training set is 102
examples of one perfect, late answer each - zero reads, zero commands and zero
verification steps in any target, while the graded agent is judged on how it
*spends* its 20 actions. Fix the shape (process steps in the target answer,
captured by actually running them) and add real attempts (run our own helper over
practice tasks from the training pile and keep what resolves). That is the big
GPU user - about 1 hour per 10 graded tasks - and it is the same machinery GRPO
later needs. **The recipe and the shipped file:** the dataset's only observable
is an adapter trained on it, so a data change is verified by retraining with the
recipe frozen, then the 10-task scored run, then the turn - and this is the longest cycle we
have, so a day's work is batched before the turn is taken. First deliverable
stays a *number*: the wall clock of one full 102-example training run. Then a
small sweep (adapter size, which parts learn, sequence length, epochs), one
change at a time, and the fingerprint check before shipping - 220 tensors,
rank 8, sha256 `b2e2f270...` is the trained adapter; 820 tensors, rank 16 is the
older bundle, and a submission that attaches the wrong one serves the old file
with no error anywhere.

**Harness owner.** Owns the environment and the gate. The written-but-never-run
`measure_adapter_kv.py` cell starts the serving engine twice with the real flags
and reports the memory budget and the served sequence limit - about 15 minutes of
GPU - which is the question behind the timeouts. Then the latency curve (how much
slower each action gets as the conversation grows; the traces imply ~11-13 s per
action at 14k-16k tokens), the timing sweep (what action and time limits give the
best behaviour - 5 of 10 traced runs never submitted and 4 of 10 hit the 20-call
cap, so the limits are suspects), the tool list in `agent.yaml`, and the
rehearsal that proves the package imports, carries the right model version, and
prints the expected fingerprint **before** the day's one submission is spent.

**Measurement owner.** Owns the scoreboard and the submission process, and has no
build of their own - which is the point: they cannot promote one. Four jobs:
freeze the practice test (which 10 tasks, how a run is tagged) and keep the
per-task tables; run the study nobody has run - the same build three times - to
learn whether a local screen can resolve anything at all; guard the ledger (every
score line carries its platform reference and the fingerprint of the build that
scored it); and run the submission - check the quota, the pinned versions and the
fingerprint, send the day's build, then write the decision note when the score
lands and say which band of the rule in [training_plan.md](training_plan.md)
fired - and, on a regression, name the suspect change and the recovery turn. They do not re-run everyone's changes: each owner's own run plus the
gate's fingerprint check prove the bundle that ships is the bundle that was
measured.

**Not every hour must be spent.** The four levers above total roughly 45-80 of the ~120
available hours, and that is fine: unused hours cost nothing, while a run nobody
reads costs a session and a review. What matters is that the change you are
responsible for this week is finished, measured, and in the queue.

## 5. How four people change things without fooling ourselves

1. **One lever per submission.** The submitted build = the last submitted build +
   exactly one owner's change. That is what makes the daily score mean something.
   There is no combination testing: the bundle already carries every shipped
   improvement (prompts, adapter and harness files ride together), so combinations
   accumulate by themselves, and the one combination ever measured is today's
   bundle plus the single change about to go out. Mixed old/new builds would need
   days we do not have, and a 10-task run cannot resolve them anyway. If the decision rule resolves a drop - a one-or-two-task dip is noise, not a
   verdict - the single change since the last submission is the first suspect.
   Before blaming it, re-check the gate's evidence: a stale pin, the wrong
   adapter version or a package that failed to import all score low with no bug
   in the change. Once the shipped bundle is proven to be the measured bundle,
   the suspect's owner owns the recovery and takes the next turn - ahead of the
   rotation, because every day on a known-bad build is a wasted shot - shipping
   the revert (their files from the previous build, nothing else), which is that
   day's one change. The revert needs no new scored run (it restores a build
   that was already measured), but the gate still checks it. A repair instead
   of the revert needs the failure mode named and fixed on the 10-task run
   first. The reverted change goes back to the workbench, not the bin; the
   ledger records the drop, the suspect and the outcome.
2. **The daily shot rotates**: prompts, training, harness, then round again.
   The Measurement owner neither chooses nor ranks: on a normal day the shot
   goes to the first lever in the rotation, starting from the current turn, whose change is
   finished, measured and registered, and the rotation resumes after whoever
   shipped. On a regression the rule resolves, the suspect change's owner takes
   the next turn instead, for the revert (rule 1). A lever that has nothing ready
   passes its turn rather than sending a rebuilt copy of the same thing - the
   repo has already made that call once, and it is noise. If no lever has
   anything ready, no submission goes out.
3. **Everyone measures with the same instrument**: the fixed 10-task practice test
   on their own copy, each run tagged with the owner, the date, and the build it
   measured (adapter fingerprint, prompt hash). The practice score is a floor,
   never a gate - it cannot resolve a small change.
4. **The practice pile and the secret pile are different piles.** The 10-task
   practice set is frozen and never trained on; new examples come from the
   training pile only. We nearly broke this ourselves this week by proposing to
   add our one successful run to the training set without checking which pile it
   belonged to.
5. **Register the run before starting it**: owner, date, what changed, estimated
   hours, and the question it answers. If it is already listed, don't run a copy.
6. **Keep about a quarter of your own hours unspent** as reserve for the
   rehearsal and the submission-day fixes.
7. **Power the session off when done**, and never train and score in one session -
   the training install can move `torch`/`transformers` off the versions the
   competition's wheelhouse pins.

## 6. The daily loop

1. **Evening - own your change.** Finish it, run the practice test, record the
   per-task table, and get it into the queue.
2. **The gate must pass.** The notebook must import, carry the right model and
   dataset versions, and print the expected fingerprint before anybody submits.
   The Harness owner builds this tooling; the Measurement owner runs it. A stale
   version pin silently serves the *old* adapter; that has already happened once.
3. **Morning - one submission.** The Measurement owner sends the day's build and
   records its fingerprint and platform reference. Then leave it: only one may be
   pending, and the queue can run for hours.
4. **When the score lands,** read the bands in
   [training_plan.md](training_plan.md) and write down which one fired, with the
   reference number; on a regression the next turn goes to the suspect change's
   owner, for the revert (section 5, rule 1).
5. **Next day's turn belongs to the next lever** - and the build that goes out is
   today's plus exactly one new change.

## 7. Rules

1. **One owner per file.** The four owners do not edit each other's files.
2. **One lever per submission** (section 5, rule 1).
3. **The practice pile is never training data** (section 5, rule 4).
4. **Register before running; power off when done; never train and score in one
   session.**
5. **A failing measurement is a result too.** A prompt variant that scores the
   same, or an adapter that changes nothing, is written down as such - that is how
   the next decision avoids it.

## 8. The ledger

One table, append-only. Every line carries its platform reference - never a score
from memory or a screenshot.

| date | lever | run tag | what changed | est. h | actual h | artifact / fingerprint | practice score | submission ref | real score |
|---|---|---|---|---|---|---|---|---|---|
| 2026-10-10 | - | iter10 | arm A bundle | - | - | 820 tensors, r=16 | 1/10, 1/7 | 57035315 | 0.10 |
| 2026-10-13 | Adapter | adapter-swap | trained 220-tensor r=8 | - | - | sha256 `b2e2f270...` | 1/10, 1/7 | 57125085 | 0.13 |

## 9. Sources for the limits and the rules

- Competition rules: "a. You may submit a maximum of one (1) Submission per day.
  b. You may select up to two (2) Final Submissions for judging."; "The maximum
  Team size is five (5)."; "you may join or form only one Team"; "Privately
  sharing code or data outside of Teams is not permitted"; "You are permitted to
  publicly share Competition Code..."; merger deadline 2026-11-25.
  <https://www.kaggle.com/competitions/gemma-4-developer-agent/rules>,
  <https://www.kaggle.com/competitions/gemma-4-developer-agent/overview/timeline>
- Submission limits are team-level: "Submission limits (usually 5 per day) apply
  to the whole team." <https://www.kaggle.com/docs/competitions>
- Sharing is per-resource, not per-team:
  <https://www.kaggle.com/docs/notebooks> ·
  <https://www.kaggle.com/docs/datasets>
- Errors and the team's daily limit:
  <https://www.kaggle.com/code-competition-debugging>
- GPU quota "30 hours or sometimes higher":
  <https://www.kaggle.com/docs/efficient-gpu-usage> ·
  sessions "12 hours execution time for CPU and GPU ... 9 hours for TPU":
  <https://www.kaggle.com/docs/notebooks> · TPU "up to 20 hours per week ... up to
  9h at a time": <https://www.kaggle.com/docs/tpu>
- Idle powered-on sessions consume quota:
  <https://www.kaggle.com/discussions/general/108481>

**Unverified, so check it in the UI or in the rules page:** the exact weekly reset
moment (widely reported as Fri/Sat midnight UTC), whether team membership changes
quota sharing, whose hours are charged when a collaborator runs someone else's
notebook, the numeric cap on concurrent GPU sessions, whether the harness supports
a second adapter at all, and the rules text beyond the clauses quoted above (the
rules page is JavaScript-rendered and could not be text-extracted in full).
