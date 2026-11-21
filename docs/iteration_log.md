# Iteration log

Append one section per eval run so the team can see what changed and why.

## Iteration 0: baseline (base model, no LoRA, first prompts)

Sample: `tasks[:2]` (fastapi_15661, fastapi_15588). Sandbox: subprocess.

| Task | Resolved | Notes |
|---|---|---|
| fastapi_15588 | False | 14 failed `edit_file` calls; tool-call budget shared with `code_analyzer` |
| fastapi_15661 | False | Underspecified task; agent invented `scripts/release.py`; ran `git checkout .` |

### Observations from traces

- Failed `edit_file` retry loop (mostly `\0` escaping in a docstring), cosmetic
  change consumed ~8 calls. `budget_warning` was ignored.
- `code_analyzer` calls come out of the same 50-call budget (~11 calls used).
- `search_similar_code` with single keywords returned unrelated results.
- `python3 -c` / `printf` with nested quotes failed 4 times.
- `write_file` to `/tmp` is blocked; the agent tried it in both runs.
- Only `\n` was rejected in SSE fields; `\r` is also a line terminator.
- Trace reports `submit_patch` sizes (1370, 2682) that differ from the
  results table (1679, empty). Check `result.agent_patch` to see what was scored.
- Agent restates the problem statement every step.

### Open question

- Why did the results table show an empty prediction for fastapi_15661 while
  the trace shows a successful `submit_patch`? (New files untracked in the diff?)

## Iteration 1: prompt revision

Changes:
- `submission/prompts/system.md`: kept all 10 original harness rules; added
  shared-budget awareness, `budget_warning` handling, edit-failure fallback
  (short anchors, python replace via run_command), heredoc scratch files,
  ban on destructive git commands, run nearby existing tests, cover all edge
  cases (e.g. `\r`), extend existing files for underspecified tasks,
  `git add -N` for intentional new files, don't restate the problem.
- `submission/prompts/analyzer.md`: 6-call cap, symbol-name queries only
  (the sub-agent has no `run_command`, so no grep), fixed report format
  incl. tests and edge cases.
- `notebooks/cells/diagnose_traces.py`: per-task metrics table.
- `notebooks/cells/verify_prompts.py`: confirms the Kaggle working copy
  really has the new prompts before spending quota.

Compare against iteration 0: steps, failed edits, duplicate calls, git resets,
resolved.

Unverified assumptions (check in the iteration 1 traces):
- Sub-agent calls share the 50-call budget (inferred from `budget_warning`).
- ~~`git add -N` is needed~~ Not needed: HARNESS_README 8.1 says `submit_patch` already runs `git add -N .`. Rule removed in iteration 3.

Result (iteration 1 run, same 2 tasks):

| Task | Steps | Calls | Failed edits | Dup calls | Git resets | Patch | Resolved |
|---|---|---|---|---|---|---|---|
| fastapi_15661 | 15 | 13 | 0 | 1 | 0 | none | False (crashed) |
| fastapi_15588 | 58 | 51 | 19 | 18 | 0 | 1395 chars | False (exit 1) |

Findings:
- 15661 crashed with `ContextWindowExceededError`: vLLM `max_model_len` is
  32768 and `sampling.yaml` reserved 16384 output tokens, so a prompt of
  16385 tokens overflowed the window. Infra/config issue, not agent quality.
- 15588 still burned 19 failed edits (was 14). Prompt rules were not
  followed. Git resets went 2 -> 0 (improved), code_analyzer delegated once.
- 15588 patch bug (same in iteration 0): the `id` validator was written with
  `"\\0"`, `"\\n"`, `"\\r"` (double backslash), so it tests for literal
  backslash text, no longer rejects a real null, and misses real newlines.
  The `event` validator is correct. Likely why verification failed.
  Cause: the model copies the JSON-escaped display from tool results.

## Iteration 2 plan

- `configs/sampling.yaml`: `max_output_tokens` 16384 -> 8192.
- `system.md`: new "Hard rules" block at the top (no docstring edits, don't
  touch lines with backslashes, escape-sequence guidance, stop after 2
  failed edits, read `git diff` before submitting), chr()-based scratch
  tests, output-length limits.
- `diagnose_traces.py`: prints failed `edit_file` old_string previews and
  the last result's `test_output`, `status`, `error_message`.
- Not changed: vLLM `max_model_len` and compaction settings (notebook-side,
  mirror the reference).

Result (iteration 2 run, same 2 tasks):

| Task | Steps | Calls | Failed edits | Dup calls | Git resets | Patch | Resolved |
|---|---|---|---|---|---|---|---|
| fastapi_15661 | 61 | 53 | 0 | 6 | 0 | 1996 chars (new file) | False (exit 2) |
| fastapi_15588 | 23 | 19 | 0 | 0 | 0 | 1354 chars | False (exit 1) |

Findings:
- Failed edits 19 -> 0 and 15588 went from 58 steps to 23. Escapes are now
  single-backslash and both `\n` and `\r` are handled. Context crash fixed,
  15661 now produces a patch (new file included in the diff).
- 15588: 18 of 24 tests pass. The 6 failures are all one thing: the hidden test
  matches the message `"SSE '<field>' must be a single line"`, the agent wrote
  `"must not contain newline characters"`. Behavior is correct, wording is not.
  Not fixable from the prompt (the wording is not in the problem statement).
- 15661: exit code 2 (pytest collection/usage error), test output was not
  captured because the eval cell only kept the last result. The agent invented
  `scripts/prepare_release.py` again (iteration 0: `scripts/release.py`).

## Findings from HARNESS_README

- Real harness compaction is `compaction_interval=5`; the starter notebook (and
  our eval cell until now) used 15. That is why 15661 overflowed context at
  step ~15 locally. The eval cell now uses 5 to match scoring.
- Tools are bound to one shared `SwegemmaContext`, so `code_analyzer`'s calls
  count against the same tool-call budget as the root agent.
- `eval_config.yaml` budgets are ours to set (sample: 10 calls / 1 min /
  50 turns; harness default 100 calls / 60 min). Revisit after the baseline;
  check the competition rules for any total runtime limit first.
- Iteration 2 showed the analyzer making 12+ calls (cap is 6) and the root
  skipping delegation on 15588. Added an `[analyzer v3]` first-line marker so
  the diagnostic shows whether `analyzer.md` is really loaded.

## Iteration 3 plan

- Wider sample: 10 tasks across repos, run via Save & Run All.
- New eval cell (`notebooks/cells/eval_phase1.py`): checkpoints each task to
  `eval_details_<RUN_TAG>/`, saves `test_output` for every task.
- `diagnose_traces.py` prints resolved rate and failing test output per task.
- No prompt changes until the 10-task baseline shows a pattern.

Result (iteration 3, 10 tasks): **2/10 resolved** (fastapi_15589, rich_4077).

Process metrics are good: failed edits 0-1 per task (was 14-19), git resets 0,
all 10 submitted, no crashes. `[analyzer v3]` appeared in 7 of the 8 traces that
delegated, so analyzer.md is loaded and the `../` include works.

| Task | Calls | Why it did not resolve |
|---|---|---|
| fastapi_14962 | 49 | Test env: `ModuleNotFoundError: inline_snapshot` at collection |
| fastapi_15030 | 32 | Same (`inline_snapshot`), 6 collection errors |
| fastapi_15588 | 35 | Real: 18/24 pass; message must be `... must be a single line`, agent wrote `... must not contain newlines` |
| fastapi_15661 | 23 | Real: hidden test imports `RELEASE_NOTES_HEADER` from `scripts.prepare_release`; module name matched, constants did not |
| httpx_3672 | 49 | Real: hidden test uses `httpx.Stream`, which the patch never exports |
| requests_7502 | 43 | Env: 196 setup ERRORs (likely test-server fixture); 142 pass |
| requests_7505 | 50 | Same as 7502 |
| rich_4070 | 50 | 3 failures: pygments `IPython` vs `Python` lexer and a stdin test, look environmental |

Reading: of 8 failures, 4-5 look like test-environment gaps in the Kaggle
subprocess sandbox and 3 are hidden-interface guesses (names/messages/exports
that are not in the problem statement). None are edit-loop or budget problems.
The analyzer made 8-15 calls despite the 6-call cap and delegated in only 7/10.

## Corrections after reading the full iteration 3 output

- "Failed edits 0-1" was a diagnostic blind spot: it only counted
  `FileEditError`. The model also makes **malformed tool calls** that ADK
  rejects before the tool runs ("Invoking `edit_file()` failed as the following
  mandatory input parameters are not present: old_string/filepath"):
  fastapi_15661 write_file x6, rich_4070 edit_file x9, fastapi_14962
  edit_file x7 = 22 calls in 3 tasks. They do NOT consume tool-call budget
  (e.g. 15661: tool_calls=23 = 13 run_command + 10 read_file) but cost 1-4
  minutes each and the model keeps retrying the identical call. The
  `run_command` + heredoc fallback worked every time.
- **`search_similar_code` returned empty results in every logged call**
  ("Could not obtain embedding for node ..." warnings), on all 4 repos, even for
  exact names like `StreamingResponse`. It worked in iteration 0, so this is a
  regression we have not explained yet. `get_code_neighbors` works with fully
  qualified names. The analyzer made 8-15 empty searches on 6 of 7 delegations;
  those calls are deducted from the shared 50-call budget (about 60% of
  fastapi_15588's 35 calls).
- requests_7505 ran out of budget on its last edit (adding the `TypeIs` import)
  and shipped a patch that uses it without the import.
- Resolved tasks (15589, 4077) were found with grep/read_file, not the graph
  tools.

## Dataset and environment facts (check_test_deps.py)

- 129 tasks: fastapi 67, rich 48, requests 13, httpx 1.
- `inline_snapshot`, `httpbin`, `pytest_httpbin` are NOT in either wheel
  directory. Hidden tests mention inline_snapshot in 18 fastapi tasks and
  httpbin in 8 of 13 requests tasks (26/129 = 20%, a lower bound because
  existing tests can import them too). Confirmed at runtime by
  `ModuleNotFoundError: inline_snapshot` in 14962/15030.
- Probably unsolvable in the real scoring environment too if it uses the same
  data; unverified. Local score should exclude them.
- Pygments in the data is 2.21.0, which likely explains the rich_4070
  `IPython` vs `Python` lexer failures.
- LoRA data is scarce: 129 tasks total, only ~100 gradable, and a 2/10 resolve
  rate gives few positive trajectories. A hold-out set must come out of that.

## Iteration 4 plan

- `system.md`: malformed-call rule (one retry, then run_command heredoc),
  localize with grep first and use the analyzer only as a fallback, order edits
  so imports come first.
- `analyzer.md` (marker now `[analyzer v4]`): stop using search_similar_code
  after two empty results; read likely paths directly.
- `probe_search_tool.py` (free): finds out which query form the search tool
  accepts. If one works, put it in analyzer.md. If none works, consider removing
  the analyzer from `agent.yaml`.
- `diagnose_traces.py` now reports MALFORMED calls and EMPTY search results.
- RUN_TAG is `iter4`. The eval cell keeps the 5 gradable iter3 tasks
  (15661, 15588, 15589, httpx_3672, rich_4077) for comparison and fills the
  other 5 with env-clean tasks.


- Run `check_test_deps.py` (free) to see if inline_snapshot/httpbin wheels are
  absent from the data. If absent, those tasks cannot be resolved locally;
  exclude them from the local metric.
- Eval cell and diagnose now keep head+tail of test output.
- Do not change prompts again until we know how much of the 20% is env-bound.
- Later: LoRA data. Check task count per repo (printed by the check cell).

Result: _(fill in after the next run)_


## Iteration 5: changes from the competitor review (see docs/competitor_review.md)

- `sampling.yaml`: thinking OFF (`include_thoughts: false`), `top_k: 40`, 8192 output tokens.
- `eval_config.yaml` (new, replaces whatever we had): 120 s per command, 5 min, 100 turns, 100 tool calls.
- `code_analyzer.yaml`: adds `run_command`, removes `search_similar_code`.
- `analyzer.md` v5: 8-call cap, grep-first, fixed answer format, issue repeated at the end.
- `system.md`: tail-first test output, notes for compaction, pace section, graph tools not used, issue repeated.
- `diagnose_traces.py` projects the full-run hours; `verify_prompts.py` prints harness versions.
- Corrections: env-blocked tasks are local-only gaps; the empty search results are not a regression
  (the tool only matches existing node names); `probe_search_tool.py` removed.
- Open: compaction_interval is 5 in HARNESS_README but 15 in the hosts' starter notebook; we use 5.
- Unverified: `{problem_description}` inside the analyzer instruction (the walkthrough does the same).

Result (iteration 5, 10 tasks): **0/10 resolved** (iteration 3 was 2/10), but four
things changed at once (`include_thoughts: true` -> false, 30 -> 5 min wall clock,
50 -> 100 tool calls, 300 -> 120 s per command), so the cause is not isolated yet.
The fixed `verify_prompts.py` ran clean on Kaggle (`AGENT_DIR=/kaggle/working/submission`,
all four `!include` tags resolved).

| Task | Calls | Identical dup calls | Failed edits | Malformed | Patch | Why it did not resolve |
|---|---|---|---|---|---|---|
| fastapi_15023 | 83 | 43 | 0 | 0 | none | env: `ModuleNotFoundError: inline_snapshot` |
| fastapi_15280 | 99 | 56 | 0 | 1 | 3051 | real: 1 failed (`FastAPI.vibe()`) |
| fastapi_15588 | 53 | 36 | 38 | 0 | 1509 | 5-min timeout; 6 failed / 18 pass (message wording) |
| fastapi_15589 | 39 | 15 | 0 | 0 | none | 5-min timeout; resolved in iteration 3 |
| fastapi_15661 | 92 | 76 | 0 | 0 | none | ~40 identical greps, then "no changes needed" |
| httpx_3672 | 89 | 52 | 0 | 46 | 3191 | 5-min timeout; `httpx.Stream` not exported |
| requests_7315 | 87 | 53 | 0 | 0 | 522 | 5-min timeout; 1 failed (`//v:h`) |
| requests_7427 | 40 | 24 | 0 | 0 | 931 | 5-min timeout; 7 failed / 209 pass |
| rich_4070 | 57 | 9 | 2 | 1 | 3149 | 5-min timeout; patch deleted `import inspect` -> `NameError` |
| rich_4077 | 17 | 6 | 0 | 5 | 604 | real: 1 failed (`FileProxy.isatty`) |

Findings:
- **Verbatim repetition is back and is now the dominant cost.** 355 of 656 calls
  (54%) are byte-identical repeats: 15661 issued the same
  `grep -rn "release" .github/workflows/ | head -n 20` about 40 times, 15588 retried
  one failing `edit_file` `old_string` 38 times (72 s -> 294 s, ~6 s per failure).
  Iteration 3 had 0-1 failed edits per task. The model does not act on either the
  repeated identical result or the `FileEditError`.
- **The analyzer was never called.** `[analyzer v5]` is absent from all 10 traces
  and no `code_analyzer` entry appears in any tool mix (iteration 3: delegation in
  7/10 traces). The iteration-4 "grep first, delegate only as a fallback" rule plus
  the `skip_summarization` turn cost made the sub-agent dead weight, so all
  iteration-5 analyzer work (v5 prompt, `run_command`, 8-call cap) had no effect.
- 6/10 tasks hit the 5-min wall. Mean 251 s -> projected 10.4 h for 120 tasks.
  Worst case at this cap is `(300 + 60) * 120 / 3600 = 12.0 h`, i.e. exactly the
  limit before model start, sandbox setup and packaging, so the shipped cap must be
  below 5 min.
- Other regressions: 3/10 empty patches (two of them tasks that resolved in
  iteration 3), 46 malformed calls in httpx_3672, and rich_4070 broke the import of
  `rich/console.py` by dropping `import inspect`.

Open question: are the repeats caused by thinking off (nothing to generate but the
next call), by the 5-min wall clock (no room to recover), or by compaction feeding
stale steps back? Iteration 3 ran thinking ON with a 30-min cap and no such loops.

## Iteration 6 plan (loop containment)

Hypothesis: with `include_thoughts: false` the model emits one tool call per second
and, because the context around a repeated call is byte-identical, it re-emits that
call instead of moving on — so the 54% repeat rate and the timeouts are one
mechanism, not a prompt-adherence problem.

Changes:
- `configs/sampling.yaml`: `include_thoughts: true` again (iterations 0-4 ran
  thinking on and had no repeat storms). This is the main variable.
- `prompts/system.md`: hard rules 8-10 (never send the same call twice, one
  failure closes a route, never submit an empty patch / never conclude "no change
  is needed"), and call-count milestones in `## Pace` (edit applied by call 30, no
  new exploration after call 60, `submit_patch` by call 90).
- `eval_config.yaml`: `max_time_minutes` 5 -> 4. Worst case at 5 min is exactly
  12.0 h before model start and packaging, which risks scoring nothing.
- `diagnose_traces.py`: adds the longest identical-call streak, the text of the
  most repeated call, "no edit attempted", timeout and empty-patch counts, and the
  worst case implied by the configured cap.
- `verify_prompts.py`: asserts the two new rules, thinking ON, and cap <= 4.

What to compare with iteration 5: repeat-run column (was 40 and 38), calls per
task (was 17-99), timeouts (6/10), empty patches (3/10), resolved (0/10), and the
projected hours. Iteration 6 also changes the cap, so read `repeat_run` for the
hypothesis and `resolved` for the outcome.

Result (iteration 6, 10 tasks): **0/10 resolved**, but the hypothesis held and the
run exposed a different bottleneck. `verify_prompts.py` printed
`OK: iteration-6 prompts and configs are in place`, so the dataset was current
(`sampling: include_thoughts=True, max_output_tokens=8192`;
`eval_config: timeout 120 s, cap 4 min, 100 turns, 100 tool calls`).

| Task | Calls | dup | repeat_run | Edits | Patch chars | Why it did not resolve |
|---|---|---|---|---|---|---|
| fastapi_15023 | 25 | 3 | 2 | 0 | 0 | 4-min timeout; no edit attempted |
| fastapi_15280 | 17 | 1 | 1 | 0 | 0 | 4-min timeout; no edit attempted |
| fastapi_15588 | 26 | 1 | 1 | 7 | 1380 | 4-min timeout; 6 failed / 18 pass (`must be a single line` vs `must not contain newlines`) |
| fastapi_15589 | 8 | 0 | 1 | 0 | 0 | 4-min timeout after only 8 calls; no edit attempted |
| fastapi_15661 | 17 | 3 | 1 | 1 | **662,823** | 4-min timeout; rewrote `docs/en/docs/release-notes.md`, deleting 6,929 lines -> collection error |
| httpx_3672 | 24 | 0 | 1 | 3 | 1251 | 4-min timeout; import error in `tests/test_parsers.py` |
| requests_7315 | 15 | 1 | 1 | 2 | 1111 | Harness: `test_patch` failed to apply in all 9 strategies -> exit -1 |
| requests_7427 | 6 | 0 | 1 | 1 | 860 | 4-min timeout after only 6 calls (40 s per call) |
| rich_4070 | 22 | 0 | 1 | 6 | 3266 | 4-min timeout; no test output shown |
| rich_4077 | 28 | 0 | 1 | 1 | 1189 | 4-min timeout |

Findings:
- **The repeat storm is gone.** 188 calls total across the 10 tasks (iteration 5:
  656), longest back-to-back identical run 2 (was 40 and 38), duplicate calls
  0-3 per task (was 9-76). Iterations 0-4 ran thinking on with no such loops, so
  `include_thoughts: true` is confirmed as the cause, not a prompt-adherence fix.
- **The bottleneck moved to the clock.** 9/10 tasks ended on the 4-minute cap and
the agents were still exploring when it hit, not stuck: the wall clock allows about
18 decisive calls at ~13 s each, but `## Pace` told them to expect 100 calls and to
edit by call 30. Milestone-wise the instruction was unreachable, and the run paid
for it: 4/10 tasks never made a single edit (3 scored zero-byte patches) and one
spent 244 s in 6 calls (40 s per call) because its reads were huge.
- **New destructive mode: whole-file regeneration.** fastapi_15661 produced a
662,823-character patch by rewriting `docs/en/docs/release-notes.md` from the top
of the file down, deleting 6,929 lines of history; pytest then failed at
collection. The old rules banned destructive *git* commands but not destructive
*writes*.
- **The analyzer is dead weight.** `[analyzer v5]` is absent from all 10 traces for
the second run in a row (iteration 3 delegated in 7/10). Its `AgentTool` entry
still costs schema tokens on every request and offers a sub-agent that would spend
several of the ~18 available calls invisibly.
- **A second harness-blocked task.** `requests_7315` is not our failure: the
harness could not apply its own `test_patch` (`tests/test_adapters.py:1 patch does
not apply`, then `does not match index`, then `-p0: No such file`), so the task
reports exit -1 whatever the agent submits. Treat it like the env-blocked tasks
(`inline_snapshot`, `httpbin`): exclude it from the local metric.
- Closest to resolving: fastapi_15588 (6 failed / 18 passed, only the message text
is wrong) and rich_4070/4077, both of which shipped real patches but ran out of
time before verifying.
- Budget: mean 245 s, slowest 250 s -> 10.2 h projected for 120 tasks; the shipped
4-min cap makes the worst case `(240 + 60) * 120 / 3600 = 10.0 h`.

## Iteration 7 plan (fit the fix inside the clock)

Hypothesis: the prompt's call-count milestones were written for a budget that does
not exist. With ~13 s per model call, a 4-minute task is about 18 calls, so
"first edit by call 30" means "never edit": 4/10 tasks finished with no edit and
3 patches were empty. Explaining the real budget and demanding an early, imperfect
edit should convert exploration into gradable patches.

Changes:
- `prompts/system.md`: `## Pace` rewritten around "about 20 calls, ~13 s each"
  with milestones at calls 4 / 6 / 10 / 16; strategy step 1 now caps pre-edit
  exploration at one grep plus two narrow reads; new hard rule 11 bans rewriting
  or regenerating a tracked file (the 662,823-character release-notes patch) and
  bans deleting lines other than the ones being changed.
- `eval_config.yaml`: `max_turns` / `max_tool_calls` 100 -> 30. The harness warns
  near the cap; with 100 it never warned (real usage was 6-28 calls). 30 also caps
  the wall clock spent per task if the model ever runs fast.
- `agent.yaml`: removes the `code_analyzer` `AgentTool` (0/10 traces called it in
  iterations 5 and 6). `sub_agents/code_analyzer.yaml` stays on disk for a later
  iteration that trains or fixes a sub-agent; the root config no longer advertises
  it.
- `diagnose_traces.py`: `s/call` column (the new binding constraint), a
  WHOLE-FILE REWRITE flag for patches that delete more than 40 lines, "timeouts
  with no edit" next to the empty-patch count, and a note for harness-blocked
  `test_patch` failures.
- `verify_prompts.py`: asserts the new pace wording, rule 11, `max_tool_calls <= 30`
  and that the root config declares no `agent_tool`.

What to compare with iteration 6: `s/call` and calls per task (was 6-28 at 13 s),
timeouts (9/10), tasks with no edit (4/10), empty patches (3/10), patches over
40 deleted lines (1, the 662k rewrite), resolved (0/10).

Result (iteration 7, 10 tasks): **0/10 resolved**. `verify_prompts.py` printed
`OK: iteration-7 prompts and configs are in place, all !include tags resolved`, so
the dataset was current (`sampling: thinking on, max_output_tokens 8192`;
`eval_config: timeout 120 s, cap 4 min, 30 turns, 30 tool calls`).

| Task | Calls | s/call | Edits | Patch chars | +/- | Why it did not resolve |
|---|---|---|---|---|---|---|
| fastapi_15023 | 23 | 10.6 | 0 | 0 | +0/-0 | 4-min timeout; no edit (13 reads, 10 commands) |
| fastapi_15280 | 29 | 7.3 | 0 | 0 | +0/-0 | hit the 30-call cap; no edit (24 `read_file`) |
| fastapi_15588 | 14 | 15.1 | 4 | 1396 | +14/-4 | exit 1; 6 failed / 18 pass (`must be a single line` vs `must not contain newlines`) |
| fastapi_15589 | 17 | 14.4 | 0 | 0 | +0/-0 | 4-min timeout; no edit |
| fastapi_15661 | 13 | 18.9 | 0 | 0 | +0/-0 | 4-min timeout; no edit |
| httpx_3672 | 18 | 13.5 | 3 | 1106 | +11/-2 | exit 2; collection `AttributeError: module 'httpx' has no attribute 'Stream'` |
| requests_7315 | 15 | 15.5 | 2 | 1464 | +10/-4 | exit -1; harness `test_patch` failed to apply in all 9 strategies |
| requests_7427 | 9 | 27.1 | 1 | 1020 | +9/-4 | exit 1; 7 failed / 209 pass, including tests unrelated to the task |
| rich_4070 | 22 | 10.3 | 15 | 3632 | +16/-16 | exit 1; `NameError: name 'escape' is not defined` (also `getpass`, `zlib`) after deleting imports; 8 identical malformed `edit_file` calls |
| rich_4077 | 24 | 10.2 | 1 | 571 | +3/-1 | exit 1; 1 failed `FileProxy.isatty`; the edit went to `rich/console.py` |

Findings:
- **Rules 8-11 held, but the pace rewrite did not convert exploration into
  edits.** Longest back-to-back identical call run is 1 everywhere except
  rich_4070's 8 malformed `edit_file` retries; 0 patches deleted more than 40 lines
  (iteration 6 shipped one 662,823-character rewrite); 4/10 tasks ended with no
  edit at all. One of them, fastapi_15280, burned all 30 calls on 24 `read_file`
  calls without writing a line. The milestones are being read, not obeyed.
- **New failure mode: deleting instead of deferring.** rich_4070's statement says
  "reduce Console and RichHandler import time by deferring unused imports" and
  even lists which imports to defer; the agent deleted eight of them instead, and
  the patch died with `NameError` (`escape`, `getpass`, `zlib`) at test time.
- **New failure mode: fixing the caller instead of the owner.** rich_4077 is a
  one-line `FileProxy.isatty` in `rich/file_proxy.py`; the failing test names
  `FileProxy`, but the agent edited `rich/console.py` (`Console._is_terminal`) and
  the test did not move.
- **Three of the ten are unlearnable hidden interfaces; do not tune against
  them.** fastapi_15588's hidden test wants `SSE '<field>' must be a single line`
  and that wording is in neither the statement nor the repository, so the 6-failed
  near-miss is a guess. fastapi_15280's statement is the 64-character title
  `Add support for @app.vibe()` and the test wants `FastAPIError("Are you kidding
  me? Happy April Fool's")`. fastapi_15661's test imports seven names from
  `scripts/prepare_release.py` while its statement is a title plus an external PR
  link. A prompt change cannot recover these; the other seven tasks decide the
  score.
- **Local scoring is untrustworthy for src-layout repos.** The subprocess sandbox
  cannot install the workspace (`ensurepip unavailable in sandbox ..., creating
  venv without pip`) and its fast-path `.pth` adds the repo root, not `src/`, so
  for `src/httpx` and `src/requests` the tests import the released wheels from
  `wheels/` (httpx 0.28.1 exports no `Stream`; the snapshot's
  `src/httpx/__init__.py` does). httpx_3672 and requests_7427 measure that
  mismatch, and requests_7315's snapshot lacks the `base_commit` object its
  `test_patch` context needs, so the harness cannot even apply its own patch
  there. The trustworthy local subset is the 7 fastapi/rich tasks: iteration 7
  resolved **0/7** of them. The real harness is Docker and may not have the wheel
  problem; keep reading the 7-task subset until a real submission says otherwise.
- Closest to resolving: rich_4077 (one file away), rich_4070 (one verb away),
  fastapi_15588 (one unguessable string away), fastapi_15589 (a four-line fix the
  agent was still reading when the clock ran out).
- Budget: mean 235 s, slowest 245 s -> 9.8 h projected for 120 tasks (iteration 6:
  10.2 h); 12.8 s per model call over 184 calls; 6/10 timeouts (was 9/10).

## Iteration 8 plan (edit or submit)

Hypothesis: the last two runs failed at the edit step, not at localization. Four
tasks never edited at all; of the six that did, three shipped a patch whose only
problem was the wrong target (4077: the caller, not the class), the wrong verb
(4070: delete, not defer) or an unguessable string (15588). If the prompt forces
an early edit, caps reading, treats "defer" as "move, never delete" and routes the
fix to the object named in the task text or traceback, the near-misses should
convert and the empty-patch count should fall.

Changes:
- `prompts/system.md`: hard rules 12-15 - never edit test files or runner
  configuration (they are reset before verification anyway); never delete imports
  or definitions, defer an import by moving it inside the function that uses it;
  fix the class/function/module that owns the wrong behavior, not its caller; docs
  tasks edit the `docs_src/...` example, not `docs/en/` prose. `## Pace` gains a
  structural rule: never make a third consecutive read-only call, and budget at
  most 4 `read_file` calls per task (`grep -n -B 3 -A 10` windows instead).
- `eval_phase1.py`: `RUN_TAG='iter8'`; the final line also prints the resolved
  count for the locally trustworthy 7-task subset (httpx/requests excluded as
  wheels-shadowed or harness-blocked).
- `diagnose_traces.py`: first-edit call index, `read_file` count and test-file
  edit count per trace; `IMPORT LINES DELETED` / `PATCH TOUCHES TEST FILES` flags;
  summary counts for both.
- `verify_prompts.py`: asserts for the four new rules and the read cap; success
  line says iteration 8.

What to compare with iteration 7: tasks with no edit (4/10), empty patches (4/10),
first-edit call index, `read_file` calls per task (2-24), patches deleting imports
(1), patches touching tests (1), resolved (0/10 and 0/7), s/call (12.8), timeouts
(6/10).

## Iteration 8 Result (no test edits, defer-not-delete, fix the named object)

`verify_prompts.py` printed `OK: iteration-8 prompts and configs are in place, all
!include tags resolved`, so the mounted dataset was current (thinking on,
`max_output_tokens` 8192; `eval_config`: 120 s, cap 4 min, 30 turns, 30 calls).
Same 10 tasks; **0/10 resolved, 0/7 on the trustworthy subset**.

| Task | Calls | s/call | Edits | Patch chars | +/- | Why it did not resolve |
|---|---|---|---|---|---|---|
| fastapi_15023 | 24 | 10.4 | 0 | 0 | +0/-0 | 4-min timeout; no edit (13 `read_file`, 11 commands) |
| fastapi_15280 | 18 | 13.9 | 0 | 0 | +0/-0 | 4-min timeout; no edit (11 `read_file`) |
| fastapi_15588 | 16 | 12.9 | 6 | 1356 | +14/-4 | exit 1; 6 failed / 18 pass: `\n` and `\r` are rejected, but the message says `must not contain newlines` and the test wants `must be a single line`; two edits failed on `old_string` copied from a truncated read |
| fastapi_15589 | 12 | 21.0 | 0 | 0 | +0/-0 | 4-min timeout; had the `processed_keys` culprit at 106 s, wrote a 12.6k-character thought at 208 s, never edited |
| fastapi_15661 | 16 | 15.7 | 0 | 0 | +0/-0 | 4-min timeout; no edit (8 `read_file`) |
| httpx_3672 | 25 | 9.7 | 3 | 1841 | +13/-5 | exit 2, collection `module 'httpx' has no attribute 'Stream'` (wheel confound, untrusted) |
| requests_7315 | 19 | 9.4 | 3 | 522 | +0/-2 | exit 1 (wheel confound): **rule 12 worked** - the agent edited `tests/test_adapters.py`, caught itself at 134 s, ran `git checkout` on it and submitted a clean src-only patch that is the exact gold change |
| requests_7427 | 14 | 17.4 | 2 | 996 | +7/-4 | exit 1 (wheel confound): correct boundary logic; 7 failed / 209 pass, and the failures are unrelated tests failing against the released wheel |
| rich_4070 | 25 | 9.8 | 6 | 2804 | +14/-14 | 4-min timeout; **13 import lines deleted** (rule 13 ignored) -> `NameError: name 'inspect' is not defined` while `rich/console.py` loads |
| rich_4077 | 22 | 11.1 | 0 | 0 | +0/-0 | 4-min timeout; no edit; sent `python3 -c "import io; print(io.TextIOBase().isatty())"` three times and never opened `rich/file_proxy.py` (rule 14 ignored) |

Findings:
- **Rule 12 is the first rule to change behavior.** 0 patches touch test files
  (iteration 7: 1) and requests_7315 self-corrected mid-task, which un-blocks the
  one task the harness could not grade at all in iteration 7. That fix is
  invisible locally (the wheel confound hides it), so it is the strongest
  argument for a real submission of this bundle.
- **Rule 13 backfired.** rich_4070 was the only task where "defer imports" was the
  assignment, and the agent deleted 13 import lines instead of deferring them -
  more than iteration 7's eight. The rule was read (the model even quotes hard
  rules when it self-corrects), but the mechanical recipe was not enough, so
  iteration 9 gives a check that can be executed: `grep -n` the name and count its
  uses before deleting the line.
- **Rule 14 was ignored** on the one task it was written for: rich_4077 sent the
  same `io.TextIOBase().isatty()` probe three times and never edited
  `rich/file_proxy.py`.
- **Pace rules were not obeyed.** `read_file` calls: 13, 11, 8, 8, 7 in the five
  no-edit tasks (cap was 4); 8/10 timed out (iteration 7: 6/10); 5/10 ended with an
  empty patch (iteration 7: 4/10). The correlation is clean: the only tasks that
  edited by call 4 (15588, requests_7315, requests_7427) spent 3-5 reads; every
  other task spent 7-16 reads and edited late or never. The pace section sat at
  the bottom of a 278-line prompt, after nine other sections - iteration 9 moves
  it to the top and turns it into a call-by-call script.
- **Edit hygiene costs calls.** fastapi_15588's two failed edits both used
  `old_string` copied from a `read_file` output cut by the 10,000-character cap;
  each failure cost a retry plus a re-read (~15 s per call).
- The unlearnable three stayed unwinnable (15588's exact string, 15280's April
  Fool's message, 15661's seven-name `scripts/prepare_release.py` interface);
  15588's patch is now functionally complete and fails only on the message text.
- Budget: mean 236 s, slowest 252 s -> 9.9 h projected for 120 tasks; 12.4 s per
  model call over 191 calls. s/call is stable across iterations (12.4 vs 12.8), so
  the only two levers left are fewer calls per task and a longer cap.

## Iteration 9 plan (edit by call 6, smoke-test the import)

Hypothesis: iterations 7-8 added rules that the model reads but applies too late,
because they are buried at the bottom of a long prompt, and because nothing forces
a check for the two mistakes that killed the close tasks (a deleted import, a
caller-not-owner edit). Salience plus a mechanical post-edit check should convert
near-misses into patches and patches into resolves.

Changes:
- `prompts/system.md`: the `## Pace` block moves directly under the intro, before
  the hard rules, and becomes a call-by-call script - localize by call 2, decide
  by call 4, **first edit by call 6**, verify by 12, `submit_patch` by 16. The old
  bottom `## Pace` section is deleted, and the read cap drops from 4 to 3. Hard
  rule 13 now requires `grep -n "<name>" <file>` before deleting any import line
  and calls out uses in class bodies, default arguments and annotations. Rule 14
  gains the inherited-method recipe (`FileProxy` extends `io.TextIOBase`; define
  the method in the named class and delegate). New rule 16: after the edits, run
  `python3 -c "import <module>"` (`PYTHONPATH=src` for `src/` layouts) - the one
  call that catches rich_4070's `NameError`. "Editing reliably" adds the
  truncated-read anchor rule (`sed -n 'X,Yp'`, never copy across a cut). Strategy
  items 7-8 (duplicates of rule 12) are removed; Strategy 6 names the smoke test.
- `eval_config.yaml`: `max_time_minutes` 4 -> 4.5. Worst case is now
  `(270 + 60) * 120 / 3600 = 11.0 h`, still an hour under the 12 h limit.
  Iteration 8 hit the cap on 8/10 tasks, so 30 extra seconds is the cheapest
  extra call budget available.
- `diagnose_traces.py`: counts import smoke tests per trace and flags patches
  submitted without one; prints the installed sandbox module's path-injection
  symbols and `execute_fast_path` source (probe) so the src-layout wheel confound
  can be monkeypatched in a later iteration instead of guessed at.
- `eval_phase1.py`: `RUN_TAG='iter9'`.
- `verify_prompts.py`: asserts the new Pace heading and position, the smoke test,
  the rule-13/14 wording, the truncated-read rule and the 4.5-minute cap;
  success line says iteration 9.

What to compare with iteration 8: tasks with no edit (5/10), empty patches
(5/10), timeouts (8/10), first-edit call index (3/3/4/4/16 for the tasks that
edited), `read_file` calls (3-14), patches deleting imports (13), import smoke
tests (new metric, 0 in iteration 8), resolved (0/10 and 0/7), s/call (12.4).

## Iteration 9 extension (requested while iter9 was unrun): SFT export, frozen hold-out, sandbox src-layout fix, Gate-1 cell

Four requested changes landed after the iteration 9 plan edits. Nothing in
`submission/` changed, so the dataset version and the scored bundle are
unchanged; **cells 5, 14 and 18 must be re-pasted** (5 and 14 were already
DIFF for iteration 9; 14 and 18 gained more changes now).

### `training/export_sft.py` + `training/holdout_tasks.json` (new; run locally with Python 3.13)
- One example per task: system = `prompts/system.md` with
  `{problem_description}` rendered; user = a `build_agent_prompt`
  reconstruction (HARNESS_README 5.2; the "0-5" standard instructions are
  marked RECONSTRUCTED until the diagnose cell captures the real text from
  `results/logs/*.log`); assistant = one turn whose `tool_calls` are
  `edit_file`/`write_file` calls built from the gold diff plus a final
  `submit_patch()`. `submit_patch` takes no arguments (HARNESS_README 6.1), so
  the patch cannot ride on that call; it rides on the preceding edits.
- Every emitted call is replayed against the task snapshot before the example
  is written. A separate reverse-apply check (apply the emitted calls, then
  un-apply the gold hunks) confirms all 126 examples return exactly to the
  snapshot: 126 checked, 0 errors.
- Outputs in `training/data/`: `sft_train.jsonl` (102), `sft_holdout.jsonl`
  (24), `manifest.json` (input hashes, skipped list, template notes). Three
  tasks are skipped by the default 40k-char patch cap (`fastapi_14609`,
  `fastapi_15745`, `rich_3930`); raise `--max-patch-chars` to include them.
- Hold-out frozen at 24 tasks: the 10 dev-sample tasks + 8 fastapi + 6 rich,
  picked at evenly spaced indices from the non-env-blocked pool so the picks
  spread instead of clustering. Regenerate/verify with
  `python training/freeze_holdout.py --check`. `requests_7315` carries
  `harness_blocked`; the three src-layout tasks carry `src_layout`.
- Snapshot finding: snapshot `.git` HEAD differs from the `base_commit` in
  `tasks.jsonl` for every sampled task, but content checks (15661's new file
  absent, rich_4070's pre-gold imports, requests_7315's gold lines present)
  show snapshots are pre-gold, so they are valid as the verification baseline
  - they are exactly what the agent starts from.

### `eval_phase1.py`: src-layout wheel fix (no longer waiting on the probe output)
- The probe found its target statically: the competition ships `sandbox/setup.py`,
  whose `execute_fast_path()` writes `workspace_paths.pth` with the workspace
  root and its immediate subdirectories, which `site.py` APPENDS after
  site-packages. A released wheel then shadows the workspace source for
  src-layout repos (`httpx_3672`, `requests_7315`, `requests_7427`).
- The eval cell now self-locates the setup script (installed `swegemma` package
  and the read-only `DATA_DIR/sandbox` copy), rewrites the `write_text()` to
  also emit executable `import sys; sys.path.insert(...)` .pth lines for the
  workspace root and package/`src` subdirectories, and prints a `[src-fix]`
  report. `PATCHED` means this run's httpx/requests numbers are trustworthy
  for the first time; anything else is spelled out for the next iteration.
- Verified locally against the shipped `sandbox/setup.py`: the patched file
  compiles, the generated `.pth` puts workspace then `workspace/src` ahead of
  site-packages at interpreter startup, and a second run reports
  `already patched`.
- Dev-loop measurement fix only; it never touches `submission/` or
  `submission.zip`.

### `measure_adapter_kv.py` (new cell, Gate 1)
- Starts vLLM twice (ports 8111/8112; no adapter vs the sample adapter in a
  copy of the submission), reports the GPU KV cache size from the server log
  or the `/metrics` `num_gpu_blocks * block_size` fallback, the served
  `max_model_len`, start time, and whether the sample `lora_B` weights are all
  zero. Prints a verdict against the 10-30k-token prompt range. Run once
  before the main vLLM cell; skip it for a scored run.

### `diagnose_traces.py`
- Prints the `[src-fix]` report and 5000 characters of the first
  `results/logs/*.log` from the `You are evaluating...` marker, capturing the
  exact `build_agent_prompt` text for `export_sft.py`.

### Leaderboard submission
- `docs/leaderboard_submission.md` is the one-submission walkthrough plus the
  calibration rules for comparing the hidden score with the local 0/10.

## Iteration 9 Result (0/10, and why it is not a regression of the 2/10)

Read from the run baked into the notebook outputs (cells 11/14/18). Config was
current (thinking on, `max_output_tokens` 8192; `eval_config`: 120 s, cap
4.5 min, 30 turns, 30 calls), but the src-fix did **not** apply this time:

```
[src-fix] pattern not found in .../swegemma/sandbox/docker.py
[src-fix] found but not writable: /kaggle/input/.../sandbox/setup.py (Read-only file system)
[src-fix] WARNING: no sandbox setup script was patched
```

So httpx_3672 / requests_7427 / requests_7315 are **still wheel-centred and
ungradable locally** this run.

| Task | Calls | s/call | First edit | Edits | Patch | End | Why it did not resolve |
|---|---|---|---|---|---|---|---|
| fastapi_15023 | 27 | 10.2 | none | 0 | 0 | 4.5-min timeout | NO EDIT ATTEMPTED (15 `read_file`) |
| fastapi_15280 | 29 | 6.0 | call 28 | 2 | 853 | 30 turns | April Fool's task; `TypeError: api_route() got 'prompt'` |
| fastapi_15588 | 16 | 12.1 | call 5 | 4 | 954 | exit 1 | hidden message string (`must be a single line`); 18/24 pass |
| fastapi_15589 | 20 | 13.8 | none | 0 | 0 | 4.5-min timeout | NO EDIT ATTEMPTED (**resolved in iteration 3**) |
| fastapi_15661 | 16 | 17.3 | none | 0 | 0 | 4.5-min timeout | NO EDIT ATTEMPTED (7 `read_file`) |
| httpx_3672 | 22 | 12.4 | call 17 | 3 | 1467 | timeout, exit 2 | wheel confound (`httpx.Stream`) |
| requests_7315 | 17 | 7.7 | call 4 | 1 | 522 | exit 1 | wheel confound; the patch is the exact gold change |
| requests_7427 | 17 | 16.1 | call 3 | 2 | 1030 | timeout, exit 1 | wheel confound |
| rich_4070 | 23 | 9.8 | call 17 | 8 | 1807 | 30 turns | 6 import lines deleted; repeat storm (5 x one `edit_file`) |
| rich_4077 | 21 | 12.9 | none | 0 | 0 | 4.5-min timeout | NO EDIT ATTEMPTED (**resolved in iteration 3**) |

Summary: Resolved 0/10, mean 237 s, 6/10 timeouts, **4/10 empty patches (all 4
are the timeouts)**, 0 patches touching tests, 11.4 s per model call.

### Why the 2/10 is not comparable

Iteration 3 resolved 2/10 (fastapi_15589, rich_4077) under a **30-minute cap and
50 tool calls**. Iteration 5 cut the wall clock to 5 min (`30 -> 5 min`), and
iterations 6-9 ran 4-4.5 min with 30 turns. At the measured 11.4 s per call a
4.5-min cap is about 20-23 calls, and the per-task cap cannot be raised much:
at 4.5 min the 120-task run already projects 11.0 h against a 12 h limit.

### The decisive variable is the first-edit call index

The correlation holds across every task in the run: **an edit at call 3-5
produces a real patch; an edit at call 17-28 or never produces a timeout or an
empty one.** The four tasks that ended with an empty patch (15023, 15589,
15661, 4077) are exactly the four with no edit at all, and an empty patch is an
automatic zero whatever the model's reasoning quality was. The two tasks that
resolved in iteration 3 are two of those four.

The read budget is the mechanism: the no-edit tasks spent 6-15 `read_file`
calls from a ~20-call clock (rule: at most 3), while the two tasks that edited
early spent 1 and 5. `NO EDIT ATTEMPTED` fires on 4/10 tasks.

### Regressions worth watching

- rich_4070 deleted 6 import lines again despite rule 13, and hit a 5x repeat
  storm on one `edit_file` plus 6 malformed calls (iteration 8: 13 deleted, no
  storm).
- fastapi_15280 got closer (a real `vibe()` patch) but is the unlearnable
  April Fool's task, so it cannot score.
- Rules 12 and 16 did hold: 0 test-file edits, and import smoke tests appear in
  4 traces (15588, 15589, 7315, 4077) where iteration 8 had 0.
- `[prompt capture] from fastapi_15023.log (marker at -1)` - the
  `build_agent_prompt` capture still failed, so the SFT user turn in
  `export_sft.py` remains RECONSTRUCTED.

### What this changes

Tuning against the local 0/10 at this cap is measuring the clock, not the agent.
Before another prompt iteration, either (a) accept the local metric as "patch
delivered or not" and optimise first-edit latency directly, or (b) submit the
current bundle to get the one number that is not bound by our own cap.

## Iteration 10 Prep (call cap + pace alignment)

**Status: prep only.** Iteration 10 has never been run, locally or hidden, so no
iteration-10 numbers exist anywhere - the last run in this log is the iteration 9
result above, and `leaderboard_submission.md` is a plan with blanks. `RUN_TAG`
was moved to `iter10` as the tag the next scored run will use; the tag is not
evidence of a run.

Nothing in the scored path had changed when this prep began; these are the first
changes of the iteration. Two harness rules (HARNESS_README 6 and 6.1) decided
the numbers:

- `budget_warning` ("Only X tool call(s) remaining (Y/Z used). Finalize your
  edits and call submit_patch soon.") is injected into every tool result only
  when `budget.tool_calls >= 20`, and only once `remaining <= 10`.
- With `max_tool_calls: 30` that warning first appeared at call 20 - about
  228 s into the 270 s clock at iteration 9's measured 11.4 s per call, i.e.
  with three calls left. 6 of 10 tasks died on the clock and 4 of them with an
  empty patch, which scores zero automatically.
- `max_tool_calls: 20` puts the warning at call 10 with ten calls (114 s) of
  budget left, and `20 x 11.4 s = 228 s` means the call cap now stops the task
  before the clock does. The harness extracts and grades the working tree even
  when `submit_patch` was never called (README 8.1), so a forced stop still
  scores an early edit.
- `max_turns: 24` keeps `max_tool_calls` the binding limit, so the budget that
  carries the warning is the one that ends the task.

`system.md` `## Pace` was rewritten to match: 11 s per call, 20 calls, "by call
4" for the first edit, "by call 15" for `git diff` plus `submit_patch`, and it
now names the `budget_warning` field and says `get_status()` costs a turn even
though it does not count against the cap. The assert cell (cell 5 /
`verify_prompts.py`) pins the new invariants - `20 <= max_tool_calls <= 24`,
`max_tool_calls <= max_turns <= 26`, "20 tool calls", "budget_warning" and "by
call 4" in the prompt text - so a stale mounted dataset or a later edit that
silently disables the warning fails loudly. `RUN_TAG` is now `iter10`.

Known inconsistency, not fixed: the SFT dataset (`gemma4-devagent-sft-data`,
already uploaded, and the run in flight trains on it) embeds the **old**
`system.md` and the old budget block (`max_tool_calls: 30`), because
`export_sft.py` renders both from disk at export time. Re-running it picks up
the new values automatically, so regenerate before the next training run.

Held back for a later iteration: removing `read_file` from `agent.yaml`. The
read-storm is the observed mechanism behind the no-edit tasks (6-15 reads
against a stated cap of 3), but the call cap plus the in-band warning is one
variable; that would be two.

## Post-A/B training-side fix: the assistant turn is no longer the thing that
gets cut

Iteration-log context: the A/B (both arms at 1/10, resolved rich_4077 in both)
closed out the current LoRA as "no measurable effect", which makes whatever the
next training run does the thing that changes. Two defects of Cell F were left
open in that runbook - both now fixed in code, verified offline against a
Gemma-shaped stub tokenizer, and documented against the plan:

- **Right-truncation cut the loss target.** `build_sequence` sliced
  `input_ids[:max_len]`, so the tail - the assistant turn, the only part the
  loss covers - was what disappeared on long examples, and "prompt alone
  exceeds max_seq_len" skipped two examples entirely (this is also why the
  torch backend built 100 sequences while the Unsloth path built 102). It now
  LEFT-truncates the prompt: BOS stays at index 0, the surviving prompt
  segment shifts down by `drop = n - max_len`, and the whole assistant turn
  survives on every example. The returned row carries `prompt_truncated` and
  the run log prints `N prompt-left-truncated` instead of hiding the cut in a
  skip. Changed in both `training/train_lora_sft.py` and
  `notebooks/cells/train_lora_sft.py` (synced into the notebook and
  `CELLS_TO_PASTE.md` by `notebooks/sync_cells.py`).
- **Verified, not just written:** `tests/test_truncation.py` pins the math
  with a stub whose `apply_chat_template` emits `<bos>` first and appends the
  `<start_of_turn>model` token only in the generation render (the shape the
  real template has). Eight checks - fits unchanged, over-long keeps the
  assistant whole with loss starting exactly at the shifted boundary, ids
  match the documented shift, prompt-far-over-limit still trains - all pass
  against both copies. For the exported set this puts the big gold patches
  back in the trainable tail instead of the cut-off one.

Not touched: `submission/` (the scored bundle), `RUN_TAG`, the hold-out list,
anything serving-side. The change affects the next training run only, and the
regenerated dataset needs a Kaggle version update before that run anyway
(because the export also picks up the iteration-10 system.md).
## Iteration 10 Result (1/10, trusted 1/7 - the call cap did not move the number)

First iteration-10 run, from the adapter notebook. Config mounted and asserted
(cell 5 passed before this run): call cap 20, `max_turns` 24, the `## Pace`
block with "by call 4", and Cell R finished in the adapter arm (820 tensors,
vision keys 0, sha256 96f8001c...). RUN_TAG `iter10`. The src-fix did **not**
apply again, for the same reason as iteration 9:

```
[src-fix] pattern not found in .../dist-packages/swegemma/sandbox/docker.py
[src-fix] found but not writable: /kaggle/input/.../sandbox/setup.py (Read-only file system)
```

So httpx_3672 / requests_7315 / requests_7427 remain wheel-confounded, and the
trusted subset still excludes them.

| Task | Calls | s/call | First edit | Edits | Patch | End | Why it did not resolve |
|---|---|---|---|---|---|---|---|
| fastapi_15023 | 19 | 15.9 | call 10 | 6 | 4414 | 4.5-min timeout | 3 import lines deleted again (StreamingResponse moved, imports dropped); also the inline_snapshot confound |
| fastapi_15280 | 20 | 14.2 | call 21* | 1 | 0 | timeout | April Fool's; motion toward `vibe()` but nothing submitted |
| fastapi_15588 | 7 | 41.4 | call 6 | 1 | 885 | timeout | patched sse.py but broke it - `_check_id_no_null` renamed while call sites still use the old name (no import smoke test, rule 16) |
| fastapi_15589 | 17 | 16.8 | call 8 | 1 | 0 | timeout | wrote the fix but the clock beat the submit; the class of loss the call cap was meant to remove |
| fastapi_15661 | 14 | 20.5 | none | 0 | 0 | timeout | NO EDIT ATTEMPTED (7 reads + 7 commands) |
| httpx_3672 | 20 | 13.6 | call 19 | 2 | 695 | timeout | wheel confound; `httpx.Stream` missing |
| requests_7315 | 16 | 12.5 | call 4 | 1 | 522 | exit 1 | wheel confound; the patch is again the exact gold change with the guard deleted - the wheel grades it wrong |
| requests_7427 | 6 | 45.8 | call 4 | 1 | 1468 | timeout | wheel confound; patch direction real (`should_bypass_proxies` boundary matching) |
| rich_4070 | 14 | 20.1 | call 3 | 3 | 2002 | exit 1 | 6 import lines deleted AGAIN + a literal `

` line left in logging.py; 123/124 pass but the loop still self-sabotages |
| rich_4077 | 16 | 7.8 | call 10 | 1 | 396 | **resolved** | 6 import smoke tests this time; the pace block finally paid off on this task shape |

Summary: **Resolved 1/10, trusted 1/7.** Timeouts 8/10, empty patches 3/10
(down from 4), mean 17.5 s/call (148 calls), mean agent time 258 s, projected
full run 10.6 h. Only fastapi_15589's shape (wrote the fix, was mid-read when
the clock fired) is a *new* failure mode the call cap was specifically meant to
eliminate; zero empty patches cite `budget_warning` miss.

### What iteration 10 actually changed

- The budget warning **worked** - 7/10 tasks invoked `submit_patch` or had enough
  calls to get there; empty-patch timeouts dropped 4 -> 3. But 8/10 still hit the
  4.5-min clock at 17.5 s/call, so the call cap at 20 is NOT the binding limit
  yet (20 x 11.4 predicted 228 s of work; 17.5 x 20 = 350 s, already over).
- The adapter contributed exactly the same 1/10 as base did in the A/B (the
  adapter arm is not a learning signal at the current cap and prompt mix).
- The recurring self-sabotage is unchanged: import lines deleted in the same
  2 tasks (15023, 4070) despite rules 12 and 13, and rule 16 (import smoke
  test) was skipped in 4/10 patches. These are SFT targets, not prompt work -
  the next lever is the training set regeneration + DDP run, not more
  pruning of system.md.

### Reading

The 30-call baseline at a 4.5-min clock was measuring the clock, not the
agent; the 20-call cap made the budget warning fire in-band at call 10 but
did not change the outcome on this 10-task sample (1/10 -> 1/10). Iteration
3 got 2/10 only with a 30-minute/50-call allowance. **The gap to submission
quality is structural, not prompt tuning.**

Not touched: `submission/` content, HOLDOUT, the SFT export. Iteration 10 is
otherwise unchanged from the prep entry above.

## Training-side fix (v20): a checkpoint from another recipe can no longer take the run down

The v19 Cell F session on Kaggle (log 2026-10-11) ran the right code - `cell
revision: v19-same-loss-path` matches the trainer's own line - and the ladder
worked: the unsloth loader dropped out with the documented `repeat_kv()` shape
error, the torch loader walked 512 -> 8192 and PASSED at 8192 with a 12.32 GiB
peak, and only 21 of the 102 prompts needed left-truncation there (the sharded
single-process path has per-card room the DDP path does not: Cell D's guard caps
at 1792, where all 102 prompts are cut).

Then it died at `[5/6]`, inside `Trainer.train()`, before a single optimizer
step, with ~400 lines of

    size mismatch for base_model.model.model.language_model.layers.N.self_attn.q_proj
    .lora_A.default.weight: copying a param with shape torch.Size([16, 5376]) from
    checkpoint, the shape in current model is torch.Size([8, 5376])

**The cause is a stale checkpoint, not the trainer.** `/kaggle/working` survives
a session, `newest_checkpoint()` took whatever was newest under
`lora_out/torch/`, and `checkpoint-13` there is from the pre-diet **rank-16,
7-projection** recipe (commit `63172d7` moved the adapter to rank-8 q/v). peft's
`set_peft_model_state_dict` then rejected every adapter tensor. The cost was
purely ordering: the ladder, the model load and both loss-path probes had all
succeeded before it raised.

**The fix (v20, `SCRIPT_REVISION = 'v20-recipe-check'`)** is in both copies:

- `lora_recipe(rank)` spells what peft records in `adapter_config.json`
  (`r`, `lora_alpha`, `target_modules`), and `lora_config_mismatch()` reads the
  checkpoint's own config and returns the sentence explaining the refusal.
- `resumable_checkpoint()` returns the newest checkpoint this run can actually
  load and **moves** the ones it cannot to `<out-dir>/stale_checkpoints/` - not
  deleted, because that directory is usually the only copy of a trained
  adapter, and not left in place because Trainer's `save_total_limit` rotation
  globs `checkpoint-*` in the same directory. A stale checkpoint *below* a
  usable one is left alone entirely.
- Cell F resumes through it, prints the recipe it trains next to
  `trainable parameters`, and prints `NOT resuming a checkpoint from another
  recipe -- checkpoint-13: r=16 there, 8 here; moved to ...` when it fires.

**Verified offline** (no torch/GPU on this machine): `notebooks/sync_cells.py
--write` then a plain pass (5/5, notebook round-trips byte for byte),
`py_compile` on both copies, `tests/test_lora_preflight.py` **112/112** (18
new checks: the refused/kept/resumed cases above, plus the AST/text check that
the resume goes through the recipe check instead of the raw
`newest_checkpoint()` and that the printed recipe matches the loader's
`lora_alpha`), `tests/test_truncation.py` 8/8,
`tests/test_declared_model_fallback.py`, `tests/test_cell_r.py real`
(REAL, 820 tensors). The rank-16/rank-8 shapes are the log's own numbers, so
the mismatch class is pinned by a test that would have failed before this
commit.

Not touched: the ladder, the guard, the loss path, the submission bundle. One
thing this session did NOT fix: `memory_allocated()`/`max_memory_allocated()`
answer for the current device only, so on the sharded path every rung's peak is
cuda:0's and the guard never looks at the card that holds the head. The probe is
a real forward+backward and would have OOMed there, so the risk is a rung
refused or accepted on the wrong card's numbers - worth measuring per device
next.

## Iteration 10 hidden result: 0.10 - the >0.05 branch fired

Reported 2026-10-11. The hidden (leaderboard) score of the iteration-10
submission - the bundle the leaderboard checklist records as spent on this
exact tree - is **0.10**: about **6 of ~60 visible tasks** at the written
0.017-per-task conversion, or ~12 of ~120 if the rate holds across the full
split.

Against the calibration written down before the score
([leaderboard_submission.md](leaderboard_submission.md)), the **>0.05 branch
fired**: the hidden pipeline is materially easier than the local sandbox, as
that branch anticipated (no wheel shadowing there; `inline_snapshot`/`httpbin`
present). Consequences, straight from that document:

- Resolution is demonstrated, so the condition for collecting a reward signal
  is met: RFT/GRPO is worth doing.
- The local 1/10 / trusted 1/7 is from now on a pessimistic floor, not a rate
  estimate, and the "what would training change" argument has to stand on the
  hidden rate instead of the local one. On the hidden rate alone the headroom
  is ~90% of the visible set, and a next submission with unchanged prompts
  and config but a post-training adapter becomes a controlled comparison the
  local A/B could never give.
- The second-submission gate is unchanged: no resubmission until a local
  change moves the trusted subset (next: the SFT regeneration + the DDP
  training run) or the src-fix changes the source of the local number.
- src-fix status unchanged: it did not patch locally (read-only mount), and
  the hidden pipeline runs the hosts' environment, not this notebook's patch,
  so no visible resolution is attributable to it.

What the number cannot do is attribute failures: the hidden pipeline exposes
no traces, so which of the ~54 unresolved visible tasks failed and why is
unknown. The behavior-shaped modes in the local traces (deleted import lines,
no-edit clocks, empty patches) remain the candidates the training set targets;
this score neither confirms nor contradicts that attribution.

### Provenance of this number

The scored Kaggle notebook version was retrieved on 2026-10-11 and archived
unmodified at `.freebuff/backup/adapter-notebook-scored-iter10-download.ipynb`
(sha256 `adcf6b84a965cf1530e1efa94fa212a35d8645593afcd2c0893fad6430024acf`,
517,235 bytes, single-line JSON, 0 CR / no BOM, inputs intact: competition
149921, datasetVersions 20507977 / 20529783, modelInstanceVersion 897258,
`nvidiaL4`, internet off). Its cells are the scored set - Cell R as of
`b17c5db` (the pre-`036190f` check) plus the four cells whose only difference
from HEAD is a trailing newline added by the `43428f0` sync - and its outputs
match the tracked notebook's, `Resolved 1/10 (iter10)`, trusted `1/7`. The
working-tree notebook was restored to commit `0528335`, so the file on disk
equals the committed artifact; the archive is a reference copy, not the file
to import.

## SFT dataset freshness, verified against Kaggle (2026-10-11)

The iteration-10 prep entry left one warning: the attached SFT dataset embeds
the old `system.md` and the old budget block, so regenerate the export before
the next training run. That is now done and proven end to end.

- **A fresh export is byte-identical.** `python training/export_sft.py
  --out-dir .freebuff/sandbox/export_check` (2026-10-11, exit 0) wrote
  sft_train.jsonl / sft_holdout.jsonl / manifest.json, all three equal to
  `training/data/` byte for byte (sha256 61e327dc65d5817c / d1defbead0e5d736
  / 944dd05c85e3ec0c). The manifest's input hashes match the current
  `submission/prompts/system.md`, `submission/eval_config.yaml` and
  `training/holdout_tasks.json` under the script's own LF-text hashing, and
  the first training example carries the iteration-10 pace block verbatim
  (`Pace: spend the clock like this`, `20 tool calls`, `by call 4`,
  `budget_warning`).
- **The attached trainer is v20 and carries the truncation fix.**
  `training/data/training/train_lora_sft.py` equals `training/train_lora_sft.py`
  (74,272 B, sha256 5459f179ab30c684), prints `SCRIPT_REVISION =
  "v20-recipe-check"`, contains the left-truncation and recipe-check code, and
  py_compiles; its Kaggle-cell twin (`notebooks/cells/train_lora_sft.py`) also
  compiles.
- **Kaggle serves exactly these bytes.** `kaggle datasets files
  bokhangnghunh/gemma4-devagent-sft-data` lists the latest version created
  2026-10-11 04:59 UTC (= 23:59 local on 2026-10-10, seconds after the v20
  payload refresh); a full download is byte-identical to `training/data/` for
  all four files: train_lora_sft.py 74,272 B sha256 5459f179ab30c684,
  sft_train.jsonl 3,951,094 B sha256 61e327dc65d5817c, sft_holdout.jsonl
  954,159 B sha256 d1defbead0e5d736, manifest.json 2,523 B sha256
  944dd05c85e3ec0c. Nothing to republish.

So the next training session only has to attach the latest version of
`bokhangnghunh/gemma4-devagent-sft-data`; Cell D prints the copied trainer's
size + sha256 and both trainer copies print their revisions, so the session
log proves on the spot which trainer and which SFT data were mounted.

The >0.05 re-derivation the calibration demands is written in
[training_plan.md](training_plan.md), "Status update at iteration 10 hidden
(0.10): what training has to change", together with the next submission's
spec and the decision rule for reading its hidden delta.

## v20 trained on Kaggle: the first real adapter, and what proves it (2026-10-11)

The DDP session ran and the notebook came back with its outputs, so stage 1 has
a run behind it, not a recipe. Everything below is those outputs (in the
notebook now committed) plus local byte checks.

- **The right code and the right data were mounted.** Cell D printed `trainer
  script: 74272 B sha256 5459f179ab30` - the size and hash of the v20 trainer
  verified against the dataset version earlier the same day - and all four
  workers printed `trainer script revision: v20-recipe-check`. The data came
  from `/kaggle/input/datasets/bokhangnghunh/gemma4-devagent-sft-data/`
  (`sft_train.jsonl -> 102 examples`), and the chat template
  (`94899c0f...`, 16,934 B) matches the served checkpoint.
- **The run finished.** Four ranks, `pinning the whole model to cuda:N (no
  sharding)`, `DDP finished in 672s`; four logging steps, losses 2.115 -> 1.891
  -> 1.883 -> 1.938, `train_loss 1.957`, `train_runtime 355.6` s, `102
  sequences` built with 0 skipped and every prompt left-truncated at the chosen
  1,792-token rung, then `wrote adapter to /kaggle/working/lora_out/final_adapter`.
- **v20's recipe guard fired, which is the v19 failure staying dead.** Cell F
  (the single-process fallback cell) found `resume point:
  /kaggle/working/lora_out/torch/checkpoint-13` and resumed it, while the
  rank-16 `checkpoint-13` from the pre-diet recipe sits in
  `lora_out/torch/stale_checkpoints/` - Cell Q reports that one as 599 lora_B
  tensors / 509.4 MiB / r=16 / regex targets against the resumed r=8 q/v
  checkpoint. The v19 session died on exactly that mix with a 400-line shape
  mismatch; here it is a moved directory.
- **The adapter is a real update, judged by value and not by dtype.** Cell F's
  [6/6] block and Cell Q both read `110 lora_B tensors, 6,225,920 values, 41.8
  MiB`, `language_model: 110/110 non-zero, |value| 0.0008606 .. 0.002883`,
  `VERDICT: REAL`. The competition's own `sample_submission` adapters read 2
  lora_B tensors, r=4, all-zero, `VERDICT: NO-OP` in the same cell - so the cell
  distinguishes a trained adapter from the no-op it replaced.

### The artifact that was swapped in, verified

`submission/adapters/main_lora/` now holds the adapter the run wrote:

| file | bytes | tensors | sha256 |
|---|---|---|---|
| adapter_model.safetensors | 43,859,880 | 220 (110 A + 110 B) | `b2e2f270e37cce323b170de65c67e974894e1a9ad4ec44c27a6f426e0dcceaf7` |
| adapter_config.json | 1,195 | - | `8c8d170712d9d7deb7123d92a7bb334aa6698157f6cfe4dc2bd1f0e4320c67c6` |

Read here by parsing the safetensors header and the values: 60 layers, `q_proj`
+ `v_proj`, r=8, alpha=16, base
`/kaggle/input/datasets/mitahi1810/gemma-4-31b-it-unsloth-bnb-4bit/...`,
**110/110 lora_B non-zero, |B| 0.0008606 .. 0.0028828** - the same tensor count,
value count, file size and magnitude range Cell Q printed for
`/kaggle/working/lora_out/final_adapter`. Every digit the log printed agrees;
byte-identity with the *session's* file is not provable from this machine (that
session is gone, and Cell Q hashes nothing), so it is recorded as the strongest
consistency available rather than as a hash.

**The Kaggle submission dataset already carries exactly these bytes.**
Downloaded `bokhangnghunh/gemma4-devagent-submission` (38.7 MB, 2026-10-11) and
compared it file by file with `submission/`:
`adapters/main_lora/adapter_model.safetensors` is sha256 `b2e2f270...` -
identical - and every other bundle file matches too (`agent.yaml`
fbef294ae5dc1d0c, `configs/sampling.yaml` 1e43c84a3fd0c358, `eval_config.yaml`
629d8c8e957e8ef8, `prompts/analyzer.md` d34f1b373a89b6d9, `prompts/system.md`
e2f754650925fc9b, `sub_agents/code_analyzer.yaml` c26c3daed10cf481,
`skills/repo_navigation/SKILL.md` empty in both). The only local extras are
`dataset-metadata.json` and the `adapters/main_lora/old/` backup, neither of
which is in the bundle - so keep `old/` out of any re-upload, or it ships a
second 41.8 MiB copy of the same adapter inside the bundle.

So the adapter swap needs no new dataset version. It also means the dataset no
longer holds the pruned 820-tensor file that 0.10 was measured on, which is what
makes the next submission a controlled adapter-only change against it.

### Tool fix this session forced

`notebooks/sync_cells.py --write` refused the notebook Kaggle handed back
(`AssertionError ... unexpected source convention - refusing to write`): a
Kaggle download stores each cell's `source` as **one string**, not the list of
lines this repo writes, so the old assert saw a string of characters instead of
lines. The write path now normalises either form (the check still reports the
string form as drift, because it is not the serialisation that round-trips).
After `--write` the plain pass is 10/10 and the notebook's run outputs are
intact - only the representation of the cell sources and the JSON layout change.

## Which dataset a session attaches, and the pinned version that nearly ate the swap (2026-10-11)

Two datasets, two sessions, and they are not interchangeable:

| dataset | holds | attached by |
|---|---|---|
| `bokhangnghunh/gemma4-devagent-sft-data` | the trainer script + 102 train + 24 hold-out examples + `manifest.json` | the training notebook only (Cell D copies the trainer out of it) |
| `bokhangnghunh/gemma4-devagent-submission` | the scored bundle: prompts, configs, `agent.yaml`, `adapters/main_lora` | the serving notebook only |

The SFT set is never attached to a scoring session and the submission bundle is
never attached to a training one. The adapter-swap runbook's step 2 previously
listed the SFT dataset among the serving session's inputs; it is corrected, and
the answer to "why do I need another dataset" is: only the training session does,
and only for the trainer and the examples.

**The submission dataset's version history matters more than its existence.** The
API reports 16 versions; the two that matter are v15 (2026-10-10T05:39:04Z,
"Iteration 10 v2: pruned adapter, enabled in agent.yaml") - the 820-tensor
rank-16 bundle that scored 0.10 - and v16 (2026-10-11T10:13:23Z, "Update new
lora"), which is the trained rank-8 adapter, downloaded and byte-verified against
`submission/` earlier today. The trained adapter is therefore published; nothing
is pending on the dataset side.

**What is pending is the pin.** `notebooks/gemma-4-developer-agent-khang-duong-adapter.ipynb`
carries four `metadata.kaggle.dataSources`, among them `datasetVersion` ids
20507977 and 20529783, captured in the 2026-10-10 session - before v16 existed.
Kaggle honours those ids on import, so a session imported from the committed file
mounts **v15**, the adapter that already scored 0.10, and the swap is lost with
no error: Cell R would rebuild the working copy from v15 and report `r=16` /
820 tensors as a perfectly valid adapter, because its checks are recipe-derived
rather than pinned to a byte count (deliberately, see its header - a hard-coded
payload made it lie the last time the recipe moved). The controls are therefore:
re-point the dataset to its newest version in the session's Data panel, and read
the fingerprint Cell R prints - 220 tensors / `r=8 on ['q_proj', 'v_proj']` /
sha256 `b2e2f270...` is v16, 820 tensors / `r=16` is v15. I found no endpoint
that exposes a dataset version id: `datasets/view` returns all 16 versions with
dates and notes but no ids, and the version-by-number and version-by-id paths I
probed 404. Re-pinning the notebook from this machine is therefore not possible,
and the click stays manual.

**Tooling note.** `tests/test_cell_r.py` starts with
`shutil.rmtree(.freebuff/sandbox)`, so the kaggle CLI environment documented at
`.freebuff/sandbox/kaggle-venv` is deleted by the repo's own verification suite -
which is where it went twice today. It now lives at `.freebuff/tools/kaggle-venv`
and the standing rule says so.

## Version 17 published: the trained adapter, and the fingerprint in the version note (2026-10-12)

The dataset page showed its newest version as 17 hours old, which reads like a
stale lora. It was not: version 16 already carried exactly the trained file, and
a fresh download before publishing proved it again (adapter sha256 `b2e2f270...`,
and every other bundle file equal to `submission/`, file for file). Age is the
upload time of that version, not a property of the weights.

What the re-publish adds is the one thing a human picking a version can see:
**version notes**. v16's note was "Update new lora", which says nothing about
which lora; v17's names it - rank-8 `q_proj`+`v_proj`, 220 tensors, 110/110
non-zero lora_B, sha256 `b2e2f270...`, and that v15 (820 tensors, r=16) is the
bundle that scored 0.10.

- **Published** 2026-10-12T03:21:23Z from `submission/`, staged without
  `adapters/main_lora/old/` and without `dataset-metadata.json`; the CLI
  uploaded the directories as zips and Kaggle ingested them back into the same
  nested tree (`adapters/main_lora/adapter_model.safetensors`, `prompts/`,
  `configs/`, ...), 43,883,853 bytes total, identical to v16's.
- **Verified**: status `Ready`; a download compares file for file with
  `submission/` (diff exit 0); the adapter in it is 220 tensors, 110/110
  non-zero lora_B, |B| 0.0008606 .. 0.0028828, config r=8 alpha=16 on
  `['q_proj', 'v_proj']`; no `old/` directory and no metadata file in the tree.
- **Nothing about the experiment changed.** The hidden comparison this prepares
  is still v15's adapter (which scored 0.10) against the 220-tensor rank-8
  adapter; v17 is that same file with a better label.

### Two CLI traps worth keeping

- `kaggle datasets version -p <dir>` on this checkout **must be given a Windows
  path with backslashes**. `ResumableUploadContext.get_upload_info_file_path`
  flattens only `os.path.sep`, so a forward-slash path (`D:/x/y`) survives as
  nested directories under `%TEMP%\.kaggle\uploads\` that were never created
  and every small file dies with `[Errno 2] No such file or directory` *after*
  the big adapter has uploaded. Both failed attempts exited 1 and created no
  version - a rebuild is atomic - but the 39 MB was uploaded each time.
- A version that reports `Ready` is not immediately downloadable: the first
  download attempts returned `404 ... DownloadDataset` and succeeded a few
  minutes later. Same for `datasets status`, which said `ready` while the
  download endpoint still 404ed.
## The adapter swap ran: pin re-pointed, the trained adapter served, the local read unchanged (2026-10-12)

The serving notebook came back with a completed run against the trained adapter.
It answers the two questions the swap runbook left open: which dataset version
the session mounted, and what the retrained adapter reads locally.

**The pin moved, and the artifact proves which content it served.** The returned
`metadata.kaggle.dataSources` carries datasetVersion `20612894` where the
archived 2026-10-10 return had `20529783`; `20507977`, the competition id and the
model instance id are identical in both files. The submission pin is the one
entry the runbook asked to be re-pointed by hand, and the change is visible in
the run itself: the older return's Cell R read **820 tensors, sha256
`96f8001c...`** - version 15, the rank-16 file that scored 0.10 - while this one
reads **220 tensors, payload 43,827,200 bytes, `r=8 on ['q_proj', 'v_proj']`,
sha256 `b2e2f270...`**, the trained rank-8 adapter that versions 16 and 17 both
carry byte for byte. So `20529783` is version 15 and `20612894` is version 16 or
17. Which of the two cannot be decided from this machine - the API exposes
versions with dates and notes but no ids, and the by-number and by-id paths 404 -
but the served adapter identifies the content, and the content is what the swap
was for. It happened.

**The local read did not move, which is exactly what the plan predicts.** The
eval cell ended `Resolved 1/10 tasks in this run (iter10)` and `Locally
trustworthy subset (7 tasks, wheels/snapshot confounds excluded): resolved 1/7`,
with the same single task resolved, `rich_4077` (353-character patch, 152 s).
Iteration 10's local run read the same 1/10 / trusted 1/7 against the 820-tensor
adapter: two different adapters, one local number. The differences are in the
failure shape - clock timeouts 8/10 -> 6/10, `projected full run ~10.1 h for 120
tasks (limit 12 h)`, mean 13.5 s per model call, `patches deleting imports: 16`,
`patches touching tests: 0`. [training_plan.md](training_plan.md) already says
the local sample stops being a go/no-go once the hidden rate is known; this run
is that prediction confirmed rather than a new result, and it leaves the hidden
score as the only measurement of the swap.

**Two things the run shows that are worth their own line.**

- `analyzer prompt loaded ([analyzer v5] seen in trace): False` for all ten
  tasks, and the same was true of the previous return - so the analyzer
  sub-agent's prompt is not reaching the traces in either run. Unchanged by
  this session, therefore not a regression it introduced, but a prompt that
  never loads cannot be doing anything.
- `[src-fix]` still could not patch: `sandbox/setup.py` sits on the read-only
  competition mount (`[Errno 30]`), so `httpx_3672`, `requests_7315` and
  `requests_7427` remain wheel-confounded and stay outside the trusted subset,
  and 26 env-blocked tasks were skipped when filling the sample, as before.

### Tool fix this session forced

A returned notebook can also arrive with **every cell id freshly assigned**: the
editor replaces ids like `8ee5c828` wholesale. `--write` then found no cell for
Cell R, A, C, D or E and appended five empty duplicates, which would have left
this run's 44 outputs - Cell R's fingerprint, Cell E's per-task table - on
orphaned cells and handed the next import a half-blank notebook.
`notebooks/sync_cells.py --write` now **adopts** the cell whose whole source is
already that source file, renames it to the registered id and keeps its outputs,
and refuses to guess when more than one cell matches. That is the second
representation problem a returned notebook has forced (the first was the
one-string `source`); after the write the plain pass is 10/10, and the notebook
is LF-only with no BOM, 19 cells, 44 outputs and its four inputs intact.

### Provenance

The raw return is archived unmodified at
`.freebuff/backup/serving-notebook-returned-2026-10-12-adapter-swap.ipynb`
(580,683 bytes, the editor's own serialisation); the committed notebook is
617,821 bytes after normalisation. Comparing the two: every cell's source is
byte-identical, and only the cell ids and the outputs differ, so nothing about
the session's code changed and the outputs this entry quotes are the ones thenotebook now carries. The raw archive is a reference copy, not the file to import.

## The harness prompts, read off the swap run's own traces (2026-10-14)

The previous entry asked for two things the notebook never handed back:
`eval_details_adapter-swap/` and `results/traces/`. They arrived, unmodified, in
`D:\Downloads\results` - ten ATIF-v1.7 traces (65-101 KB each, 13-27 steps), the
ten per-task checkpoint JSONs, ten **0-byte** `results/logs/*.log`, and the
`submission/` bundle the session actually served. Everything below is read off
those files, not reconstructed. A reference copy is archived at
`.freebuff/backup/traces-2026-10-13-adapter-swap/` (30 files, 904 KB; the ten
traces together hash to `36c67a4f2413d1b0`), because the download folder is the
only other place they exist.

### What the harness really sends: three fixes to `export_sft.py`

**1. The system turn is `prompts/system.md` verbatim.** All ten traces carry the
same 16,692-character system message, byte-equal to `submission/prompts/system.md`
(sha256 `a53c8e31c37de132...`) - **the literal `{problem_description}`
placeholder still in it**, across four different repos. `render_system()` had been
substituting the problem statement into it, so every one of the 102 training
examples carried a system turn the model is never sent: mean 17,445 chars instead
of 16,692, and 102 distinct system prompts where the harness has exactly one.
That also explains the placeholder's own section title - "The issue, repeated so
it stays in view" - which was written expecting a substitution the harness does
not perform. The export now passes the file through untouched.

**2. Section 5 is `## Instructions:`, and it is constant.** Ten of ten traces
carry the same 747-char block (sha256
`4e17c536dbcfff36d1f2ede1b166d52924e2a124b912105da770a01dca037e41`), which is
what the diagnose cell was trying to capture from `results/logs/*.log` and never
could - the logs came back empty this time too. The reconstructed text it
replaces was invented: item 0 is a `/workspace`-confinement rule ("Do NOT search
outside `/workspace` ... If imports fail, the issue is in the source code"), and
items 1 and 4 name different actions than the reconstruction did.

**3. The statement is verbatim and the layout is framed.** The harness prints
`task["problem_statement"]` unmodified, trailing newline included: the three
fastapi tasks whose statement ends in `\n` show a doubled blank line before the
budget section, and ours had one. The layout section is preceded by *no* blank
line after item 5, is introduced by "The repository is located at `/workspace`.
Here is the directory tree (up to 3 levels):", and sits in a fenced block; the
entries are ordered case-insensitively and no root-level dot entry appears in any
of the ten listings. All three are now reproduced.

Re-exported (`TEMPLATE_VERSION` `iter10-sft-v1` -> `iter11-sft-v2`): 102 train /
24 hold-out / 3 skipped, unchanged; all 102 system turns and all 102 user turns
differ, **0 of 102 assistant turns do** - the gold-patch targets are untouched.
Payload sha256 `7b97e7ebeb8dcd7d` / `3273f6ea47457332` / `a1e7d0460caec436`.

### What the traces do *not* pin

Recorded so the next session does not mistake an approximation for a proof:

- **The layout entry set.** Our listing is a superset: the harness lists `./tests`,
  `./docs`, `./examples`, `./assets` and `./benchmarks` as bare names - it recurses
  into a subset of directories that looks index-driven - and its largest listing
  has 156 entries, above `LAYOUT_MAX_ENTRIES = 150`, so ours truncates. Only the
  framing and the order were derivable.
- **`## Code Intelligence Tools`.** `has_code_graph()` returns True for eight of
  the ten tasks (the graph files exist in `D:\gemma4-workspace\data\...\graphs`),
  yet the section appears in **none** of the ten prompts. It is not necessarily
  wrong to emit it - `submission/prompts/system.md` has a "Code-graph tools"
  paragraph that exists precisely to defuse the mention ("You do not have them;
  use `grep` and `read_file`"), so a run where the harness does attach graphs is
  plausible and the export keeps the section. Flagging it, not changing it.
- **`## Hints:`.** No task in the run had `hints_text`, so that section's exact
  wording is still unverified.

### The analyzer question is closed, and the earlier reading was wrong

The 2026-10-12 entry called the absent `[analyzer v5]` marker "a prompt that never
loads". It is not a bug: `submission/agent.yaml` removed the `code_analyzer`
AgentTool in iteration 7 (0/10 traces called it in iterations 5 and 6), and its
own comment says so. The analyzer prompt is dead **by decision**, so its marker
appearing zero times in the traces (`analyzer`, `code_analyzer`, `[analyzer v5]`:
0 occurrences in all ten files) is the expected reading. The diagnostic line that
prints `False` is written as if the prompt should load; it is the wording that is
stale, not the configuration.

### The ten trajectories, as pacing evidence

Per task, first edit = the call index of the first `edit_file`/`write_file`;
`dupSym` counts grep calls that re-search a symbol already grepped in the same
task; `heredoc` counts `cat <<'EOF' > /tmp/...` scratch writes.

| task | calls | greps | dupSym | heredoc | first edit | submit_patch | resolved | patch | s |
|---|---|---|---|---|---|---|---|---|---|
| fastapi_15280 | 22 | 10 | 8 | 1 | 19 | yes | no | 622 | 278 |
| fastapi_15023 | 23 | 6 | 3 | 7 | 22 | yes | no | 0 | 262 |
| httpx_3672 | 21 | 8 | 3 | 1 | 18 | no | no | 2137 | 273 |
| fastapi_15661 | 18 | 6 | 2 | 0 | 13 | no | no | 2320 | 278 |
| requests_7427 | 15 | 5 | 2 | 5 | 13 | no | no | 960 | 273 |
| rich_4077 | 20 | 3 | 1 | 4 | 9 | yes | **yes** | 396 | 213 |
| fastapi_15588 | 16 | 2 | 0 | 3 | 4 | yes | no | 1049 | 202 |
| fastapi_15589 | 15 | 3 | 0 | 3 | 5 | no | no | 1478 | 278 |
| requests_7315 | 13 | 3 | 0 | 1 | 4 | yes | no | 522 | 185 |
| rich_4070 | 16 | 3 | 0 | 0 | 3 | no | no | 3268 | 277 |

Totals: 179 tool calls, 49 of them greps, 19 of those re-searching a symbol the
task had already grepped, 25 heredoc commands. **Read this as a failure-shape
description, not as a result.** n = 10 with one success cannot separate cause
from correlation: the five tasks whose first edit came at call 13-22 all failed,
but so did all four that edited by call 5, and the one that resolved edited at
call 9, in the middle. What is mechanical is the arithmetic - 179 calls over ten
tasks, each call costing ~11-13 s and the cap stopping the session at 270 s, so
the late-editing tasks are the ones the clock cut, and 5 of the 10 never called
`submit_patch` at all (the `submit_patch` column above: five `yes`, and five
`submit_patch` calls in total). The prompt's own "first edit by call 4" milestone
fired in 3 of 10 tasks; four of them had edited by call 5. (Both counts and the
per-task table were re-derived from the ten traces on 2026-10-14 after this
paragraph was found to say 4 and 4; the table was right, the prose was not.)

The one success is worth reading in full: `rich_4077` ("proxy isatty", a 3-line
fix to `rich/file_proxy.py`) greps once, reads one file, writes four scratch
reproductions through heredocs, edits at call 9, then spends calls 10-19 on four
verification rounds - `python3 /tmp/repro.py`, an import smoke test, another
repro, `git diff` - and submits at call 20. That is the shape the SFT set has no
example of, and it is the material the plan's self-distillation item asks for.

### The captured blocks are now pins the export enforces (2026-10-14)

The rule this change came from says any later capture that disagrees must fail
loudly. Until now the two sha256s were prose - one in a code comment, one in
`template_notes` - and nothing recomputed them, so a single edit to
`submission/prompts/system.md` (or to section 5) would have quietly re-exported
all 102 examples for a prompt the harness never sends: the failure this entry
documents, one edit away from recurring. `export_sft.py` now carries
`HARNESS_SYSTEM_SHA256` and `HARNESS_INSTRUCTIONS_SHA256` and calls
`check_captured_blocks()` before it reads a single task.

The block it hashes is the *joined* one, trailing newline included - 747 chars,
`4e17c536...`; the 746-char `rstrip()` spelling of the same text hashes as
`52b7cc36...`, so that newline is part of the pin rather than formatting. Both
negative cases were run: appending one line to `system.md` exits 1, and a
one-character drift in section 5 raises with both hashes printed next to the
re-capture instructions.

The pins also reach the manifest as `inputs.instructions_sha256`, so the dataset
states which capture it was built from (manifest 2,670 -> 2,766 bytes). The
re-run in place leaves both jsonl files byte-identical - `7b97e7ebeb8dcd7d` /
`3273f6ea47457332` - with the new manifest key as the only change.


## The adapter swap scored 0.13: the first hidden A/B on the adapter (2026-10-13)

The swap's submission landed. Scored against the decision rule written in
[training_plan.md](training_plan.md) *before* the score arrived, it fires the
top band: **the trained adapter moved the hidden score**.

**The record.** From `kaggle competitions submissions gemma-4-developer-agent`:

| ref | created (UTC) | status | public |
|---|---|---|---|
| 57125085 | 2026-10-13 00:51:11 | COMPLETE | **0.13** |
| 57101501 | 2026-10-12 08:37:12 | ERROR ("Kaggle Error", 0 bytes) | - |
| 57097020 | 2026-10-12 05:40:47 | ERROR ("Kaggle Error", 0 bytes) | - |
| 57035315 | 2026-10-10 07:34:35 | COMPLETE | 0.10 |

`submission-limits` now reads `Submissions today: 0`, `Lifetime submissions: 2`,
`Remaining today: 1` - the two ERROR refs cost nothing, exactly as the earlier
entry said they would, and the only two counted submissions are the 0.10 and
this one.

**Reading it against the rule.** One visible task is ~0.017 and ~60 visible
tasks carry the score, so 0.10 is ~6 tasks and 0.13 is ~8: about **+2 visible
tasks**. The rule named +0.03 (~2 tasks) as the smallest move worth a verdict
and set `>= ~0.13` as "the trained adapter moved the hidden score", with
0.083-0.117 inconclusive and below ~0.083 a regression. So the verdict is a real
move **at the smallest margin the rule resolves** - worth acting on, not worth
calling a large win.

**Why it is attributable to the adapter.** The two scored bundles are the same
tree: `prompts/system.md`, `prompts/analyzer.md`, `eval_config.yaml`, `configs/`,
the package layout and `agent.yaml`'s `adapter: main_lora` wiring were held on
purpose, and the submitted version's sources differ from the committed notebook
only in `RUN_TAG = 'adapter-swap'`. The one changed artifact is the served
adapter - version 15's 820-tensor rank-16 pruned file became the 220-tensor
rank-8 trained file (`b2e2f270...`) - and the run's own Cell R output proves
which of them vLLM mounted. This is the first hidden number pair the swap
sequence has produced, and it is the first one that isolates anything: 0.10
already carried an adapter, so before this there was no hidden A/B at all.

**What the pair does not settle.**

- It is not a dose-response reading. The swap changed provenance and shape
  together (pruned rank-16 -> trained rank-8 q/v), so "trained beats pruned" is
  what this measures; "more data beats less" is still unmeasured.
- It does not validate any local signal. The swap run read 1/10 locally, trusted
  1/7, resolving the same task (`rich_4077`) iteration 10 resolved against a
  different adapter - the identical local number that the earlier entry read as
  "the adapter does nothing". The hidden pipeline sees a two-task move where the
  local sample sees nothing, which is the local-floor lesson with a second
  direction of evidence behind it.
- It says nothing about prompts or config: both were held, so both numbers carry
  the same iteration-10 prompts and cutoffs.

**What it changes in the plan.** The rule's fired branch is "keep training and
scale the data side first", led by the self-distillation pass, with RL still
gated on the local reward. The local sample keeps its role as a floor and a
per-task failure description, never as a gate. The next submission is the same
swap shape against 0.13 as the new baseline, and the remaining gap to the
0.24/0.24/0.22 leaders is a data-and-training gap - which is what discussion
#748051 said before this repo had a score of its own on the vector.

## The SFT dataset republished with the captured prompts (2026-10-14)

The published training dataset and the working tree had drifted, and the gap was
the prompt. Kaggle's newest version of `bokhangnunh/gemma4-devagent-sft-data` was
created **2026-10-11 04:59** - `manifest.json` 2,523 B, `sft_train.jsonl`
3,951,094 B - i.e. the `iter10-sft-v1` export whose system turn and section 5
were rebuilt from HARNESS_README prose. Since both the trainer *and* the 102 examples
reach a training session through that one dataset, a run started from the old
version still trained on a prompt the harness never sends.

Republished 2026-10-14 22:54 UTC, status `ready`, then downloaded and compared by
sha256 against `training/data/` (matching sizes are not proof):

| file | bytes | sha256 | note |
|---|---|---|---|
| `manifest.json` | 2,766 | `ebf8536a82bf...` | iter11-sft-v2, pins `a53c8e31` / `4e17c536` |
| `sft_train.jsonl` | 3,985,336 | `7b97e7ebeb8d...` | 102 examples |
| `sft_holdout.jsonl` | 964,678 | `3273f6ea4745...` | 24 examples |
| `training/train_lora_sft.py` | 74,272 | `5459f179ab30...` | == committed trainer, `v20-recipe-check` |

**Two CLI traps, both hit.** `datasets version` requires `-m` even when the notes
are obvious, and `-p` needs a **backslash** path (`-p "training\data"`): the
uploader's resumable-upload bookkeeping flattens only `os.path.sep`, so the
forward-slash form that works for every other subcommand leaves nested
directories under `%TEMP%/.kaggle/uploads` that were never created. In Git Bash
the backslash must be quoted, or bash eats it.

**Nothing on the serving side moved.** `git log --since=2026-10-12 -- submission/
notebooks/gemma-4-developer-agent-khang-duong*.ipynb` is empty, so a scored re-run
today would measure the same artifact that already read 0.13 (ref 57125085) and
spend a quota day on noise. The remaining lever is the training side.

Also noted while verifying: the training notebook's hand-written markdown cell
still describes "a rank-16 LoRA adapter", while the recipe that trained and is
served is `r=8` / `alpha=16` / `q_proj,v_proj` (`--rank` defaults to 8, and
`submission/adapters/main_lora/adapter_config.json` agrees). Documentation drift,
not a config error - the rank banner in Cell D/F prints the real value.

## The v19 adapter served locally: same floor, hidden delta unmeasured (2026-10-17)

The serving notebook came back with every cell id freshly assigned by the
editor plus a full set of run outputs. `sync_cells.py --write` adopted the five
registry cells (R/A/C/D/E) under their registered ids, kept all 38 outputs,
and the plain pass after it is all in sync. The return is committed with its
outputs as the run's evidence.

**Both dataset pins moved, in place.** `metadata.kaggle.dataSources` now reads
`20645374 / 20848178` where HEAD had `20507977 / 20612894` - wheelhouse first,
submission second, the attach order Kaggle preserved. Which is which is read off
the run itself: Cell R mounted
`/kaggle/input/datasets/bokhangnghunh/gemma4-devagent-submission` and prints
220 tensors / sha256 `1261e329...`, the iter12-retrained rank-8 file that
submission dataset v19 carries, while the `metric/...` wheelhouse mount is
present in the same return. `tests/test_notebook_import.py` now pins the new
pair, with this entry as its provenance; the old ids stay in the history above.

**Cell R (exec 2, arm `adapter`).** 220 tensors, payload 43,827,200 bytes, 0
vision keys, `r=8` on `['v_proj', 'q_proj']`, sha256 `1261e3293842...` - vLLM
mounted v19, not v17 (`b2e2f270...`). `test_cell_r.py real` passes against the
same bytes (sandbox sha matches).

**Eval Cell D (exec 9, iter10 sample).** `1/10` overall, `1/7` on the trustworthy
subset, resolving `rich_4077` - the identical floor the 0.13 swap run and
iteration 10 both read, against a third adapter. Four tasks ended with no patch
(three agent timeouts plus a turns-budget); the rest failed on exit codes 1-2
with patches attached. One caveat carried in the outputs: the sandbox setup
scripts were read-only so the src-fix patch applied to nothing, and
httpx/requests grading may have used the released wheels this run.

**What this changes: nothing yet.** The local number is a floor, never a gate -
the last two adapters both read `1/10` here while the hidden score moved
0.10 -> 0.13. The hidden delta of v19 against 0.13 is unmeasured, and no
submission was spent on this read. The next step is the same swap shape: submit
the v19 bundle on a fresh quota day and read the score against the decision rule
in `docs/training_plan.md`.

## v19 hidden score 0.12: inconclusive, hold the line (2026-10-18, confirmed 2026-10-19)

Reported ~19h after submission from the latest adapter notebook, so v19
(`1261e329...`) is what scored. Platform ref captured 2026-10-19:
`competitions submissions` ref **57328955** (`2026-10-17 23:28:52 UTC`,
`COMPLETE`, publicScore **0.12**); `submission-limits` reads today 0 /
lifetime 3 / remaining 1. Full record in
[leaderboard_submission.md](leaderboard_submission.md).
Local read from the same lineage is 1/10 / 1/7 (`rich_4077`), unchanged across
three adapters. Hidden: 0.13 (~8 tasks) -> 0.12 (~7 tasks), a one-task step
inside sampling noise. Verdict per the decision rule: inconclusive - neither a
regression (< ~0.083) nor the >= ~0.13 "moved" band. Next is the data side
(self-distillation pass first), same swap shape, prompts and config held; do
not spend another submission until the next adapter is trained and
byte-verified.

## Trajectory-collection return ingested: 0/10, nothing mintable (2026-10-18)

The user handed back the run from `D:/Downloads`: the base session notebook
(`gemma-4-developer-agent-khang-duong.ipynb`, 19 cells, outputs kept) plus the
results folder (`eval_details_iter10/`, `results/traces/`, 40 MB
`submission.zip` - zip stays out of the repo, gitignored). It is now the
working-tree copy of that notebook (unstaged, uncommitted). The run is the
planned collection: `RUN_TAG = iter10`, `N_TASKS = 10`, the five suggested
training `ALWAYS_INCLUDE`, `ARM = 'adapter'`, Cell R sha `1261e329...` (v19).
Cell D reads `Resolved 0/10`; Cell E diagnostics are in the notebook outputs.

Two findings. First, the sample was half hold-out (15588, 15661, httpx_3672,
requests_7427, rich_4070) - round-robin fill after the five training tasks -
so half the GPU time could never become training data. Second,
`training/mint_trajectory.py` minted 63 prefix examples from the three
training traces ending in `submit_patch` (14964, 7505, 4076), but
eval_details marks all three `resolved: False` (exit codes 2/1/1) - submitted
patches that failed tests. The script's submit-last proxy is not proof of
resolution, so the output was deleted, not kept. Before any real minting the
script needs an eval-details cross-check (refuse `resolved: False`), and the
next collection run should use a training-only sample.

## Trajectory-collection run iter11 ingested: 0/10, gate holds, nothing mintable (2026-10-19)

The user handed back the run from `D:/Downloads`: the base session notebook
(`gemma-4-developer-agent-khang-duong.ipynb`, 19 cells, 44 outputs, 539,494 B,
LF, no BOM, no CR) plus the results folder (`eval_details_iter11/`, 10
per-task checkpoints; `results/traces/`, 10 ATIF-v1.7 traces; `results/logs/`,
10 0-byte logs again; `submission/` bundle + 40.5 MB `submission.zip` - the
zip stays out of the repo, gitignored). Raw copies are archived at
`.freebuff/backup/return-2026-10-19-iter11/`; the notebook is now the
working-tree copy of the base session file, with its outputs as the run's
evidence.

**This is the collection run the previous entry asked for, and it ran the new
code.** Cell D source is byte-equal to `notebooks/cells/eval_phase1.py` at
HEAD except the three documented session-local settings (`RUN_TAG = 'iter11'`,
the five-task collection `ALWAYS_INCLUDE`, `TRAIN_ONLY = True`); the other 18
cells match the working tree source for source. All ten sampled tasks are
training-pile (none of the 24 hold-out ids), so no GPU time went to tasks
that could never become training data. Cell R (arm `adapter`) prints 220
tensors / `r=8` on `['q_proj', 'v_proj']` / sha256 `1261e329...` - v19 mounted,
and the served bundle's own adapter file hashes to the same `1261e329...`.

**Result: `Resolved 0/10 tasks in this run (iter11)`, trustworthy subset 0/10.**
All ten checkpoints read `resolved: false`. Shapes: 3 tasks never called
`submit_patch` (14978, 15030, 7505 - timeouts with no submit), 14962
submitted an empty patch at the turns-budget wall (24 turns), and 6
submitted non-empty patches that failed verification (exits 1-2). First-edit timing is
unchanged failure-shape territory: 14962 edited at call 23 of 24, rich_4075 /
rich_4076 at call 21, requests_7505 never edited (6 commands + 1 read, 66k
tokens, nothing submitted). The local floor stays 1/10-or-0/10 noise on a
10-task sample; it gates nothing.

**The mint gate holds on real data.** `training/mint_trajectory.py --trace-dir
... --eval-details eval_details_iter11` SKIPs all 10 traces (`eval_details
does not mark it resolved`) and mints nothing, exit 0. The iter10 hole - three
submitted-but-failed patches (14964, 7505, 4076) minting as gold - is closed
by the HEAD change, proven against this run rather than assumed. No
`trajectory_prefix.jsonl` was written.

**What this changes: the collection loop is proven end to end, but the shelf
is still empty.** TRAIN_ONLY sampling works, the gate works, provenance works;
what has not happened yet is a resolved training-pile trace. Next is another
collection run on the same shape (training-only sample, fresh RUN_TAG),
and/or the self-distillation pass the plan leads with - not a submission: the
hidden 0.12-vs-0.13 read is inconclusive and no new adapter exists to score.

## Trajectory-collection run iter12 ingested: 0/10, gate holds, nothing mintable (2026-10-19)

The user handed back the run from `D:/Downloads`: the base session notebook
(`gemma-4-developer-agent-khang-duong.ipynb`, 19 cells, 44 outputs, 592,696 B,
LF, no BOM, no CR) plus the results folder (`eval_details_iter12/`, 10
per-task checkpoints; `results/traces/`, 10 ATIF-v1.7 traces; `results/logs/`,
10 logs; `submission/` bundle + `submission.zip` - the zip stays out of the
repo, gitignored). Raw copies are archived at
`.freebuff/backup/return-2026-10-19-iter12/`; the notebook is now the
working-tree copy of the base session file, with its outputs as the run's
evidence.

**Same code, fresh tag.** 18 of 19 cell sources are byte-equal to the
working tree in order; Cell D differs only by `RUN_TAG = 'iter12'` (was
`'iter11'`). Against `notebooks/cells/eval_phase1.py` at HEAD the cell differs
only by the three documented session-local settings (the five-task collection
`ALWAYS_INCLUDE`, `TRAIN_ONLY = True`, the fresh tag). All ten sampled tasks
are training-pile (none of the 24 hold-out ids): fastapi 15030/14962/14964/
14986/14978, requests 7505/7309/6629, rich 4076/4075 - the same ten ids as
iter11, so the two runs are directly comparable. Cell R (arm `adapter`)
prints 220 tensors / `r=8` on `['v_proj', 'q_proj']` / sha256 `1261e329...` -
v19 mounted, and the served bundle's own adapter file hashes to the same
`1261e329...`.

**Result: `Resolved 0/10 tasks in this run (iter12)`, trustworthy subset 0/10.**
All ten checkpoints read `resolved: false`. Shapes: 2 tasks ended with empty
patches (fastapi_14962 patch_chars=0 at the 20-call wall, rich_4075
patch_chars=0), and 8 submitted non-empty patches that failed verification
(exits 1-2, 393-2489 chars). Two agent timeouts (15030, 14986) and one
turns-budget overrun (7505) are noted in the outputs. The local floor is now
0/10 twice in a row on the same sample with v19; it gates nothing.

**The mint gate holds on real data, second run.**
`training/mint_trajectory.py --trace-dir .../results/traces --eval-details
.../eval_details_iter12` SKIPs all 10 traces (`eval_details does not mark it
resolved`) and mints nothing, exit 0. No `trajectory_prefix.jsonl` was
written.

**What this changes: the shelf is still empty after 20 rolls on the same
sample.** Two collection runs, same ten tasks, zero resolved training-pile
traces. The loop (sample -> run -> gate -> refuse) is proven twice; what has
not happened yet is the first mintable trace. Next is either more rolls on a
fresh sample (widen beyond these ten ids, which have now failed twice) or the
self-distillation pass the plan leads with - not a submission: the hidden
0.12-vs-0.13 read is inconclusive and no new adapter exists to score.

## Trajectory-collection run iter13 ingested: 1/10, first mint (2026-10-20)

The user handed back the run from `D:/Downloads`: the base session notebook
(`gemma-4-developer-agent-khang-duong.ipynb`, 19 cells, 44 outputs, 552,779 B,
LF, no BOM, no CR) plus the results folder (`eval_details_iter13/`, 10
per-task checkpoints; `results/traces/`, 10 ATIF-v1.7 traces; `results/logs/`,
10 logs; `submission/` bundle + `submission.zip` - the zip stays out of the
repo, gitignored). Raw copies are archived at
`.freebuff/backup/return-2026-10-20-iter13/`; the notebook is now the
working-tree copy of the base session file, with its outputs as the run's
evidence.

**Exactly the two agreed lines changed.** 18 of 19 cell sources are
byte-equal to the working tree in order; Cell D differs only by
`RUN_TAG = 'iter13'` and the fresh five-id `ALWAYS_INCLUDE` (14953, 14851,
4006, 3953, 7502 - each verified training-pile, non-hold-out, untried before
the run). The sample's round-robin fill added 14978/14986/7309/6629/4076
(three of them repeats from iter11/12, which is what the filler does - the
head five are the new information). All ten are training-pile, zero hold-out
waste. Cell R (arm `adapter`) prints 220 tensors / `r=8` on
`['v_proj', 'q_proj']` / sha256 `1261e329...` - v19 mounted, and the served
bundle's own adapter file hashes to the same `1261e329...`.

**Result: `Resolved 1/10 tasks in this run (iter13)`, trustworthy subset 1/10.**
`fastapi_14851` resolved with exit 0 - a 708-char patch to
`fastapi/routing.py` (`on_event` re-implementation storing handlers plus a
guarded `add_event_handler` call), 20 tool calls, 211s. The other nine failed:
four empty patches (6629 exit -1, 7502 exit -1, 4006 exit -1 after only 6 tool
calls, 4076 exit -1), five non-empty failed patches (exits 1-2, 400-1664
chars). The fresh head went 1/5; the repeat fill went 0/5.

**First mint.** `training/mint_trajectory.py --trace-dir .../results/traces
--eval-details .../eval_details_iter13` minted **21 prefix examples from
`fastapi_14851`** (`trajectory-prefix-v1`, `verified: true`, split=train) and
SKIPped the other nine (`eval_details does not mark it resolved`), exit 0.
The minted rows carry the same six keys as `training/data/sft_train.jsonl`
(`id/repo/base_commit/split/messages/meta`) and grow from 3 turns (system +
problem + first decision) to 43 turns at step 21 - pacing shape, not one-shot
gold. The 21 rows currently sit at `.freebuff/sandbox/mint_iter13.jsonl`
(768,143 B) - sandbox only, NOT appended to training data: folding them into
the SFT set is a training-data decision that belongs to an explicit export
step, not to an ingest commit.

**What this changes: the shelf has its first item.** The collection loop is
now proven end to end including the mint path it was built for. One trace is
not a dataset - the next collection run should keep widening the sample (five
more untried training-pile ids, fresh tag) rather than re-rolling these. No
submission: the hidden 0.12-vs-0.13 read is inconclusive and no new adapter
exists to score.
## Trajectory-collection run iter14 ingested: 2/10, shelf at three traces (2026-10-20)

The user handed back the run from `D:/Downloads`: the base session notebook
(`gemma-4-developer-agent-khang-duong.ipynb`, 19 cells, 44 outputs, 563,203 B,
LF, no BOM) plus the results folder (`eval_details_iter14/`, 10 per-task
checkpoints; `results/traces/`, 10 ATIF-v1.7 traces; `results/logs/`, 10
logs; `submission/` bundle + `submission.zip` - the zip stays out of the
repo, gitignored). Raw copies are archived at
`.freebuff/backup/return-2026-10-20-iter14/`; the notebook is now the
working-tree copy of the base session file, with its outputs as the run's
evidence.

**Same code, fresh tag.** 18 of 19 cell sources are byte-equal to the working
tree in order; Cell D differs only by `RUN_TAG = 'iter14'` (was `'iter13'`)
plus the fresh five-id head: fastapi_14873, fastapi_14786, rich_3944,
rich_3938, requests_7433. The sample is the five fresh picks plus five
repeat-fill ids from the iter11/12 sample (fastapi_14978/14986,
requests_6629/7309, rich_4076). All ten are training-pile, zero hold-out
waste. Cell R (arm `adapter`) prints 220 tensors / `r=8` /
sha256 `1261e329...` - v19 mounted, and the served bundle's own adapter
file hashes to the same `1261e329...`.

**Result: `Resolved 2/10 tasks in this run (iter14)`.** Both resolved are
the fresh fastapi head: fastapi_14873 (exit 0, 1681-char patch) and
fastapi_14786 (exit 0, 404-char patch) - the fresh head went 2/5, the repeat
fill 0/5 (now 0/15 across three runs on those ids; they are spent). Rich and
requests stay unresolved at this budget (0/3 on the fresh picks, with
rich_3938 ending patch_chars=0).

**The mint gate mints twice more.**
`training/mint_trajectory.py` on the iter14 traces minted **34 prefix
examples** (22 from 14873, 12 from 14786, growing 3 to 45 turns) and SKIPped
the other eight, exit 0. Rows sit at
`.freebuff/sandbox/mint_iter14.jsonl` (1,394,474 B) beside the 21 from
iter13 - 55 total across three resolved traces, all fastapi.

**What this changes: the shelf holds three traces.** That meets the count bar
for the export + retrain step; the across-repos spread did not happen (the
agent at this budget resolves fastapi, not rich/requests). Folding the 55
rows into the SFT set is the user's explicit training-data decision, executed
as `training/fold_minted.py` - not smuggled inside this ingest commit. No
submission: no new adapter exists to score.
## Retrain on iter14-sft-v4+prefix55 ingested: fresh 220-tensor rank-8 adapter (2026-10-20)

The user handed back the training run from `D:/Downloads`: the training
notebook (`gemma-4-developer-agent-lora-sft.ipynb`, 6 cells, exec 1-5, all
outputs kept) plus `adapter_model.safetensors` (43,859,880 B) and
`adapter_config.json` (`r=8`, `q_proj`/`v_proj`).

**The adapter is new weights, not a re-save.** Cell Q in the returned log
prints the fresh file at `lora_out/final_adapter` (== `checkpoint-20`) as
110 lora_B tensors, 6,225,920 values, sha256 `676cb68b...` - VERDICT: REAL,
110/110 non-zero, |value| 0.001686..0.006163 - against v19's `1261e329...`
(|value| 0.001269..0.001487) mounted from the submission dataset in the same
session. The downloaded file hashes to the full `676cb68b...cf95614`,
byte-equal to the session's print, and is now staged at
`submission/adapters/main_lora/`. (`old/` still holds the yet-older v16
`b2e2f270...`, local-only and never published; the v19 it replaced stays
recoverable from the previous `gemma4-devagent-submission` version.)

**The log proves which code and data ran.** Cell D printed trainer
76968 B / sha `12b10631d57e`, byte-equal to `training/train_lora_sft.py`
at HEAD (`SCRIPT_REVISION = v21-resume-gate`). The data fingerprint is
`n_examples=160` / `sft_bytes=6407375` from the published
`gemma4-devagent-sft-data` (the 105+55 fold), template matches the served
checkpoint, pre-flight PASSED at seq 8192 on the torch loader (the unsloth
loader died at seq 512 with an unpack error and was dropped), and the stale
`checkpoint-5` was quarantined, not resumed - this is a fresh train on the
new set. Session ran 4-way DDP (cuda:0-3).

**Ingest notes.** Kaggle reassigned every cell id on return; `--write`
adopted the four code cells by whole-source match (outputs kept) and the
markdown + prelude cells were renamed by hand after proving their sources
byte-equal to HEAD. One pipeline trap caught live: a rename script that
`open()`ed the notebook without `encoding='utf-8'` double-encoded every
non-ASCII output byte on this Windows checkout (cp1252 read, UTF-8 write) -
repaired by re-copying the raw return and redoing the rename UTF-8-clean,
then re-verified all 6 cells' sources, outputs and execution counts
byte-equal to the raw return.

**What this changes: a new adapter exists to score.** Nothing about the
hidden score is known yet - per the standing rule the hidden delta is the
only measurement, and no local A/B was run (nor would it resolve). The next
step publishes `submission/` (minus `old/`) as a new
`gemma4-devagent-submission` version and submits the scored session against
it; the decision rule in `docs/training_plan.md` judges the result.
## Submission dataset republished with the retrained adapter (2026-10-20)

`submission/` (staged without `old/`, metadata kept for the CLI) published
as three same-day versions of `gemma4-devagent-submission`: the first
without `--dir-mode zip`, which **silently skipped every folder**
(`adapters/`, `configs/`, `prompts/`, `skills/`, `sub_agents/` -
only root files uploaded, a broken version); the second and third with
`--dir-mode zip`, whose `datasets files` listing shows the full nested
tree dated 2026-10-20 19:25 UTC, no `old/`, no metadata file -
`adapter_model.safetensors` 43,859,880 B. Version notes name the file:
rank-8 `q_proj`+`v_proj`, 220 tensors, sha256 `676cb68b...cf95614`.

**Download-verify is blocked, recorded as a limitation.** `datasets
download` on this dataset 404s persistently (three versions, ~40 minutes of
retries); the SFT dataset downloads fine in the same window, so it is
dataset-side, not account-side. Not claimed as verified: the backstop is the
in-session gate - attach the newest version in the serving session and Cell R
must print 220 tensors / `r=8` / `676cb68b...`; anything else (820
tensors / `r=16` / `1261e329...`) means the pin is stale and the run
scores the old adapter.

**New CLI trap:** `datasets version -p <dir>` without `--dir-mode zip`
does not fail on folders - it prints `Skipping folder: <name>` mid-log and
still creates the version. A publish log must be grepped for `Skipping
folder` before it counts, especially after a 43 MB upload that looks like
success.

## Local floor read of the retrained adapter on the iter10 sample: 1/10, unchanged (2026-10-24)

The user handed back a base-session run from `D:/Downloads`
(`gemma-4-developer-agent-khang-duong.ipynb`, 19 cells, exec 1-12, all
outputs kept) plus `results/` (`eval_details_iter10/`, 10 checkpoints;
`results/traces/`, 10 ATIF-v1.7 traces; `results/logs/`; `submission/`
bundle + zip - the zip stays out of the repo, gitignored). Raw copies are
archived at `.freebuff/backup/return-2026-10-24-iter10-newadapter/`; the
notebook is now the working-tree copy, its outputs as the run's evidence.

**Same code, comparability sample.** 18 of 19 cell sources are byte-equal to
the working tree; the eval cell differs only by the three session-local
settings (`RUN_TAG = iter10`, the five gradable-task head
fastapi_15661/15588/15589 + httpx_3672 + rich_4077, `TRAIN_ONLY = False`) -
and is byte-equal to `notebooks/cells/eval_phase1.py` at HEAD (0 diff
lines), so the session ran the repo's current eval code unmodified. Cell R
(arm `adapter`) prints 220 tensors / `r=8` on `[v_proj, q_proj]` /
sha256 `676cb68b...` - the retrained adapter mounted, served from the
2026-10-20 `gemma4-devagent-submission` version.

**Result: `Resolved 1/10 tasks in this run (iter10)`, trustworthy subset
1/7, resolving `rich_4077` (exit 0, 4 passed, 15 tool calls)** - the
identical floor three adapters already read on this sample (0.13 swap run,
iteration 10, v19 read). The fourth adapter moves nothing locally, which per
the standing rule resolves nothing: a local A/B cannot separate adapters,
and no local number gates a submission.

**The one resolved trace is unmintable by design.** `rich_4077` is one of
the 24 frozen hold-out ids (`training/holdout_tasks.json`), so it can never
become training data; no mint run was attempted and the shelf for the next
dataset version stays empty. (A TRAIN_ONLY=False sample spending half its GPU
time on hold-out tasks is expected here - comparability, not collection.)

**What this changes: nothing about the plan.** The hidden score of the
retraining (`676cb68b...`) is still unmeasured - no submission has
been spent on it. Same next step: submit the scored session against the
2026-10-20 submission dataset on a fresh quota day and judge the result by
the decision rule in `docs/training_plan.md`.


## Submission dataset byte-verified by download (2026-10-24)

The persistent 404 on the new submission-dataset versions cleared.
Downloaded version 18 of `bokhangnghunh/gemma4-devagent-submission`
(38.6 MB zip) and hashed the payload:
`adapters/main_lora/adapter_model.safetensors` (43,859,880 bytes) sha256
`676cb68bb18d1b0371556003930734b830e4a03c9d5a6e0c72b4f19e1cf95614` -
full-match to the session Cell Q print and the staged file. The earlier
limitation (server file-listing only, no byte proof) is closed: the
published bytes are exactly the retrained 220-tensor rank-8 adapter.
Attaching the newest dataset version in a fresh serving session will now
provably serve the new weights; Cell R must print 220 tensors / r=8 /
676cb68b, not v19.


## Duplicate handoff of the same 676cb68b session: no new evidence (2026-10-24, corrected)

The user pointed at `D:/Downloads` again and I treated it as a new return -
it is not. Forensic check: the handed notebook is byte-identical to the blob
already committed in `b87da74` (same RUN_TAG=iter10, same `Resolved 1/10`,
same Cell R sha `676cb68b...`; the Downloads file mtime 15:12 predates that
commit at 15:17). All 19 sources byte-equal, all outputs and exec counts
identical - there was nothing to ingest, and the working-tree notebook is
unchanged by this commit.

The facts established while checking still stand, but they are not new: the
session mounted the retrained adapter and read the 1/10 floor; the only
resolved trace (`rich_4077`) is hold-out so `mint_trajectory.py` skips all 10
traces, exit 0; 7 of the 10 sampled tasks are hold-out despite
TRAIN_ONLY=True because the iter10 ALWAYS_INCLUDE list forces them in - use a
training-only include list next collection run. The previous entry (`b87da74`)
remains the record of this run; this entry exists only to prevent a future
reader from counting two runs where there is one. Lesson for the agent: mtime
and byte-compare the handoff against HEAD *before* writing an ingest narrative.

## iter15 ingested: 0/10, pure training sample, gate holds, shelf still empty (2026-10-24)

The user ran the prescribed session (RUN_TAG=iter15, training-only
ALWAYS_INCLUDE, TRAIN_ONLY=True - the pre-run file was verified line by line
before import: only those three session-local lines differ from the repo) and
handed back the notebook (19 cells, outputs kept) plus `eval_details_iter15/`
(10 checkpoints), `results/traces/`, `results/logs/`, `submission/` bundle.
Raw copies at `.freebuff/backup/return-2026-10-24-iter15/`; the notebook is
now the working-tree copy. 18/19 cell texts byte-equal to HEAD.

Cell R (arm `adapter`) prints 220 tensors / `r=8` / sha256
`676cb68bb18d1b0371556003930734b830e4a03c9d5a6e0c72b4f19e1cf95614` - the
retrained adapter, second session serving it. **Result: `Resolved 0/10`**,
trustworthy subset 0/10. All ten checkpoints read `resolved: false`.

**The sampling fix worked.** All 10 sampled tasks verified training-pile
against `sft_holdout.jsonl` - zero hold-out in the sample, the iter10 hole
closed. But with nothing resolved, `mint_trajectory.py` SKIPs all 10 traces
(exit 0, no file written) and the shelf for the next dataset version stays
empty. Two collection runs with the new adapter (this 0/10 plus the earlier
1/10) have produced zero mintable rows; the agent resolves nothing outside
fastapi at this budget, and 0-resolve runs buy no data. Next collection should
either wait for a stronger adapter (the hidden score of 676cb68b, still
unmeasured) or change the collection shape - more of the same sample spends
GPU for gate-keeping only.

## iter15 failure census: 4 timeouts, 1 turns-budget, 5 failed patches, 2 near-misses (2026-10-24)

Autonomous pass over the archived iter15 checkpoints (no new run). All 10
tasks ran the retrained adapter to the harness caps and lost five ways:
4 hit the 4.5-minute session timeout (14962, 14978, 15030, 6629 - 11-20 tool
calls each), 1 hit the 24-turn budget (rich_4075, 20 calls), and 5 submitted
patches that failed verification (exits 1-2). 8 of 10 runs burned 17-20 tool
calls - the agent spends the whole budget nearly every time.

The cap is not raisable: `max_time_minutes: 4.5` is pinned by the competition
12-hour budget ((270+60)s x 120 tasks = 11.0 h) and the serving notebook
asserts exact equality, so the timeouts are a legitimate speed signal, not a
harness artifact. But two of the five failed patches are one idea away:
requests_7309 (692-char patch, 201 passed / 6 failed - the edit dropped the
valueless-param `True` default in `_parse_content_type_header`, so bare flags
crash downstream `.strip`) and rich_4076 (393-char patch, 20 passed / 4
failed - `from_ansi("
").plain` returns `""`, off by one newline). A retry
with a slightly luckier rollout flips either.

Quota check today: `submission-limits` reads 0 used / 1 remaining - a scored
submission carrying 676cb68b can go out now. That stays the highest-value
next GPU spend: the census says the adapter is competitive-but-short (near
misses, not whiffs), which is exactly what the hidden score resolves and the
local floor cannot.

## Retrained adapter (676cb68b) scored 0.10: inconclusive, not a regression (2026-10-25)

**The record.** From `kaggle competitions submissions gemma-4-developer-agent`
(2026-10-25): ref **57615865**, `2026-10-25 03:53:51 UTC`, status
`SubmissionStatus.COMPLETE`, publicScore **0.10**, `errorDescription: None`.
`submission-limits` reads `Submissions today: 1`, `Lifetime submissions: 4`,
`Remaining today: 0` - the four counted submissions are the 0.10 (iter10),
the 0.13 (swap), the 0.12 (v19) and this one; the two ERROR refs cost nothing.

**The served revision is proven, not assumed.** The handed-back version-41
notebook (archived at `.freebuff/backup/return-2026-10-25-scored-676cb68b-v41/`,
working tree untouched - it still carries iter15) prints in Cell R (arm
`adapter`): 220 tensors / `r=8` on `['v_proj', 'q_proj']` / sha256
`676cb68bb18d1b0371556003930734b830e4a03c9d5a6e0c72b4f19e1cf95614` -
the retrained adapter, mounted from `bokhangnghunh/gemma4-devagent-submission`
(the 2026-10-20 version, whose `datasets files` listing still shows
`adapter_model.safetensors` 43,859,880 B dated 2026-10-20 19:49 UTC). The same
run reads `Resolved 1/10 (iter10)` / trustworthy 1/7 (`rich_4077`) - the
identical local floor four adapters have now read on this sample. This 0.10 is
a real read of the new weights, not a stale pin (v19 would print `1261e329...`,
v17 `b2e2f270...`).

**Reading against the rule.** ~0.017/task over ~60 visible tasks puts 0.13 at
~8 tasks, 0.12 at ~7 and 0.10 at ~6. 0.10 sits inside the 0.083-0.117
inconclusive band (5-7 tasks): one task down on v19, two down on the 0.13 -
inside, respectively at the edge of, the rule's own noise band (a one-or-two-task
swing is sampling noise; the smallest verdict-worthy move is ~+0.03). Verdict:
**inconclusive - no evidence the retrain helped, no evidence it hurt.** It is
not a regression under the rule (`< ~0.083`), and not a win.

**Why it did not move.** The retrain added 55 prefix rows from exactly three
resolved fastapi traces (14873, 14786, plus the iter13 set) onto the 105-example
iter12-sft-v3 base (160 total) - no across-repos spread, no rich/requests
signal, still a tiny set for a 31B base. The iter15 census already showed this
adapter as competitive-but-short locally (near-misses on requests_7309 /
rich_4076, 4 timeouts at the unraisable 4.5-minute cap); the hidden read says
that shape is worth ~6 visible tasks, same as iteration 10's pruned adapter.
The fired branch is unchanged: keep training and scale the data side first
(diverse resolved traces, not more fastapi prefixes); prompts, config and
layout stay held; RL stays gated on the local reward. No submission until the
next adapter is trained and byte-verified.

## v22 SFT rerun returned: duplicate training, correct fresh adapter (2026-10-26)

The returned [training notebook](../notebooks/gemma-4-developer-agent-lora-sft.ipynb)
was downloaded from the user's `D:/Downloads` with `adapter_model.safetensors`
and `adapter_config.json`. Its Papermill window is 02:31:52-08:26:59 UTC
(5h55m). Two separate training cells ran sequentially, but the DDP wall-time
figure needs care:

- Cell D ran first, on 4x L4, 160 examples / 1 epoch / 20 optimizer steps.
  The cell's subprocess ran for 12,708 seconds (3h31m48s), but Trainer's own
  `train_runtime` is only 539.4s (8m59s), with train loss 1.713. Its four
  workers each report loading all 1,188 model weight shards in about 3h20m;
  that slow base-model load accounts for nearly all of the DDP cell runtime.
  It used the v22 trainer (`78,085 B`, sha prefix `19a463f185b9`,
  `SCRIPT_REVISION=v22-target-modules`), the `iter12-sft-v3` data fingerprint
  (`6,407,375 B`, 160 rows), and the default r=8 q/v targets.
- Then Cell F ran too, in the same notebook/session, after DDP had completed.
  The DDP cell's own comment explicitly says not to run F in the same session;
  the notebook's stated L4x4 order is F-pre -> D. F loads all four visible
  GPUs but reports `Data Parallel GPUs = 1`, so it shards one model and trains
  serially. It did not resume the old checkpoint (no fingerprint); it quarantined
  it and trained another 20 steps from scratch. The trainer reports 8,065s
  (2h14m25s), while Cell F's full Papermill cell takes 8,551s (2h22m31s).
  The last-written adapter is therefore Cell F's run, not the DDP adapter -
  both completed and wrote real adapters, but only the later F output was
  downloaded.
- Cell F's preflight selected seq 8192; DDP selected 1792 due to the aggregate
  VRAM headroom of four independent 31B model replicas. That is a material
  sequence-length difference. The final artifact's metadata is r=8, alpha=16,
  q/v, 220 tensors, 43,827,200 payload bytes, no vision keys, and matches the
  expected base/config. Its SHA-256 is
  `7fc72d00481bbee9faacfd459c6e020f5e58eeb54a9e4460dd4cd777181dc7ec`;
  the downloaded safetensors and config were archived locally under
  `.freebuff/backup/return-2026-10-26-lora-sft/` and byte-compared to the
  Downloads originals. Cell F's own adapter check reports `REAL`; that proves
  non-zero LoRA weights, not an improvement in agent score.

The return contains no eval run or hidden score. It also does not establish a
new public result. The nearly six-hour notebook consists of ~3h32 in the DDP
cell and ~2h23 in the fallback cell. Most of the DDP time (~3h20) is visible
in the model-weight loading progress; actual DDP training took about 9 minutes.
The notebook's Papermill metadata shows Cell F started only after D completed,
so the duplicate second training run is confirmed. For this small dataset, use
Cell F-pre then Cell F only: the DDP cell's repeated model loading consumed more
quota than its brief training phase saved. Cell D has been removed from the
importable training notebook.

## candidate-v23 serving evaluation and SFT data update (2026-10-26)

The returned [serving notebook](../notebooks/gemma-4-developer-agent-khang-duong-adapter.ipynb)
contains the run outputs (19 cells, 44 outputs; 618,320 B, UTF-8/LF, no BOM/CR).
Its four Kaggle input pins are competition 149921, wheelhouse 20645374,
submission dataset 21257148, and model instance 897258. Cell R verified the
adapter served during this run: 220 tensors, 43,827,200 payload bytes, r=8 on
q/v, SHA-256
`7fc72d00481bbee9faacfd459c6e020f5e58eeb54a9e4460dd4cd777181dc7ec`.

The eval cell's source-layout patch succeeded on the writable installed sandbox
helper (`/usr/local/lib/python3.12/dist-packages/swegemma/sandbox/docker.py`);
the competition copy is read-only, as expected. The sample was all training-pile
(no hold-out ids), with `fastapi_14851` pinned first. Result:
**2/10 resolved; the locally trustworthy subset was also 2/10.**
`fastapi_14851` is marked resolved but has an empty patch, so it is not a new
training example. `requests_6644` has a 499-character patch, exit 0, and its
checkpoint reports one test passed. Its patch changes `src/requests/models.py`
to trim repeated path separators; the task's gold patch intended the analogous
trim in `src/requests/adapters.py`. The patch passed the run's supplied test,
but the diagnostic says no import smoke test ran, so this is task-checkpoint
verified rather than an independently reproduced full-suite result.
The other eight tasks did not resolve; three timed out. This is local task success,
not a competition submission or hidden score.

The archive includes all ten ATIF traces and checkpoints under
`.freebuff/backup/return-2026-10-26-candidate-v23/`. `training/mint_trajectory.py`
accepted only `requests_6644` (21 growing prefixes) and skipped the empty-patch
`fastapi_14851` plus the eight unresolved tasks. Repo and base commit were
recovered from that run's `tasks.jsonl` (`psf/requests`,
`382fc2c0c6c0ef0874bc65bc1175f97c073e5086`). The prior 160 SFT rows remain
byte-identical at the start; the 24-task hold-out is unchanged. The new private
SFT set is `iter15-sft-v5+prefix21`, 181 train rows (105 gold + 76 trajectory
prefixes across fastapi_14851/14873/14786 and requests_6644), 24 hold-out.
The data resume fingerprint will reject older checkpoints.

Published the full SFT dataset as version **34** of
`bokhangnghunh/gemma4-devagent-sft-data`; Kaggle reports status `ready`. Its
latest file listing has `sft_train.jsonl` 7,183,725 B, `manifest.json` 3,020 B,
`sft_holdout.jsonl` 965,086 B, and `training/train_lora_sft.py` 78,085 B.
The explicit version-34 download was SHA-256 compared with the working tree for
all four files; every byte matched: manifest `aa86f276...`, train
`4bbf922c...`, hold-out `5975838a...`, trainer `19a463f1...`. The Kaggle file
listing timestamps align with version 34 (the CLI status is the source for the
version number).

**Next action:** train on SFT dataset version 34 in the training notebook using
Cell F-pre, then Cell F only. Cell D has been removed because the measured DDP
model-load time costs more quota than it saves on this 181-row set. Keep the SFT
dataset attached at version 34 so the trainer and 181-row data fingerprint are current.

## v27 scored 0.12; next test is a prompt-invoked navigation skill (2026-10-29)

Kaggle ref `57730842` is the completed v27 result at public score **0.12**. The
pre-registered interpretation is inconclusive; do not infer a LoRA improvement
or regression from this one-task-scale movement. The v27 local run offered no
new training signal: its only non-empty locally passing patch (`requests_6644`)
was already represented in SFT, and the other resolved result had an empty
patch.

The next isolated candidate fills the already-shipped, empty
`submission/skills/repo_navigation/SKILL.md` with a lightweight locator at
`scripts/locate.py` and adds one instruction in `prompts/system.md` to invoke
`run_skill_script` only when the target file is unknown. The locator searches
tracked and non-ignored workspace text files, ranks results by matched query
terms, and emits at most 12 files with up to three hits each. The adapter,
sampling config, and tool/time budgets are held fixed. This candidate is not yet
published or evaluated on Kaggle; publish a new submission dataset version and
run the existing serving eval before considering another hidden-score submission.

## v26 skill run returned: 0 skill calls in 10 tasks, 1/10 resolved (2026-10-30)

The returned serving notebook from `D:/Downloads` (19 cells, executed 1-12) ran
submission dataset source ID **`21388888`** (version 26, the skill bundle; pinned
sources: competition 149921, wheelhouse 20645374, submission 21388888, model
897258). Cell R lists the mounted folder with `skills` present and prints the
v27 adapter: 220 tensors, `r=8` on `['v_proj', 'q_proj']`, sha256
`df330efdeeec51de22678043dfaf49184bf1776ec6008f501cfae5cbf60f145c`. Cell A
resolved every `!include` and passed, so the skill sentence really was in the
served instruction - this is a read of v26, not a stale pin.

**The skill was never called.** The diagnostics cell prints the per-task tool
mix; across all ten tasks it contains only `run_command`, `read_file`,
`edit_file`, `write_file` and `submit_patch` - **0 calls to `run_skill_script`**,
which `prompts/system.md` asked for twice and `skills/repo_navigation/SKILL.md`
described again. A tool the model can call is tried at least once by some task
out of ten; none did, so the most probable reading is that the harness exposes
no such tool (the same shape as the code-graph tools, which the harness's own
prompts never mention). The skill experiment is dead, and the published bundle
was carrying an instruction the agent could not follow.

**What the run did instead** (tag `trained-v27-holdout`, 10 fill-in tasks,
`Skipped 26 env-blocked tasks when filling the sample`):

- **1/10 resolved** (`requests_6644`, already in SFT), 8/10 killed by the
  4.5-minute clock, **6/10 with an empty patch** (5 of those timeouts).
- First edit landed at call 11 (`fastapi_14258`), 15 (`fastapi_14986`), 20
  (`requests_6629`), 21 (`rich_4076`), and **never** on `fastapi_14851` and
  `fastapi_14978`. `fastapi_14851` spent 12 `read_file` calls and hit the
  20-call cap with nothing edited; `rich_4006` made 4 calls in 273 s and burned
  ~230 s of its clock inside one command it announced as a heredoc.
- **15.6 s per model call** (170 calls over 2654 s, mean 265 s per task). The
  4.5-minute clock therefore fits ~16 calls, not 20: the prompt's "about 11
  seconds per call" arithmetic was optimistic by 40%.
- Regressions that were pure self-inflicted: `fastapi_14258` inserted a literal
  `\n` into `APIRouter.include_router` and the module died with `SyntaxError:
  unexpected character after line continuation character`; `fastapi_14258` also
  issued the identical `read_file` of `fastapi/routing.py` three times.
- The other non-empty patches (`requests_7309` +1/-2 exit 1, `requests_6629`
  +13/-0 exit 1, `rich_4076` submitted empty) failed their tests or graded
  nothing. No patch deleted imports, touched tests, or removed >40 lines.

Interpretation against the rule in
[training_plan.md](training_plan.md): this is a local floor, not a hidden-score
result, and a 1/10 vs 2/10 swing on ten tasks is inside local noise. What is
*not* noise is the pacing: six empty patches and a 15.6 s call cost are
mechanical facts about the bundle. The failure was never the model failing hard
tests; it was the agent spending its budget on reads and then getting killed.

**Change shipped as the v28 bundle.** `submission/skills/` is deleted,
`prompts/system.md` is rewritten around the measured clock (16,716 B / 295
lines -> 14,638 B / 253 lines; the duplicated "Budget discipline" block, the
heredoc recipe and the dead code-graph section are gone) and now prescribes: call 1 localize (skip when
the task names the target), call 2 one 30-line grep window, **edit inside call
3**, verify on calls 4-9, `git diff` + `submit_patch` by call 12; at most 2
`read_file` calls; never re-read a path; no scratch scripts and no heredocs;
`timeout` on every long command. Hard rules keep every previously pinned rule
and add three observed killers by name (the 230 s heredoc, the literal `\n`
`SyntaxError`, the triple identical read). The adapter, `sampling.yaml`
(`thinking_budget` 4096, thoughts on) and both budgets are unchanged, so this
compares prompt text alone.

Cell A's pins moved with it: `by call 4` became `call 3: decide` + `by call 12`
+ `15.6 s` + `no heredocs`, and the cell now asserts `run_skill_script` is
**absent** from the prompt so a stale mounted version fails loudly instead of
silently serving v26.

**Published:** the v28 tree is submission dataset **version 27** (`ready`); its
downloaded `prompts/system.md` (14,638 B), `agent.yaml`, both configs, the
analyzer files and the v27 adapter (sha256 `df330ef...`) match the working tree
byte for byte, and `skills/` is absent. `RUN_TAG` in the eval cell moved to
`v28-pace` so a second attempt in one session cannot reuse the old checkpoints.
Note that `submission/adapters/main_lora/old/` (the v15 `b2e2f270...` file) is
still inside the bundle and doubles its size to 77 MiB; `agent.yaml` points at
`main_lora`, so it is inert, but drop it before the next publish.

**Next:** re-point the serving notebook's Data panel to version 27 and run the
same 10-task sample under the new `v28-pace` tag. Judge it on the diagnostics cell's pacing columns
(empty patches, first-edit call, calls per task) rather than on resolved count:
the sample cannot resolve a prompt change, and only a hidden score can. Do not
spend a submission on it unless empty patches drop and the first edit moves to
call 3-4.

## 2026-11-01 - v28 measured on the pinned hold-out: the clock is thinking, not calls

`v28-pace` on the ten pinned hold-out tasks from `training/holdout_tasks.json`
(5 fastapi, 5 rich, none of them moved): **2/10 resolved** (`rich_3676`,
`rich_4077`), **6/10 with a non-empty patch**, **4/10 with no edit at all** -
and all four of those ended at the clock (273-276 s), not at the call cap.

**The retraction first.** The 15.6 s per call this log recorded on 2026-10-30 is
a mean over a bimodal distribution, and every pacing decision built on it was
arithmetically wrong. Generation runs at **25-36 tokens/s**, so

- a normal call (40-300 thought tokens) costs **1.5-5 s**, and
- the 11 calls in this sample that thought >=1000 tokens held **804 s of the
  1953 s of task time - 41% - in single blocks of up to 136 s**.

On the four no-edit tasks two such blocks were **74%, 85%, 85% and 55%** of the
clock. The tasks were not "too slow to make 16 calls"; they were making one
two-minute decision. `fastapi_15280`-style two-burst spirals look identical to the
16 s-per-call arithmetic from outside and are nothing like it inside.

| task | calls | wall | thought blocks >=1k | their share | tok/s | patch |
|---|---|---|---|---|---|---|
| fastapi_15023 | 15 | 252 s | 2 | 74% | 29.8 | none |
| fastapi_15280 | 12 | 221 s | 2 | 85% | 31.7 | none |
| fastapi_15588 | 17 | 184 s | 1 | 22% | 25.5 | 973 |
| fastapi_15589 | 23 | 205 s | 0 | 0% | 24.8 | 5358 |
| fastapi_15661 | 15 | 178 s | 1 | 23% | 27.2 | none |
| rich_3676 | 25 | 249 s | 1 | 17% | 23.3 | **resolved** |
| rich_3934 | 9 | 204 s | 3 | 85% | 29.5 | 816 |
| rich_4070 | 5 | 77 s | 0 | 0% | 35.8 | 1428 |
| rich_4077 | 24 | 143 s | 0 | 0% | 30.7 | **resolved** |
| rich_4079 | 21 | 240 s | 1 | 55% | 28.6 | none |

**The prompt change did not move the score, and this sample proves it.** Seven
of the ten tasks were also run by the scored 0.13 bundle and two earlier runs;
on that paired subset v28 is identical to `scored-v41`:

| task | swap 10-13 | iter10 10-24 | scored v41 | v28 11-01 |
|---|---|---|---|---|
| fastapi_15023 | none | 658 | none | none |
| fastapi_15280 | 621 | none | 627 | none |
| fastapi_15588 | 1048 | 1355 | 1161 | 972 |
| fastapi_15589 | 1477 | none | none | 5357 |
| fastapi_15661 | 2319 | none | none | none |
| rich_4070 | 3267 | 3539 | 4325 | 1427 |
| rich_4077 | **R** 395 | **R** 422 | **R** 395 | **R** 422 |
| **totals (7)** | 1R / 6 | 1R / 4 | 1R / 4 | 1R / 4 |

Same resolved count, same non-empty count, and `rich_4077` returns the identical
422-byte patch as v41. Pacing instructions in the system prompt have now been
measured twice (v28 here, iteration 6 before it) and neither moved a task. The
three tasks v28 alone saw are `rich_3676` (resolved), `rich_3934` (816 B) and
`rich_4079` (none), so the headline 2/10 vs 1/10 is sample composition, not a
gain.

**Change shipped as v29.** `submission/configs/sampling.yaml` cuts
`thinking_config.thinking_budget` **4096 -> 1536**; thoughts stay on. The two
resolved tasks never exceeded **1276** thought tokens in one call, and the four
no-edit ones burned **1649-4136** in single blocks, so 1536 keeps everything
success used and caps one block at ~48 s instead of 136 s. Roughly 440 s of this
sample's 1953 s comes back, which is 20-25 calls spread over the tasks that
currently die mid-decision. `prompts/system.md` loses the retracted "15.6 s per
call" arithmetic and states what the traces show: a normal call is 2-5 s, one
long thought block ends a task, and the four no-edit tasks were still searching
when the clock stopped them. `RUN_TAG` moves to `v29-think`, and Cell A now
fails loudly if `thinking_budget` is not 1536, so a stale mounted dataset
version cannot silently reason at 4096.

**What this is and is not.** It is a harness-side change measured on the same
ten tasks, and its target is mechanical (block count and wall time, which the
diagnostics read directly). It is not evidence that more edits resolve: 6 of 10
tasks already produced a patch and 4 of those were wrong, so the next lever
after this one is edit quality (data), not budget.

**Published:** the v29 tree is the newest submission dataset version (v28 by
count; v27 was the previous publish), status `ready`, and its download matches
the working tree byte for byte: `prompts/system.md` 14,818 B / sha256
`7bd9b25a450c7d27`, `configs/sampling.yaml` 1,433 B / `ed767b3348053552`
(`thinking_budget: 1536`), `agent.yaml`, both configs, the analyzer files and
the v27 adapter (43,859,880 B, sha256 `df330ef...`); `skills/` is absent from
the published tree. `RUN_TAG` is `v29-think`, so this run cannot reuse the
`v28-pace` checkpoints.

**Next:** re-point the serving notebook's Data panel to that newest version and
run the same pinned 10 tasks. Read the diagnostics cell's `s/call`, per-task
wall time and empty-patch columns first - the mechanical target is that no task
adds a >=1000-token block of more than ~50 s, and that the four tasks which
died searching in v28 get their edits in. Resolved count on ten tasks cannot
resolve this change; only the hidden score can, so spend the day's submission
only if the block/wall numbers move.
## 2026-11-02 - v29 measured: the cap cut the monologue, not the call count

Returned `v29-think` on the ten pinned hold-out tasks. The mount is proven, not
assumed: Cell A printed `thinking_budget 1536`, Cell R the 220-tensor `r=8`
adapter (`df330ef...`), and the copied `prompts/system.md` / `configs/sampling.yaml`
hash to `7bd9b25a...` / `ed767b33...` (14,818 / 1,433 B) - the v29 publish.

| task | v28 calls/wall/patch | v29 calls/wall/patch | what changed |
|---|---|---|---|
| fastapi_15023 | 15 / 252 s / none | 17 / 251 s / 1449 B | first edit landed |
| fastapi_15280 | 12 / 221 s / none | 20 / 184 s / none | now dies at the 20-call cap |
| fastapi_15588 | 17 / 184 s / 973 B | 20 / 280 s / 2803 B | repeat-edit storm, 12 failed edits |
| fastapi_15589 | 23 / 205 s / 5358 B | 16 / 276 s / none | largest patch lost, no edit attempted |
| fastapi_15661 | 15 / 178 s / none | 16 / 280 s / 1572 B | first edit landed |
| rich_3676 | 25 / 249 s / **R** | 20 / 154 s / 1259 B | resolution lost |
| rich_3934 | 9 / 204 s / 816 B | 19 / 277 s / 290 B | later, smaller |
| rich_4070 | 5 / 77 s / 1428 B | 17 / 278 s / 1502 B | now spends the whole clock |
| rich_4077 | 24 / 143 s / **R** | 20 / 212 s / 423 B | still **R** |
| rich_4079 | 21 / 240 s / none | 20 / 125 s / none | now dies at the 20-call cap |

**The cap did what the traces asked for.** The largest single step fell from
4,136 tokens / 136 s to at most 1,988 completion tokens (the 1,536 thinking cap
plus the action), and no task spent 55-85% of its clock inside one block any
more. Two of the four tasks that died searching in v28 (`fastapi_15023`,
`fastapi_15661`) submitted an edit; non-empty patches rose 6/10 -> 7/10 and
empty patches fell 4/10 -> 3/10.

**The freed time did not come back, and that is the finding.** The same ten
tasks made 185 calls in 2,316 s of agent time, against 166 calls in 1,953 s in
v28 - mean call time *rose* 11.8 -> 12.5 s, and five tasks still ended at the
4.5-minute clock. Resolved fell 2/10 -> 1/10 (`rich_3676` lost, `rich_4077`
kept). The empties also changed cause: `fastapi_15280` and `rich_4079` now stop
at the **20-call cap** (184 s and 125 s) with nothing edited, and
`fastapi_15589` - v28's largest patch, 5,358 B - spent its whole clock and 16
calls without ever attempting an edit.

**What the model ignored.** The 2-`read_file` cap (actual counts 10, 11, 2, 9,
11, 11, 6, 6, 3, 9) and "first edit in call 2" (first edit at calls 11, 23, 3,
-, 15, 10, 2, 4, 6, -) were both ignored in most tasks. `fastapi_15588` burned
**16 `edit_file` calls, 12 of them failed and 8 byte-identical**, on an
`old_string` that never matched. The binding constraints are now the 20-call
budget and failure recovery, and three prompt rewrites (iteration 6, v28, v29)
have failed to change call composition - so the next move there is a hard
harness/tool rule, not more prose.

**Decision.** The pre-registered spend rule fires partially: the empty-patch
count moved (4 -> 3), so 2026-11-02's one submission goes to this bundle rather
than to another unmeasured prompt edit. The local 1/10 vs 2/10 cannot resolve a
one-task swing; the hidden score is the A/B. Reading bands: **>= 0.13** keep the
cap and move to data; **0.10-0.12** the cap is neutral, so the next change is
tooling/data; **<= 0.083** revert the cap before anything else. If that last band
fires, the first target is the repeat-edit storm (an identical failing
`edit_file` must not be legal), not another instruction telling the model to stop.

**Ingest.** The return replaced the serving notebook's cell sources and all 44
outputs survived (Cell D keeps its 34, including the ten diagnostics rows);
`sync_cells --write` adopted the freshly assigned ids to the registered ones and
the plain pass is clean. The returned notebook's
`metadata.kaggle.dataSources` still lists `21325104` even though the session
mounted the v29 build: Kaggle keeps the imported pin in the download, so a
return's pin is not evidence of what ran - Cell A's budget assert is.

## 2026-11-03 - v29 scored 0.08: the lowest band fired, and the six-submission record says the budget was the lever

**The score.** Kaggle ref `57898202`, `COMPLETE` at 06:30 on 2026-11-02, public
**0.08**. Quota was 0 used / 1 remaining when the ref was read, so the day's
submission was spent exactly as planned and nothing is pending.

**Which band fired.** The v29 rule was "**<= 0.083** revert the cap and make a
repeated failing edit illegal, not more prose". 0.08 is that band. But the
number also lands *below the base model's 0.10 from iteration 10*, and below
the 0.12 the adapter bundle scored a week earlier, so the honest reading is
bigger than the cap: the whole starved configuration - 20 calls, 4.5 minutes,
thinking 1536 - is below what the plain model already did in October. A change
that is "worth reverting" and a change that is "below the floor" call for
different next steps, and this is the second.

**The six-submission record.** Read together, the platform has never resolved a
difference between our bundles:

| ref | date | bundle | public |
|---|---|---|---|
| 57035315 | 2026-10-10 | iteration 10, base model | 0.10 |
| 57125085 | 2026-10-13 | pruned rank-16 adapter swap | 0.13 |
| 57328955 | 2026-10-17 | adapter + prompt v3 | 0.12 |
| 57615865 | 2026-10-25 | adapter + prompt v5 | 0.10 |
| 57730842 | 2026-10-28 | trained rank-8 adapter (v27) | 0.12 |
| 57898202 | 2026-11-02 | v29 (cap 1536, 20 calls) | 0.08 |

One visible task is 0.017 on the ~58-task public split, and the public
leaderboard reports about 15% of tasks flipping between two identical passes.
Every number above is within ~3 tasks of every other: across six submissions and
six weeks of prompt work the platform has not separated one bundle from another.
That is not "the last change was bad" - it is "none of the last six changes was
measurable on its own", and it is the reason the next step is a different class
of change rather than a seventh prompt edit.

**Why the leaders are at 0.24 and we are at 0.08-0.13.** Checked against the
public record on 2026-11-03 rather than against our own logs:

- The public top is **0.24 = 14 tasks**; 0.22 is 13 tasks (48 teams), 0.12 is
  ~7 tasks (218 teams). No public source shows a 0.29. So the gap from our best
  (0.13 = 8 tasks) to the leader is **six tasks**, not a different league.
- The bundles at 0.17-0.24 are **single-agent, prompt-only, no adapter**, and
  they run `max_tool_calls: 28`, `max_time_minutes: 8`, `max_turns: 80`,
  `timeout_seconds: 240`, `thinking_budget: 4096`. Ours ran 20 calls / 4.5 min /
  thinking 1536. A public in-place cut of 4096 -> 1024 cost that bundle
  0.18 -> 0.15, which is the same direction our 1536 cap moved us.
- A public sweep that halved the call budget (50 -> 25) lost **14 of 129 tasks**;
  the calls it removes are the read-only ones, and our traces show exactly that
  starvation (first edit at calls 11, 23, 15, 10; two tasks never edited).
- **Adapters do not show a gain anywhere public.** The one published 820-tensor
  rank-16 LoRA - the same shape as ours - scored **0.0** with a repetition loop
  and an empty patch; locally it was a wash against the base model (8/11 base
  vs 6-7/11). Hosts confirmed LoRA memory comes out of the KV cache. Our mean
  call cost is 11.8-12.5 s against the 8.68 s the public calibration prices on
  the same L4s - a ~40% per-call tax, paid on every call of every task, for
  weights that moved the score by nothing the platform can see.
- Raising the caps is **not** free: the 12 h wall covers setup and generation,
  and a 10 min / 60 call `eval_config.yaml` has already ended a run with a
  notebook timeout that scores nothing.

**v30 - what changed (published 2026-11-03, dataset version with no `adapters/`).**

| knob | v29 | v30 |
|---|---|---|
| adapter | rank-8 LoRA, 220 tensors | **none** (base model) |
| `max_tool_calls` | 20 | **28** |
| `max_time_minutes` | 4.5 | **5.5** |
| `max_turns` | 24 | **80** |
| `timeout_seconds` | 120 | **240** |
| `thinking_budget` | 1536 | **4096** |
| `system.md` | 14,818 B | **8,444 B** |
| first edit target | call 2-3 | **call 6** |
| `submit_patch` target | call 12 | **call 22** |
| test runs | "closest test" | **at most two** |

The prompt keeps every rule our own failed runs paid for (test files, imports,
wrong target, docs_src, no whole-file rewrite, no heredoc, malformed call,
identical call, empty patch) and drops the prose that quantified our own past
runs - three rewrites of that prose were ignored in the traces. Cell R now
defaults to `ARM = 'base'`; the adapter arm and its hash pin stay for an A/B.
Cell A's pins move with the bundle (28 calls, 5.5 min, 4096, `## Hard limits`,
"calls 4-6, first edit", "by call 22"), so mounting the stale v29 dataset now
fails loudly at Cell A instead of quietly serving 1536/20/4.5 again.

The adapter was still being paid for in a second place: the notebook's vLLM cell
hardcoded `enable_lora=True, max_loras=8, max_lora_rank=128`, so even a
prompt-only bundle reserved eight rank-128 LoRA slots out of the KV cache before
a single token was generated. That cell now sizes the reservation from the bundle
it is serving - LoRA off when `adapters/` is empty, one slot at the rank its
`adapter_config.json` declares otherwise - and prints `LoRA off: ...` or
`LoRA on: N adapter(s) ...` before the server starts, so the log names the arm.
It is registered as **Cell S** (`notebooks/cells/start_vllm.py`, cell
`41440d7b`) from now on, which means the change is importable from this repo
instead of a hand edit in the Kaggle editor.

**Bands for the v30 score (pre-registered, one submission).**

- **>= 0.13 (8+ tasks)**: the budget/prompt recipe is worth at least the best
  adapter bundle and the base arm is not a loss. Next: keep this config and
  spend the GPU days on data (the ranked list in
  [training_plan.md](training_plan.md)), not on another prompt rewrite.
- **0.10-0.12 (6-7 tasks)**: the base arm at a real 28-call budget equals the
  adapter bundles. That closes the weights question - our LoRA is worth ~0 -
  and the next change is the untested combination: the same v30 budget with the
  adapter back on (`ARM = 'adapter'`), which is the only clean A/B of weights
  under a fixed budget we have left.
- **<= 0.083 (<= 5 tasks)**: the base arm at 28 calls is still not better than
  0.08. Then the prompt+config surface is exhausted, and the next candidate is
  a public scored bundle adopted **verbatim** as a floor (0.18-0.22 published
  `system.md` + configs), to be modified only after it reproduces its own score.

**A guarantee is not available, and saying so is part of the record.** 1 task =
0.017, 15% of tasks flip between identical runs, and a byte-identical ZIP has
scored 0.01 and 0.18 in the same week on this competition. No bundle change can
promise a higher number; what can be promised is that v30 changes the two things
the public evidence names as the difference between 0.08 and 0.24 - the call and
time budget, and the KV cache the adapter was spending - instead of editing the
prose that three measured runs ignored.

### The v30 local read (2026-11-03, `results/eval_details_v30-budget28`)

Ten pinned hold-out tasks, vLLM 0.19.1 at tp=4, base model, `LoRA off`, nothing
from `adapters/` served. The bundle that ran is the published one: Cell A printed
`max_time_minutes: 5.5`, `max_tool_calls: 28`, `thinking_budget: 4096`, and
`prompts/system.md` at 8,444 B.

| | v29 (20 calls / 4.5 min / 1536) | v30 (28 calls / 5.5 min / 4096) |
|---|---|---|
| resolved | 1/10 | **0/10** |
| non-empty patch | 7/10 | **9/10** |
| clock-outs | 5/10 | **4/10** |
| tool calls | 185 | **222** |
| task seconds | 2,316 | **2,807** |
| s per call | 12.5 | 12.6 |
| patches that ran a test | - | **1/10** |

Nine patches and no resolves is a different failure than v29's empty patches, and
the traces say why:

- **The first edit lands late.** First edit by call: 26, 29, 4, 10, 13, 9, 2, 6,
  3, 18 - median 11, against a prompt that says calls 4-6. v30's prose asked for
  it and got the same behaviour as every earlier rewrite: call composition does
  not move with prompt text.
- **Nothing is verified.** `pytest` appears in one trace out of ten (call 10 of
  `fastapi_15588`). The other nine submitted an unrun edit.
- **A scratch file can be the whole patch.** `rich_4077` wrote a `repro.py` at
  the repo root and submitted a 14-line patch containing only that file;
  `rich/file_proxy.py` was never touched and the graded test still fails. The
  patch is the workspace diff, so a debugging script inside the repo becomes the
  submission.
- `fastapi_15280` spent all 28 calls reading, edited once, and was cut by the
  clock with an empty patch. `fastapi_15023`'s patch is truncated mid-line
  (`yield line.`), and its graded collection died on
  `ModuleNotFoundError: inline_snapshot` - a sandbox confound, not our patch.

At our measured 12.6 s a call, 28 calls need 353 s and the clock allows 330, so
the clock expires before the call cap - the opposite of the rule this project
runs on. Raising the cap is not available: 120 tasks x 7 min is 14 h against the
12 h wall, and Cell A pins 5.5 for that reason. Cutting to 24 calls would put the
cap back in front of the clock and is the cheapest untried budget change.

The decision to submit anyway is deliberate and follows the standing rule: a
local read is a floor, not an A/B, and 0/10 against 1/10 is one task. v30 is the
first bundle whose shape matches the public 0.17-0.24 record - base model, 28
calls, thinking 4096, no adapter memory out of the KV cache - so the hidden delta
on this arm is the only measurement that can tell us whether the shape or the
weights were the problem.

## 2026-11-04 - v30 scored 0.17: the first submission outside the 0.08-0.13 band

Ref `57962857`, `COMPLETE`, public **0.17**, submitted 2026-11-03 23:26 - the v30
bundle whose local read was 0/10 resolved and whose traces were ingested in the
section above. It is +0.09 over v29 (0.08, `57898202`), +0.04 over the best
adapter run (0.13, `57125085`), and the first of seven submissions to leave the
0.08-0.13 band. At 0.017 a task that is ~5 tasks; the public top is 0.24 (14).

The pre-registered rule for this score was ">= 0.13 keep the config, go to data",
and the band fired. The full seven-submission table, the v29 -> v30 change matrix
and which comparisons are controlled are in
[score_history.md](score_history.md). The three things that carry weight here:

- Runs 1-5 are a controlled adapter series - four weight sets, one configuration -
  and they scored 0.10, 0.13, 0.12, 0.10, 0.12. Adapter identity is worth <= 0.03
  and cannot explain a 0.09 step.
- Run 6 is the controlled cap experiment: same adapter and configuration as run 5,
  thinking 1536 instead of 4096, and it scored 0.08. Starving the model cost 0.04.
- v30 changed six knobs at once (no adapter, 20 -> 28 calls, 4.5 -> 5.5 min,
  24 -> 80 turns, 120 -> 240 s command timeout, 1536 -> 4096 thinking, and a
  16,716 -> 8,444 byte prompt rebuilt from the public record), so the +0.09 cannot
  be attributed knob by knob. What it does settle is that our own failure census
  was the wrong input for the prompt: every rewrite from our traces sat in the
  band, and the one built from the public 0.18-0.24 bundles did not.

One prediction was falsified, and it matters for the next step: removing the
adapter was argued partly on speed (fewer LoRA slots, more KV cache). v30 measured
**12.6 s per call against v29's 12.5 s** at tp=4, so the whole gain is budget and
prompt shape, not latency. Nothing about the weights changed the outcome, which is
consistent with the five-run adapter series above.

An earlier record needs correcting: `submission/agent.yaml` and the 2026-11-03
paragraphs of `leaderboard_submission.md` claim the base model scored 0.10 in
iteration 10. `git show d645ce9:submission/agent.yaml` carries `adapter: main_lora`;
all six pre-v30 submissions served an adapter, so 0.17 is the base model's first
and only number.

Next lever, priced: at 12.6 s a call, 28 calls need 353 s of a 330 s clock, so the
clock still expires before the call cap - the inverse of the public calibration
where the cap fires first and the agent stops cleanly. 24 calls needs 302 s and
puts the cap back in front of the clock at unchanged wall time (120 x 5.5 min =
11.0 h of the 12 h budget, and Cell A's 5.5 min pin still holds). That is the
cheapest untried single change on the arm that just scored 0.17.

## 2026-11-04 - v31: the v30 traces name two tool defects worth fixing, and the cap is not one

v30 scored 0.17 on a bundle that reads its own failures. The 2026-11-03 traces
(`results/traces/*.json`, 10 tasks, 269 tool calls) were re-read call by call, and
two defects are mechanical rather than a matter of self-discipline:

| | count | where |
|---|---|---|
| tool calls rejected as `mandatory input parameters are not present` | **38 of 269 (14%)** | `rich_4070` 34, `fastapi_15023` 4 |
| scratch `.py` files written inside the repo | **10, in 6 of 10 tasks** | `rich_3934` 4, `rich_4079` 3, `rich_4077` 2, `fastapi_15589` 1 |

`rich_4070` is the whole case for the first row: call 8's edit **succeeded**, then
calls 9-43 were 35 identical `edit_file` calls whose `old_string` never arrived.
Each came back with the same error, each cost ~7 s of model time, and the task
ended at the 330 s clock with a 41-call trace, no `submit_patch` and an empty
patch. Prompt rule 8 said "re-issue it once" and the model re-issued it 35 times -
the rule named the error but gave no exit.

The second row is why `rich_4077` scored zero: its graded patch was a single new
`repro.py`, 14 lines, and `rich/file_proxy.py` was never touched. The patch is the
workspace diff, so anything left in the repo *is* the submission - rule 10 said
"`rm` scratch files before submitting", which assumes a submit step that 4 of 10
tasks never reached.

**What v31 changes** (published 2026-11-04 as a new version of
`bokhangnghunh/gemma4-devagent-submission`, 6 files, 16,010 B, no `adapters/`):

- rule 8 now names the mechanism (the call was cut off and its **last** argument
  never arrived), demands a *shorter* retry (1-3 line anchor), and, if the shorter
  call also fails, forbids `edit_file` on that file for the rest of the task in
  favour of `write_file` with the whole file. The 35-call case is in the rule.
- rule 10 is now "no scratch files at all": test behaviour with one
  `python3 -c "..."` command, and if a file is created anyway, `rm` it in the very
  next call - not "before submitting".
- `prompts/system.md` 8,444 -> 9,163 B; nothing else in the bundle changed
  (28 calls / 5.5 min / 80 turns / 240 s / 4096 / `ARM = 'base'`).
- Cell A pins both new rules and now prints `OK: v31 ...` so the mount names its
  own arm; `eval_details` moves to `eval_details_v31-patch-hygiene`.
- Cell E counts both defects itself: a per-task `SCRATCH files written` line and a
  run summary `v31 patch-hygiene check: N malformed tool calls, M scratch files`.
  Run against the v30 traces it reproduces the table above exactly, so the next
  run reports whether the fix landed without anyone re-reading 269 calls.

**What was considered and rejected:** cutting `max_tool_calls` 28 -> 24 so the cap
would expire before the clock. The traces kill that argument - `rich_4070` made 41
tool calls under a 28 cap and `fastapi_15023` 32, so the cap does not enforce
itself and a smaller number would not have changed either task. The budget stays.

**A publish trap this session hit.** `kaggle datasets version -p submission`
uploaded the untracked local `submission/adapters/` (43 MB twice, with its `old/`
copy) because they exist on disk and are only gitignored. That version would still
have run the base arm - Cell R deletes `adapters/` when `ARM = 'base'` - but it is
not the bundle the docs describe. Publish from a staging directory holding exactly
the six shipped files (`agent.yaml`, `eval_config.yaml`, `prompts/*`, `configs/*`,
`sub_agents/*`, plus `dataset-metadata.json` for the CLI to read), which is
`.freebuff/staging/v31` this time. Verified with `datasets files`: six files, no
`adapters/`, `prompts/system.md` 9,163 B.

**Decision rule for the next score, written before it lands.** v30 is the arm:
0.17. v31 differs from it only in the two rules above.

- **>= 0.20** - the patch-hygiene fix paid; keep the arm and spend the next change
  on the remaining pacing defect (first edit at call 11 median, `pytest` in 1 of 10
  tasks), which no prose rewrite has moved yet.
- **0.14 - 0.20** - neutral, within the ~3-task noise band. Keep the rules (they
  cannot cost a task: they only remove calls that return errors and files that
  should not ship) and look for a lever outside the prompt.
- **<= 0.14** - two tasks below the arm. Re-point the session at the v30 dataset
  version and re-measure before touching anything else; that version's six files
  are unchanged and recoverable.

## 2026-11-05 - v31 local read: the malformed-call rule held, the scratch-file rule did not

The v31 return (`21695033` mounted; Cell A printed the v31 label, Cell R `arm
'base'` with no `adapters/` in the mounted bundle - the clean republish verified
in-session). Nothing in this section is a score: the hidden number is the only
A/B, and per the 10-task calibration a local read cannot resolve 0.03.

| | v30 | v31 |
|---|---|---|
| resolved with non-empty patch | 0/10 | **2/10** |
| malformed tool calls | 38 / 269 | **6 / 220** |
| scratch files written into the repo | 10 (6 tasks) | 7 (3 tasks) |
| clock timeouts | 4 | **2** |
| empty patches | 9/10 | 3/10 |
| mean per call | 12.6 s | **10.0 s** |
| mean per task | 281 s | **221 s** |

**Rule 8 worked where it applies.** `rich_4070` - the task that spent 35 calls on
one malformed `edit_file` and never submitted - made 29 calls, 0 malformed, 11
edits, and submitted 4,549 chars at call 29. It still failed (13 import lines
deleted from `rich/console.py`, so the sandbox could not import it), but the loop
that ate its budget is gone, and the run's malformed count fell by 84%.

**Rule 8 does not cover `write_file`.** The 6 remaining malformed calls are one
task, `fastapi_15661`: 6 back-to-back identical `write_file` calls with an
incomplete argument, 338 s, empty patch, task lost. The escalation in rule 8 is
worded for `edit_file`, and the model moved the same defect to the other writer.
The next arm's first edit should generalise it: after one rejected call to
*mutating* tool, shorten it, and after two, stop using that tool for the file.

**Rule 10 did not hold.** 7 scratch files in 3 tasks: `fastapi_15589` (3, but it
still submitted 2,284 chars of real patch and only timed out), `rich_3934` (3, and
its graded patch was `repro.py` again - the same zero as v30), and `rich_4077`
(1 `repro.py`, yet it scored: its 324-char `rich/file_proxy.py` edit is the other
resolved task). The rule asks the model to `rm` a file after writing it; both
failing tasks wrote the file, *ran* it as their test, and then ran out of clock.
The instruction that would actually work is to put the test script outside the
repo - `/tmp/probe.py` never appears in the workspace diff, so there is nothing to
remember to delete.

**Two tasks now resolve, so the next arm is not a rescue.** `rich_3676` (28 calls,
1,762 chars) and `rich_4077` (17 calls, 324 chars) both pass. `rich_4079` and
`fastapi_15280` still produced nothing: 28 calls each, 16 and 15 of them
`run_command`, one edit apiece - they spend the budget investigating, which is the
same "first edit at call 30" pacing defect v30 showed and no prompt rewrite has
moved.

**Status:** v31 is published (`prompts/system.md` 9,163 B) and its score is the
only open question. The pre-registered bands above it were written before the run
and still apply; do not let 2/10 replace them.

## 2026-11-05 - v31 scored 0.13: the third band fired, and its action is a v30 re-measure

Ref `58005205`, `COMPLETE`, public **0.13**, submitted 2026-11-05 01:34 for the
v31 bundle (`21695033` mounted, `prompts/system.md` 9,163 B, base model, 28 calls
/ 5.5 min / 80 turns / 240 s, thinking 4096). Quota after it: 1 submission today,
0 remaining, 8 lifetime - so nothing is pending and nothing else can be sent
until tomorrow.

**The band.** The rule written before this run (2026-11-04, above) had three:
`>= 0.20` paid, `0.14 - 0.20` neutral, `<= 0.14` "two tasks below the arm -
re-point the session at the v30 dataset version and re-measure before touching
anything else". 0.17 - 0.13 = 0.04, about 2.4 tasks at 0.017/task. **The third
band fired.**

**What that does and does not mean.** It does not mean the two rules were wrong:
rule 8 and rule 10 were justified by the v30 traces (38 malformed calls, 10
scratch files) and removing a rejected call or a stray `repro.py` cannot cost a
task by construction. It does mean the arm cannot be distinguished from v30 at
this measurement resolution. The same docs note that ~15% of tasks flip between
two passes of the identical bundle - ~0.15, larger than the 0.04 gap - so one
submission per arm cannot rank 0.17 against 0.13. 0.13 is also exactly the best
adapter run (2026-10-13) and inside the 0.08-0.13 band six bundles occupied, which
is what a return to the series' centre looks like.

**The action, taken literally.** Re-point the serving session's submission
dataset at the **v30** version (published 2026-11-03, the 0.17 arm: 8,444-byte
`prompts/system.md`, 16,010 B bundle, no `adapters/`), run it unchanged, and
submit that. A v30 repeat that scores ~0.17 says the v31 rules cost the tasks and
the next arm reverts them; one that scores ~0.13 says v30's 0.17 was the draw and
the real baseline is 0.12-0.13, which changes every band written since 2026-11-03.
Either result is worth more than a ninth prompt idea, and it is the only way to
buy information with one submission.

The version number to select is not recorded anywhere machine-readable (the CLI
has no version listing and `datasets/view` omits ids), so the selection is by
date in the Data panel, confirmed by Cell A printing the prompt size: 8,444 B is
v30, 9,163 B is v31.

## 2026-11-06 - the adapter was never trained: 23 steps was one epoch, and the eval set cannot feed the data

Everything here is preparation for the submission after v31's 0.13; nothing was
submitted (quota 0 remaining on 2026-11-05) and no scored artifact changed.

**The finding.** `training/data/manifest.json` and §4 of experiments.md both state
"181 examples and 23 steps" as a property of the shipped adapter. It is an
arithmetic consequence, not a budget: 181 rows at `BATCH_SIZE = 1` with
`GRAD_ACCUM = 8` is 23 optimizer steps per epoch, and `EPOCHS = 1.0` meant exactly
one pass. A rank-8 q/v adapter at lr 2e-4 that takes 23 updates has barely left
its initialisation, which is why five separately trained weight files all scored
inside 0.03 of each other - the flat series is a null result about *the data*, but
it is not evidence that weights cannot help, because no adapter in this repo has
ever been trained past its first pass.

**Two confounds this exposes, both cheap to state and expensive to have missed:**

1. **The adapter was never scored at the winning configuration.** Runs 1-6 all
   served a LoRA at 20 calls / 4.5 min / 24 turns / 120 s and the 16,716-byte
   prompt; the base model's 0.17 and 0.13 came at 28 / 5.5 / 80 / 240 and
   8,444-9,163 B. Both off-diagonal cells of that 2x2 are empty, so "adapter
   versus base" has never been measured at one configuration.
2. **The training prompt is not the served prompt.** Every SFT row embeds
   `submission/prompts/system.md` as it was at capture (16,716 B, sha256
   `a53c8e31...`); serving has used 8,444 B (v30) and 9,163 B (v31, sha256
   `9aec616a...`) since 2026-11-03. `export_sft.py` still pins `a53c8e31`, so a
   re-export against the current prompt fails loudly by design. Re-capturing that
   pin needs a trace from a v30/v31 run, and those traces are not in the returns
   on disk (`.freebuff/backup/return-2026-11-05-v31/` holds only
   `raw-return.ipynb`).

**The change, one variable.** `EPOCHS = 1.0 -> 4.0` in Cell F and in the
standalone mirror (`--epochs` default), `SCRIPT_REVISION` `v27-local-only ->
v28-epochs4`, and the trainer now prints the step arithmetic at startup
(`optimizer steps: 23/epoch x 4 epochs = 92 total`) so a log can never again show
"181 examples, 23 steps" without saying what it means. Rank 8, q/v targets, lr
2e-4, batch 1, accum 8 and the whole memory ladder are untouched: the point is to
give the same recipe enough steps, not to add a second variable.

**Why the dataset cannot simply be improved next.** All ten tasks in the v30 and
v31 returns (`rich_3676`, `rich_4077`, `fastapi_15661`, `rich_4079`,
`fastapi_15280`, `fastapi_15589`, `rich_3934`, ...) are in `sft_holdout.jsonl`.
The evaluation set *is* the hold-out, so a resolved eval task is unmintable by
construction, and the 76 prefix rows remain the only trajectory rows the repo can
legitimately grow from traces of non-hold-out training tasks (`fastapi_14851`,
`14873`, `14786`, `requests_6644`). Growing the data therefore needs an eval run
over *training* task ids under the current prompt, not another tweak to the
export.

**Pre-registered rule for the retrained adapter.** Serve it at the v31
configuration (`ARM = 'adapter'`, 28 calls / 5.5 min / 80 turns / 240 s, 9,163-byte
prompt), so the comparison is the adapter at v31's settings against 0.13.

- **>= 0.20** - training is the lever after all; keep the adapter and spend the
  next change on the data (mint training-task traces).
- **0.10 - 0.17** - inside the ~15% flip rate. Not a verdict: repeat the same arm
  once before concluding anything, exactly as the v31 result taught.
- **<= 0.08** - the adapter actively costs tasks (it did once, at 0.08, when
  thinking was starved to 1536); drop it and stop retraining.

## 2026-11-06 (later) - 638 s/step: the 4-epoch run could never finish, so cut the step, not the epochs

Same day as the entry above, and it corrects it. The epochs change was right in
principle and wrong in arithmetic: the returned 2026-10-27 training notebook's own
log says `[23/23 3:54:19, Epoch 1/1]` and `trained in 14683s (23 steps)`, which is
**638 s per optimizer step** - 8 accumulation micro-steps of ~78 s on rows that
run 7-8k tokens. 92 steps is therefore ~16.3 h, past Kaggle's 12 h session wall.
The 2026-11-06 session confirmed it the expensive way: past 32,000 s at roughly
step 50 of 92, with no final adapter to show. "Still minutes not hours" was never
computed from that log; it was assumed, and it burned a session.

Two defects, one cause each:

1. **Four-way sharding bought time, not capacity.** `device_map = 'auto'` spread
   the model "across 4 device(s)" (2026-10-27 log) although the 4-bit base is
   16.87 GiB and fits one 22 GiB L4. Every layer of every forward and backward
   then paid a shard hand-off. The retired DDP Cell D's *four model loads* were a
   different, already-removed defect; this was the remaining multi-GPU cost. The
   fix is `device_map = {'': 0}`, one card, no hand-offs.
2. **The ladder chose the longest rung because memory allowed it.** At 8192 the
   card fit (sharded), so the ladder climbed there - the ladder optimises bytes,
   and the term that ran out was the clock. `MAX_SEQ_LEN` 8192 -> 2048 fixes the
   budget: `build_sequence` cuts the PROMPT at the front and keeps the assistant
   turn whole, so the cap drops the oldest prompt text and never the loss target.

Arithmetic for the new run: 181 rows x 4 epochs at 2048 is ~22 s per sample at the
measured per-token cost, i.e. **~4 h**, inside one session with margin, and the
ladder still proves the rung it trains on before Trainer starts. `SCRIPT_REVISION`
is `v29-1gpu-seq2k`, so a log can tell this recipe from `v28-epochs4` without
inference. The pre-registered rule above is unchanged - it is still an adapter arm
served at the v31 configuration against 0.13.

## 2026-11-06 (OOM) - the probe passes one step; training ran fifty and died at 8192

The 32,000-second session ended where the arithmetic said it must, but not the way
it was expected: `OutOfMemoryError: Tried to allocate 336.00 MiB` inside a decoder
MLP of the text backbone, during `trainer.train(resume_from_checkpoint=...)`. The
number identifies the step exactly - 336.00 MiB is 8192 x 21504 x 2 bytes, the
`down_proj` input of one block at **seq 8192**, batch 1. The ladder had climbed to
the longest rung because memory (sharded) allowed it while the clock did not, and
the probe that approved 8192 measured one forward+backward, not the steady state of
50 accumulation micro-steps. The card reported 97 MiB free with **746 MiB reserved
but unallocated**: enough bytes in total, none of them in a block torch could
reuse.

Three consequences, two of them code:

1. **The cap is the OOM fix as much as the clock fix.** That tensor is 84 MiB at
   2048 (4x smaller), and the whole activation bill drops with it. `MAX_SEQ_LEN =
   2048` now bounds the ladder instead of 8192.
2. **`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`** is set at module scope,
   before the first CUDA allocation, so a cached segment grows into its neighbours
   instead of leaving holes. It is printed at startup (`allocator: ...`) so a log
   proves it took effect.
3. **A rung's peak is measured in RESERVED bytes, not allocated**
   (`probe_and_measure`): the old measurement scored those 746 MiB of fragments as
   free budget for every higher rung. `max_memory_allocated` stays as a floor in
   case `preflight()`'s `empty_cache()` touches the accumulated stats.

Lesson: one probe step is not a schedule. The preflight can prove a rung fits one
step; only the per-token cost times the step count says whether 92 of them fit a
session - and only a steady-state margin says whether the 60th one will also fit.
`SCRIPT_REVISION` is `v30-seq2k-expandable`. No submission quota was spent on this
run: it died in training, and a failed training session is not a scored submission.

## 2026-11-06 - the v27 return measures the probe's blind spot exactly

The 2026-10-27 return (`v27-local-only`, `trained in 14683s (23 steps)` - the run
that produced the adapter still being served, sha256 `df330efd...`) is the only run
with a full rung table, and its numbers explain the OOM better than the traceback
does. At the rung the ladder accepted, seq 8192, in that four-shard run:

- the guard scored the peak as **12.52 GiB above baseline**, i.e.
  `max_memory_allocated` minus baseline - the figure the ladder extrapolates from;
- at that same moment the allocator already held **18.72 GiB reserved** on a
  22.03 GiB card: 2.87 GiB sat in fragments the guard cannot see, and only 3.31 GiB
  was actually free;
- the failing training step then held **21.93 GiB** (20.97 GiB allocated), 5.8 GiB
  above the probe's allocated peak and 3.2 GiB above its reserved peak.

So a rung the ladder accepted had 3.2 GiB less headroom in steady state than the
probe reported. That is what v30 measures reserved bytes for, and why 2048 (probe
peak 3.21 GiB allocated, 7.46 GiB reserved) is the rung with margin rather than the
rung that merely fits.

## 2026-11-06 (v30) - the guard's rung was right about the probe and wrong about the step

The v30 session is the first one that ran the recipe it was written for: one GPU,
`allocator: expandable_segments:True`, `across 1 device(s)`, `pre-flight PASSED at
seq 1792`, 92 steps announced. It died on the first real training step: `Tried to
allocate 448.00 MiB`, with 21.36 GiB allocated and only **91.65 MiB reserved but
unallocated**. Fragmentation was fixed (746 MiB -> 92 MiB); the rung was not.

The arithmetic is the finding. The ladder measured 1792 at **4.09 GiB above
baseline** and accepted it against a 5.02 GiB budget (0.9 x 5.02 = 4.52). The
Trainer's step then held 21.36 GiB and asked for 448 MiB more - **5.06 GiB**, 0.97
more than the probe ever touched. Optimizer state, the eight-step accumulation
window and the backward's recompute buffers only exist once `Trainer` does, and the
probe runs before it exists, so no preflight could have seen them.

Changes, all in `train_lora_sft.py` and its cell:

- `TRAINER_STEP_RESERVE = 1.5 GiB` is added to every rung's measured peak in
  `affordable` and `pick_rung`. At this card's 5.02 GiB budget that refuses 1536
  (3.46 + 1.5 = 4.96 > 4.52) and lands on **1280** (2.91 + 1.5 = 4.41), where the
  real step should need ~3.9 GiB and leave ~1.1.
- `MAX_SEQ_LEN` 2048 -> 1536, so the ladder does not spend a probe on a rung the
  reserve already rejects.
- `step_memory_callback` prints the Trainer's own peak for its first two steps, so
  the reserve becomes checkable against every log rather than a number only a
  crash revealed.
- Cell F-pre now ranks bundle candidates by `adapters/`,
  `adapters/main_lora/adapter_config.json`, `skills/`, `configs/` and
  `eval_config.yaml`, and refuses `sample_submission`. The failed session had
  copied the competition's starter tree - the old fallback matched any path
  containing "submission" and sorted alphabetically, so
  `/kaggle/input/competitions/.../sample_submission` won. Its copy had no
  `adapters/` and no `skills/`, and its `agent.yaml` had no `adapter:` line for
  Cell F to enable.

`SCRIPT_REVISION` is `v31-seq1280-reserve`. No submission quota was spent: the run
died in training, and a failed session is not a scored submission.

## 2026-11-07 (v31) - the probe cleared 1280 and the Trainer missed by 64 MiB

The first run that reached training with the reserve in place. It also proves the
Cell F-pre fix landed: `from: /kaggle/input/datasets/...gemma4-devagent-submission
(bundle score 4)`, not the competition's `sample_submission`.

The ladder chose **1280**: 512 at 1.27 GiB, 1024 at 2.35, 1280 at 2.91, and 1536
refused by prediction plus the 1.50 GiB reserve. The Trainer's first step then
reached **21.62 GiB allocated** - 4.85 GiB above the 16.77 baseline - and died
asking for **64.00 MiB**, with 35 MiB free and 143 MiB reserved-but-unallocated.

So the reserve was directionally right and numerically short: 1.50 against a real
gap of 2.0, off by 0.45 GiB plus the allocation that tipped it. The useful fact is
not 4.85; it is that the gap moves (0.97 at 1792 in v30, 2.0 at 1280 in v31) and
only appears once `Trainer` exists. No constant can be validated without spending
the session it is supposed to save.

What replaces the guess: **a rehearsal of one real step**. After the ladder picks a
rung the cell builds the same `ChunkedCausalTrainer` with `learning_rate=0.0`,
`max_steps=1` and no checkpoint, runs it, and on `out of memory` steps down to the
next measured rung and rehearses again. Same rows, same seed, same collator, same
accumulation window, so it replays the step that would have died; `learning_rate=0`
means the weights are untouched, and the rehearsal's optimizer state is thrown away
with its trainer. The reserve stays as a floor for the ladder's arithmetic; the
authority is now the Trainer's own first step.

Two more fixes on the same path:

- `install_adapter` used to `sys.exit` when `agent.yaml` had no commented
  `adapter: main_lora` line - and the mounted Dataset's file has no such line at
  all, commented or active. A run that trained for hours would have died at
  `[6/6]`. It now appends the key.
- The prelude's `WARNING: this tree has no adapters/` was accusing the correct
  tree: `adapters/` is Cell F's output, so the published Dataset cannot have one.
  It is a note now, and the `adapter:` line message says what `[6/6]` will do.

`SCRIPT_REVISION` is `v32-rehearsal`. No submission quota was spent.

## 2026-11-07 - why every import came back with an empty Input panel

The training notebook's `metadata.kaggle.dataSources` pinned **datasetVersion
21257148** since 2026-11-01. No session return after that date carries it - v29
returned 21325104, v30 21642806, v31 21695033, and every one of them keeps the
other four entries - so it names a version Kaggle can no longer resolve. An import
resolves the pinned list as a list: one dead id and the notebook comes back with
nothing attached, which is what the user hit on every import since the SFT set was
republished, and why every returned notebook had a hand-picked source set.

Re-pinned to the five the v31 session actually mounted, in its order: competition
149921, 18130090 (4-bit base), 21293082 (sft_train.jsonl), 21695033 (submission
bundle, the one Cell F-pre printed) and kernelVersion 355860314 (wheelhouse).

`tests/test_notebook_import.py` now pins **both** notebooks' lists, checks every
entry is a source kind Kaggle imports, and rejects duplicate ids - the previous
version only covered the serving notebook, which is how the training file drifted
onto a dead pin unnoticed.

## v32 (2026-11-07): the inputs came back, and the ladder blamed itself

The re-pinned notebook imported with all five sources (Cell F-pre printed
`from: /kaggle/input/datasets/bokhangnghunh/gemma4-devagent-submission (bundle
score 4)`), so the empty-Input-panel failure of the previous four imports is
closed: it was the stale `datasetVersion 21257148` pin.

What the log then showed is a new failure, and it was the rehearsal's own:

```
memory [after load]: allocated 16.75 GiB
  rung 1280 peak 2.91 GiB above baseline
[5/6] train
  rehearsing one real step at seq 1280
  REHEARSAL OOM at seq 1280: the probe cleared it at 2.91 GiB above baseline
  stepping down to seq 1024: 181 sequences
memory [stepped down to seq 1024]: allocated 20.53 GiB      <-- was 16.75
  REHEARSAL OOM at seq 1024: ... the Trainer needed more
  stepping down to seq 512
memory [stepped down to seq 512]: allocated 19.97 GiB
  REHEARSAL OOM at seq 512
ERROR: the Trainer OOMed in rehearsal at every rung the ladder measured
```

Two separate defects, both in the v32 rehearsal:

1. **The failed step never gave its memory back.** The `except` handler printed
   a line and returned; the exception object -- and the Trainer frames and
   autograd graph it carries -- stayed reachable. 20.53 - 16.77 = 3.76 GiB was
   held, so 1024 started a full card and 512 inherited the same. This is the
   exact leak the *probe* needed `reclaim_exception()` for in v14 (2.58 GiB at
   4096, "the ladder failed all the way down to 512 on a 22 MiB allocation"), and
   the rehearsal was written without it.
2. **1280 was never affordable.** v31 measured the same gap: probe 2.91 GiB,
   first real step 4.85 GiB, death on a 64 MiB request with the card full. v32
   walked back into it because nothing compared the two numbers before spending
   the step. The step's overhead above the probe is now a constant
   (`TRAINER_STEP_OVERHEAD = 1.94 GiB`, v31's 4.85 - 2.91) and a rung inside
   `REHEARSAL_MARGIN` of the free memory is skipped by arithmetic.

Both are fixed in v33 (`v33-rehearsal-teardown`): the handler calls
`reclaim_exception(exc)`, prints the OOM's own message and the peak the step
reached, and the loop then *checks* that the allocator returned to the clean
baseline -- stopping with an explicit "restart the session" when it did not,
instead of reporting lower rungs that were never fairly measured. The rungs a
run will actually attempt, from this run's measurements (free 4.85 GiB):

| rung | probe | predicted (probe + 1.94) | + 0.5 margin | attempted |
|---|---|---|---|---|
| 1280 | 2.91 | 4.85 | 5.35 | no -- 0.50 GiB over |
| 1024 | 2.35 | 4.29 | 4.79 | yes |
| 512 | 1.27 | 3.21 | 3.71 | only if 1024 OOMs, and now from a clean card |

No new submission: the v32 session trained nothing, and a failed session spends
no quota.

## v34 (2026-11-07): v33 was never imported, and one failure is one failure

The 04:03 return contains the **pre-fix** Cell F: 1915 lines, `cell revision:
v32-rehearsal`, and the old `no checkpoint` print, while the checked-in file has
been `v33-rehearsal-teardown` (1996 lines, `step_down_rung` x3) since `4c9c549`.
Every other cell is byte-identical. So that session ran the notebook already in
Kaggle, not the imported file - the failure it reproduced is the one v33 exists
to fix, and no v33 behaviour has been measured yet.

That is a delivery failure with a cheap detector: Cell F prints `cell revision:`
about two seconds into `[1/6] environment`, before the install and before the
model load. The markdown cell now announces the same string on its first screen,
so the wrong file is visible before a session is spent.

The second change is what makes a failure survive: v33 stepped down a rung after
a failed rehearsal and only stopped when the teardown check failed. This repo
already measured that the memory after a partially executed backward cannot be
returned in Python (v16: clearing every frame left the allocator bit-identical),
so the honest design is one rung per process. A failed rehearsal now writes
`<out>/rehearsal_cap.txt` (`<fingerprint> <rung>`), prints the rung to re-run at,
and exits; the next run caps the ladder there, with a clean card, and deletes the
cap when a rehearsal succeeds. Cost of a failed rung: one model load, not one
session, and never a cascade that reports three failures for one.

## v35 (2026-11-07): the step cost 2.57 GiB more than the constant, so 1024 died 64 MiB short

The v34 run is the first log where the imported file is the file that ran: Cell F
was byte-identical to `notebooks/cells/train_lora_sft.py` (2050 lines, sha
`d0a359ae`), and `[1/6] environment` printed `cell revision: v34-rung-cap`. It
failed honestly, and its numbers name the cause:

| stage | 512 | 1024 | 1280 |
|---|---|---|---|
| probe (`preflight`) | 1.27 GiB | 2.35 GiB | 2.91 GiB |
| real Trainer step | - | **4.92 GiB floor** (died on a 64 MiB request) | - |

`TRAINER_STEP_OVERHEAD` was 1.94 GiB, measured at 1280 in v31. At 1024 the step
needed at least 2.57 GiB above its probe, so the ladder's own arithmetic said
`2.91 + 1.94 + 0.50 = 4.85 <= 5.02` and skipped 1280 only to step down to a rung
that could not fit: 1024 then failed with 11.12 MiB free and 2.34 GiB
reserved-but-unallocated (`expandable_segments:True` was already on, so this was
not fragmentation - the step wanted 21.75 GiB of the 22.03 GiB card).

v35 raises the constant to 2.60 GiB, the measured floor rather than the older
sample. A fresh session then prints `not rehearsing seq 1024` and `not
rehearsing seq 1280` by arithmetic and rehearses 512 in the same run - 1.27 +
2.60 + 0.50 = 4.37 <= 5.02 - so progress no longer needs a second import.

Two smaller corrections from the same run. The failed rehearsal left 3.11 GiB
live after `reclaim_exception`, so "re-run this cell" was wrong advice: a re-run
is the same process and cannot reload the model. It now says restart the kernel,
and a guard at `[4/6]` exits in two seconds when the kernel still holds more
than 1 GiB. And the Trainer reports its own loss path now - the probe's earlier
report suppressed it, and the v18 session was lost to exactly that invisible
difference between the probe's path and training's.

## v36 (2026-11-07): the ladder was right, the step is not the step the probe priced

v35's run is the one that closed the ladder question. It skipped 1280 and 1024
by arithmetic exactly as designed (`6.01` and `5.45` GiB predicted against
`5.02` free), rehearsed 512 - the rung the probe priced at **1.27 GiB** - and
died there with `33.12 MiB` free on a `64.00 MiB` request.

`64.00 MiB` is `LOSS_CHUNK=64` rows of a 262144-wide fp32 head, i.e. the *first
head chunk of the step*, not the request that caused anything. By the time it was
made the card was already full, `4.92 GiB` above the same `16.77 GiB` baseline
the probe started from. The probe and the step run the same
`chunked_causal_loss` on the same rows at the same rung, so the 3.7 GiB between
them is allocated by what the Trainer does to the model, not by the loss.

Two things it does that the probe does not see:

- `TrainingArguments` never asked for `gradient_checkpointing`, so the Trainer
  ran the step on a model whose checkpointing it never claimed; only
  `_ensure_checkpointing` at load had set it. v36 passes
  `gradient_checkpointing=True` with `gradient_checkpointing_kwargs=
  {'use_reentrant': False}`, so the step and the probe are bound to the same
  setting by construction.
- `accelerator.prepare` calls `model.to(device)`, which moves every parameter -
  including the image tower `park_vision_tower` had put on CPU (`0.55 GiB`).
  v36 parks it again in `on_train_begin`, before the first step, and prints the
  drop.

The step is now traced for the rehearsal only, so the next log states the phase
instead of the ceiling: entry to the loss, after the backbone's hidden states,
and after the first head chunk, each with allocated and peak. `trainer begins`
prints the checkpointing flag and the model's train mode before step 1, and a
rehearsal OOM prints the last six traceback frames so the failing op is named.

## v36 result (2026-11-08): the checkpointing fix trained the model, and the run stopped at 24 steps

`[1/6]` printed `cell revision: v36-trainer-step-visible`, and the returned Cell F
is 2113 lines, sha `d18a3410` - the committed v36 cell. This is the first log
that measures v36 instead of v35.

**The fix worked.** `trainer begins: checkpointing True, training True`;
`vision tower parked on CPU: 17.32 -> 16.77 GiB` (the Trainer's `.to(device)` had
brought it back, as v36 predicted); the rehearsal at seq 512 then peaked at
**21.25 GiB** and survived, where v35 died at 21.99 GiB on a 64 MiB request. The
step's own peak was `4.63 GiB above baseline`: the ladder had reserved 1.50 GiB,
so the reserve is still under-measured, but checkpointing is what put the step
under the ceiling.

**Training ran 24 optimizer steps, not 92.** The cell printed
`23/epoch x 4 epochs = 92 total`, but the Trainer's own bar read
`[24/24 37:19, Epoch 4/4]` - it computed **6 steps per epoch** and finished four
epochs in 24 updates; `trained in 2344s (24 steps)`. `lora_out/torch/checkpoint-24`
is byte-identical to `final_adapter`, which is what a run whose last step is 24
leaves behind. The cell's estimate and the Trainer's dataloader disagreed and the
cause is not visible in this log, so the next training run must print
`len(trainer.get_train_dataloader())`, `args.per_device_train_batch_size`,
`args.gradient_accumulation_steps` and `state.max_steps` before `train()`.

Loss fell `3.1516 -> 0.9302` across the 24 steps, so the adapter trained rather
than idled.

**The adapter.** 110 `lora_B` tensors, 6,225,920 values, 43,859,880 B, sha256
`427eefe5e50cdabd3cb3b4ce283db9dc7530c438590a2496391892ac73a5b0d3`, `REAL` in
Cell Q (`|value| 0.001995 .. 0.04637`, layers 18-59). Installed at
`submission/adapters/main_lora/`; no published dataset version carries these
bytes.

**What it is not.** 24 steps on the same 181-row set is the one-pass shape the
five adapters that scored 0.10-0.13 already had - not the four-epoch arm this run
intended. The shipped bundle still serves the base model (the 0.17 arm), so this
adapter does not change the next submission.

## v37 (2026-11-08): pin one device, so the step count is the planned one

v36 trained - checkpointing was the bug - but it executed 24 of the 92 optimizer
steps the cell printed: `[24/24 37:19, Epoch 4/4]` and
`trained in 2344s (24 steps)`. Six steps per epoch is `181 // (1 x 8 x 4)`, and
`lora_out/torch/checkpoint-24` is byte-identical to `final_adapter`: the Trainer
divided its step math by the four L4s the session exposes, while only GPU 0 holds
the model. That is why the four-epoch change produced a one-pass adapter, and it
applies to every adapter trained so far.

v37 pins `CUDA_VISIBLE_DEVICES=0` before torch initialises CUDA and prints the
Trainer's own arithmetic before `train()` - dataloader length, per-device batch,
accumulation, world size, its steps per epoch against the cell's 23, and a
WARNING when the two disagree. If the pin does not take (a prior cell may have
initialised CUDA already), `[1/6]` still lists four GPUs and the warning names
the divisor that moved, so the next log cannot hide it.


## v31 base arm, second local read (2026-11-08): 1/10 on the fixed notebook

The serving return (`eval_details_v31-patch-hygiene`, submission dataset version
`21838342`, model `897258`) ran **ARM='base'**: Cell R printed `== Cell R: arm
'base' ==` and `agent.yaml adapter line: (no adapter line - already gone)`, Cell S
`no adapters/ in this bundle` then `LoRA off`, and vLLM came up at tp=4. That is
why this run never reached the `len(adapters)` line the same notebook dies on
under ARM='adapter': with no adapters the cell takes its own `adapters = []`
branch, and `len([])` is fine. **The returned Cell R (13,777 chars, sha `03ed899d`) and Cell S (5,680 chars, sha
`582625e0`) are byte-identical to the committed cells**, so this is a run on the
fixed notebook: `manifest_names([])` returned `[]`, `LoRA off` followed, and vLLM
started - the base path is clean through both fixes. The adapter branch is still
unrun, so the `AdapterManifest` fix has no in-session proof yet.

**1/10 resolved** - `rich_4077` again, with a 324-char patch, 9 calls, 72 s. The
earlier v31 base twin measured 2/10 and its hidden score was 0.13 (`58005205`);
two reads of the same prompt one task apart is what "local read is a floor"
looks like, and it does not move the v31 estimate.

| task | resolved | exit | calls | s/call | patch_chars | diff | time | note |
|---|---|---|---|---|---|---|---|---|
| fastapi_15023 | no | 2 | 28 | 5.9 | 1668 | +30/-2 | 166 s | 1 import line deleted |
| fastapi_15280 | no | 1 | 28 | 6.1 | 1019 | +14/-0 | 171 s | no import smoke test |
| fastapi_15588 | no | 1 | 18 | 10.1 | 1328 | +14/-4 | 181 s | |
| fastapi_15589 | no | 1 | 24 | 14.2 | 3547 | +67/-2 | 340 s | clock timeout |
| fastapi_15661 | no | 2 | 22 | 15.5 | 943 | +31/-0 | 341 s | timeout, no smoke test |
| rich_3676 | no | 1 | 27 | 7.5 | 1563 | +18/-0 | 203 s | |
| rich_3934 | no | 1 | 28 | 12.1 | 406 | +9/-0 | 338 s | clock timeout |
| rich_4070 | no | 1 | 13 | 26.1 | 1047 | +11/-6 | 339 s | timeout, 6 import lines deleted |
| rich_4077 | **yes** | 0 | 9 | 8.0 | 324 | +3/-0 | 72 s | |
| rich_4079 | no | 1 | 28 | 11.0 | 746 | +19/-0 | 308 s | no import smoke test |

Timeouts 4/10, empty patches 0/10, patches deleting >40 lines 0, patches
deleting imports **7/10**, patches touching tests 0. The clock, not the 28-call
cap, ended four tasks, and rule 16 (import smoke test) was still not followed
where it mattered - the same shape as the 2026-11-05 read, so v31's two added
rules are not what is losing these tasks.

**Two defects the return exposed, both fixed the same day.** Cell S called
`len(adapters)` on the `AdapterManifest` `discover_adapters` returns, which has
no `__len__`: the adapter arm died there after Cell R had already verified the
bytes (`eedd1e2`, reuses `measure_adapter_kv.manifest_names`). And the v30
rebuild left `agent.yaml` with no `adapter:` line at all, so ARM='adapter' would
have mounted and verified the LoRA and served the base model anyway - Cell R now
writes `adapter: main_lora` on exactly the switch that strips it for the base arm
(`db0a385`). Both are committed, and both are what this session ran.

No submission quota was spent on this run.

## The adapter arm's first real attempt died in Cell A (2026-11-08)

The serving kernel's newest version is `KernelWorkerStatus.ERROR` at 09:26 UTC, 18
minutes after the base run was saved, with

    AssertionError: agent.yaml still serves an adapter ('main_lora'); v30 is the base arm

raised at In [3] - Cell A, `notebooks/cells/verify_prompts.py` - after 87.8 s. Cell R
had done its job: it copied the dataset, verified the adapter bytes, appended
`adapter: main_lora`. The verify cell then refused the bundle, because it had been
written for the base arm alone (`assert "adapter" not in root_cfg`) and called any
adapter key a defect. Nothing was served, no GPU time was spent, and no submission
quota was touched (`Submissions today: 0`, `Remaining today: 1`).

The cell now takes the arm from the working copy instead of asserting one: with
`adapters/` mounted it requires `adapter: main_lora`, the weights file and `r=8` on
`q_proj`/`v_proj`; with `adapters/` gone it requires no adapter key. The base arm and
the adapter arm can no longer disagree about what is being served, and the OK line
names the arm it checked.

## The fixed cells ran clean, on the base arm again (2026-11-08, 17:04 local)

The new version is `KernelWorkerStatus.COMPLETE` and carried the arm-aware Cell A and
the `manifest_names` Cell S (`1d1c400`, `eedd1e2`). Its `ARM` was still `'base'`, so
this is a second base reading, not the adapter arm:

    == Cell R: arm 'base' ==              adapters/ removed, agent.yaml has no line
    arm: base | no adapters/, no adapter line
    no adapters/ in this bundle ... LoRA off ... vLLM server started (tp=4)
    Resolved with non-empty patches 3/10 (rich_4077, rich_4079, rich_3676)

Both earlier blockers are gone in-session: Cell A's arm check passes on the base shape,
and Cell S no longer calls `len()` on the adapter manifest.

3/10 against the 1/10 of the same arm at 03:10 - same code, same pinned prompts - is
run-to-run variance, not a change. It is the cleanest evidence yet that a local count
cannot gate a submission.

What the return says about the budget: `rich_4070` hit the 330 s wall (330.3 s, 28
calls), `fastapi_15589` 308.8 s and `fastapi_15661` 303.6 s; `fastapi_15280` spent 28
calls and 198 s and submitted an empty patch. Rule 10 still loses to the repro habit -
`fastapi_15588` wrote `repro.py` into the repo and shipped it in the patch - four tasks
never ran an import smoke test (rule 16), and two patches delete import lines.

The eval cell kept `RUN_TAG = 'v31-patch-hygiene'`, so these details landed under the
same name as the 03:10 ones; the notebook (`sha256 1b3a72fb...`, 700,738 B) and the two
arm lines are what separate the runs.

No submission quota was spent. The adapter arm has still never run, and the one
submission left today should not buy a third base reading.

## The adapter arm finally ran, and locally it read below base (2026-11-08, 18:03 local)

`v36-adapter-v31` is the first session where the adapter arm got past Cell R at all:

    == Cell R: arm 'adapter' ==   mount sha256 427eefe5..., 220 tensors, 43,859,880 B
    agent.yaml adapter line: adapter: main_lora (added)
    arm: adapter | 43,859,880 B weights | r=8 on q_proj/v_proj
    LoRA on: 1 adapter(s) ['main_lora'], max_loras=1, max_lora_rank=8
    Resolved with non-empty patches 1/10 (rich_4077)

The A/B this week was aimed at now exists locally: base+v31 read 1/10 at 03:10 and
3/10 at 17:04; adapter+v31 read 1/10 at 18:03. Two of three identical-code readings
are 1/10 - the local number does not separate the arms, which is the whole argument
for spending the submission on the unknown one.

What did move is clock pressure. Three tasks hit the 5.5 min wall (fastapi_15280,
fastapi_15661, fastapi_15589) and a fourth ended empty at 28 calls (rich_4079). The
diagnostic's own arithmetic: adapter 211 calls at 12.0 s/call against
base 245 calls at 9.8 s/call - LoRA decoding is slower, so the
same wall buys fewer calls. `fastapi_15023` rewrote a whole file (+14/-58, 1 import
line deleted); `rich_4070` deleted 13 import lines across 28 calls with no import
smoke test (rule 16).

The artifact is the first adapter-bearing bundle since v16: `submission.zip` 38.60 MiB
(40,473,641 B), `agent.yaml` 1,545 B with `adapter: main_lora` on line 30, mount
fingerprint 427eefe5... matching the trained file.

No submission was spent. Base+v31 is scored (0.13, ref 58005205); adapter+v31 is the
only arm whose hidden score is unknown, so it is what the next submission buys.

## 2026-11-09 - 0.15: the adapter at the v31 budget, and the one empty cell

`58144755`, `COMPLETE`, **0.15** - the first time an adapter-bearing bundle has scored
above the base model at the same configuration (0.13 at `58005205`).

The rule pre-registered on 2026-11-06 said: >= 0.20 training is the lever; 0.10-0.17 is
inside the flip rate, repeat once; <= 0.08 drop the adapter. **0.15 fires the middle
band**, so by the letter of that rule this is not a verdict and the next submission
repeats the same arm.

I am deliberately not doing that. A repeat buys "is 0.15 really above 0.13" - about one
task of information - while the remaining wall is days, and the combination the table
leaves open is worth more: the v30 prompt scored 0.17 without an adapter, the adapter
scored 0.15 without that prompt, and both halves are measured. The v31 prompt's two new
rules were added on the theory that they were free; 0.13 says they were not.

**The 2x2, now three cells full.**

| | v30 prompt, 8,444 B | v31 prompt, 9,163 B |
|---|---|---|
| base | **0.17** (`57962857`) | 0.13 (`58005205`) |
| adapter | submitted 2026-11-09 (this entry) | **0.15** (`58144755`) |

**What the local read could say.** 1/10 resolved (`rich_4077`) against base's 1/10 at
03:10 and 3/10 at 17:04 on the same ten tasks - three readings of one code path, two at
1/10. The clock, never the cap, ended three: `fastapi_15280` 335 s/28 calls,
`fastapi_15661` 335 s/16, `fastapi_15589` 338 s/16, plus `rich_4079` empty at 28 calls.
The per-call price of the adapter is 12.03 s against 9.78.

**The change, one file.** `prompts/system.md` 9,163 -> 8,444 B (v30, sha256
`9d6032f9...`); the adapter, `agent.yaml`, `eval_config.yaml` and every config are
byte-identical to the 0.15 bundle. Cell A's pins moved with the prompt: the three
v31-only rule-8 asserts became v30's "call lost an argument" / "never more than once" /
rule 7's "drop that edit", and rule 10 is asserted on v30's wording
("No heredocs and no scratch scripts", "anything you create inside `/workspace` lands
in the patch"). v30's own dataset version cannot be reused - it carries no `adapters/` -
so the bundle is republished with the adapter included.

**Published for the next submission.** The bundle is now the newest version of
`gemma4-devagent-submission` (uploaded 2026-11-10 00:36 UTC, nine entries):
`prompts/system.md` 8,444 B, `adapters/main_lora` a single 43,859,880 B copy,
`agent.yaml` still base-shaped so Cell R appends the adapter line, and every config
byte-identical to the 0.15 bundle. The first attempt staged
`adapters/main_lora/old/` and doubled the 43 MB upload - the trap AGENTS.md already
records; the clean republish carries one copy and `datasets files` shows no `old/`.
Cell A was executed against exactly this tree before the upload and printed
`arm: adapter | 43,859,880 B weights | r=8 on q_proj/v_proj` plus "v30 prompts ...
on the adapter arm".

## 2026-11-10 - adapter + v30 prompt on ten tasks: 4/10, the best local read yet

The v38 bundle (8,444 B prompt, rank-8 adapter, 28 calls / 5.5 min / 4096 thinking,
dataset version `21926323` selected in the returned notebook's Data panel) ran end to
end. Cell R printed `arm 'adapter'` with sha `427eefe5...`; Cell A printed `arm:
adapter | 43,859,880 B weights | r=8 on q_proj/v_proj` and "OK: v30 prompts ... on the
adapter arm"; Cell S printed `LoRA on: 1 adapter(s) ['main_lora'], max_loras=1,
max_lora_rank=8`; the packaging cell wrote `submission.zip` at 38.60 MiB and the
downloaded archive holds `prompts/system.md` 8,444 B and
`adapters/main_lora/adapter_model.safetensors` 43,859,880 B inside 13 entries.

| task | resolved | calls | seconds | what the trace shows |
|---|---|---|---|---|
| fastapi_15023 | no | 27 | 224 | patch landed in `docs_src/`, three duplicate calls, hit the 28-call cap |
| fastapi_15280 | no | 28 | 276 | repeat storm: 141 x the same `read_file applications.py start_line=1712`, 157 steps, no edit attempted |
| fastapi_15588 | no | 16 | 270 | six failed `old_string` edits on one block, tests still failing |
| fastapi_15589 | **yes** | 23 | 340 | six `repro.py` rewrites, then a clean fix |
| fastapi_15661 | no | 12 | 337 | first edit at call 13, two malformed calls, never submitted |
| rich_3676 | **yes** | 23 | 337 | |
| rich_3934 | no | 18 | 260 | three `reproduce_issue*.py` scratch files shipped inside the patch |
| rich_4070 | no | 25 | 338 | nine edits, 308k tokens, never submitted |
| rich_4077 | **yes** | 20 | 142 | fastest resolution of the run |
| rich_4079 | **yes** | 28 | 160 | resolved at the cap |

220 calls over 2,684 s is 12.2 s/call, the same decode tax the v31 run paid (12.0 s),
so 4/10 is not a budget artefact - two tasks resolved inside 160 s. Against the same
adapter at v31 (1/10) and the best base read (3/10 this week), this is the strongest
local number in the project, and still only a floor that must not gate a submission.

## 2026-11-11 - adapter+v30 scored 0.13; the 2x2 is flat and one task died by a single token

`58195183`, `COMPLETE`, 0.13. The 2026-11-10 return was the adapter on the
8,444-byte v30 prompt, the last cell of the table; [score_history.md](score_history.md)
carries the 2x2 and the arm-wide conclusion.

The ten traces of that run are the first exact failure census this project has had,
because the ATIF steps carry every tool call of a response instead of a summary:
361 calls over 10 tasks, and **exactly one response carried more than one call** -
`fastapi_15280`, 155 calls, 145 of them byte-identical `read_file` reads of
`fastapi/applications.py` from line 1712. The other nine tasks emitted one call per
response, as the prompt asks.

That one response is the whole of `fastapi_15280`'s loss. Its observations pushed
the prompt to 24,577 tokens; `max_output_tokens: 8192` reserves the rest of a
32,768 window; 24,577 + 8,192 = 32,769. vLLM answered
`ContextWindowExceededError`, the patch was empty, and the task ended at 28 counted
calls / 276 s. One token.

So v32 changes one config number and nothing else:

- `configs/sampling.yaml`: `max_output_tokens` 8192 -> 6144. The input ceiling rises
  from 24,576 to 26,624, which covers the largest prompt the run produced, while
  6144 stays above the 4096 thinking budget so no thought is truncated.
- the prompt is byte-identical to v30 (8,444 B, sha `9d6032f9...`) and the bundle is
  base-only, because the adapter is now priced at 12.2 s/call against base's 9.78
  (+25%) and has never beaten base at the same configuration.

Decision rule for this score, pre-registered here: **>= 0.20** the headroom change
paid and the next lever is the 5.5-minute clock; **0.16-0.19** base+v30 reproduced
and the arm axis is flat, so the next lever is per-call latency; **<= 0.15** neither
reproduced, and the next lever is the prompt and the tool-call shape, not the
weights.

## 2026-11-11 - v32 base run: the one-token crash is gone, the clock is what remains

The v32 bundle (v30 prompt byte-identical at 8,444 B / sha `9d6032f9...`, base arm,
`max_output_tokens` 6144) ran the same ten frozen hold-out tasks. `Cell A` printed
`arm: base | no adapters/, no adapter line` and the v32 OK line, so the mount happened.

**1/10 resolved** (`rich_4077`, 18 calls / 220.6 s), 219 calls total. The fix did what it
was bought for: zero `ContextWindowExceededError`, zero `finish_reason: length`, and
`fastapi_15280` - the task that died at 32,769 tokens against a 32,768 window - ran 30
calls to an empty patch at 256.5 s instead of crashing. Malformed calls fell to 1 in 219
(v30: 38 in 269, v31: 6 in 220).

What killed the other nine was the clock, not the tool schema. Seven of ten hit the
~330 s wall (`fastapi_15661` 13 calls, `rich_3676` 18, `rich_3934` 19, `fastapi_15589`
20, `rich_4070` 27, `fastapi_15023` 28, `rich_4079` 28); `fastapi_15588` and
`fastapi_15280` finished with non-empty patches that failed tests. First edits arrived
late - call 29 of 30 on `fastapi_15280`, call 28 of 28 on `fastapi_15023` - and
`fastapi_15589` burned three calls on the same `python3 repro.py`.

The read is not evidence of regression. Local reads on this exact sample have been
1/10, 1/10 and 3/10 for base+v31 on the same day; local has never ranked an arm, and
the hidden score is the only A/B. The 6144 cap never fired, so the submitted artifact
is base + the 0.17 prompt, and the pre-registered rule still decides the next move:
>=0.20 headroom paid and the next lever is the clock; 0.16-0.19 base+v30 reproduced;
<=0.15 the next lever is the call shape that spends 28 calls before the first edit.



## 2026-11-12 - v32 scored 0.15, and the trace census prices the clock at 13.1 s per call

Ref `58252437` (0.15, `COMPLETE`), the third band of the v32 rule. The 6144
cap never fired, so v32 was v30 plus 2 KB of unused headroom; 0.15 against
0.17 is 1.2 tasks, inside the 15% flip rate.

The census over the same ten traces (`results/traces/*.json`, all ten steps
carrying `extra.elapsed_s` and per-call `metrics`):

| task | calls | first edit | end s | s/call | cached tokens |
|---|---|---|---|---|---|
| fastapi_15023 | 28 | 28 | 335 | 12.0 | 0 |
| fastapi_15280 | 30 | 29 | 253 | 8.4 | 0 |
| fastapi_15588 | 13 | 3 | 238 | 18.3 | 0 |
| fastapi_15589 | 20 | 5 | 332 | 16.6 | 0 |
| fastapi_15661 | 13 | 13 | 330 | 25.4 | 0 |
| rich_3676 | 18 | 11 | 317 | 17.6 | 0 |
| rich_3934 | 19 | 4 | 285 | 15.0 | 0 |
| rich_4070 | 27 | 26 | 255 | 9.4 | 0 |
| rich_4077 | 19 | 4 | 218 | 11.5 | 0 |
| rich_4079 | 32 | 19 | 302 | 9.4 | 0 |

219 calls, 2,866 s, 13.1 s/call, `total_cached_tokens` 0 everywhere. At that
price the 330 s clock buys ~25 calls, not the 28 the prompt states, and the
tasks that spent them orienting (first edit at call 13, 19, 26, 28, 29) are
exactly the ones that timed out.

The harness warning reads `Only 8 tool call(s) remaining (20/28 used)`, so it
first appears at call 20 - the prompt promised it from call 10, which taught
the agent to keep reading for a signal that only arrives with two thirds of
the clock gone.

v33 changes only what the traces price: the truthful pace block (call 20, ~24
calls), rule 10's measured scratch-script cost, and a guarded
`enable_prefix_caching` request in Cell S that prints whether this harness
build accepts it. `max_output_tokens` stays 6144, thinking 4096, the wall 5.5
min (120 x 5.5 = 11 h of the 12 h limit, so it cannot move), and the cap 28.


### The v33 Cell A assert was broken, not the mount

The first v33 session stopped at Cell A with `system.md pace still promises the
budget_warning before call 20`, before Cell S ever started. The mount was fine:
the assert compared `"first
appears at **call 20**"` - a literal newline -
against a whitespace-flattened string, so it could never pass, and the assertion
was never executed against the shipped tree before the notebook was imported.
Cell A now prints the mounted `system.md` size and sha256 before it asserts
anything, and the cell has been run against the published six-file tree
(9,014 B, `4bb000602eec1a62`, `arm: base`, `OK: v33`) rather than assumed. No
eval ran and no submission was spent.


## 2026-11-12 - v33 ran: prefix caching is not a field, and the clock stopped binding

The v33 session mounted the right bundle (`system.md: 9014 B sha256 4bb000602eec1a62`,
`arm: base`, `OK: v33`) and answered the latency question in one line:
`vLLM prefix caching: NOT EXPOSED by VllmConfig(model, port, host, tool_call_parser,
reasoning_parser, reasoning_config, default_chat_template_kwargs, limit_mm_per_prompt,
speculative_config, kv_cache_dtype, max_model_len, dtype, gpu_memory_utilization,
enable_auto_tool_choice, enable_lora, max_loras, max_lora_rank,
scheduler_reserve_full_isl, extra_args, startup_timeout, tensor_parallel_size,
health_check_interval, nvidia_lib_dir)`. There is no `enable_prefix_caching` field,
so v34 can only ask for it through `extra_args` (`--enable-prefix-caching`, vLLM
0.19.1) - a one-line change Cell S is already shaped for.

The run itself moved in the right direction without changing the score:

| task | calls | first edit | end s | s/call | patch | exit |
|---|---|---|---|---|---|---|
| fastapi_15023 | 28 | 22 | 232 | 8.3 | 1730 | 2 |
| fastapi_15280 | 32 | 29 | 261 | 8.2 | 0 | 1 |
| fastapi_15588 | 18 | 2 | 175 | 9.7 | 1674 | 1 |
| fastapi_15589 | 18 | 13 | 311 | 17.3 | 1172 | 1 |
| fastapi_15661 | 24 | 15 | 330 | 13.8 | 2731 | 2 |
| rich_3676 | 28 | 14 | 205 | 7.3 | 1570 | 1 |
| rich_3934 | 25 | 3 | 329 | 13.2 | 2210 | 1 |
| rich_4070 | 28 | 3 | 276 | 9.9 | 3888 | 1 |
| rich_4077 | 19 | 19 | 332 | 17.5 | 423 | 0 |
| rich_4079 | 31 | 19 | 211 | 6.8 | 347 | 1 |

251 calls in 2,662 s - **10.6 s per call against v32's 13.1** - and only two tasks
ended on the wall with no edit, against seven clock-outs before. `cached_tokens`
stayed 0, so the speed came from the pace block, not the server. Nine of ten
tasks now ship a patch and lose on the tests rather than on never editing, and
`rich_4077` is the only resolve for the fourth run in a row on this sample. Local
reads have never ranked an arm (v30 read 4/10 and scored 0.17 while v31 read 1/10
and 3/10 and scored 0.13), so 1/10 here is not a reason to withhold v33.


## 2026-11-13 - zero test runs in 251 calls

The v33 traces were re-parsed for test feedback: `run_command` fired 4-18 times
per task and **not one** matched `pytest`, `unittest` or `tox`. The prompt said
"at most two test runs" and the model spent them on `python3 -c` probes of its
own patch. Nine of ten patches then failed the task's test. v34 restores the
v30 prompt and adds one rule-12 sentence naming this census and the exact
command shape, because the missing step is one call, not a paragraph.


## 2026-11-13 - v35: the test rule becomes a loop, not a single run

v34 asked for one graded-test run, which is the right first step and the wrong
ceiling: it tells the agent that a failing test is the end of the task. The
outcome the harness grades is the test passing, so rule 12 now runs the test,
fixes the single assertion it names, reruns, and caps at three rounds with a
90-second per-run escape - a bounded version of the same loop a policy would
learn, costing calls this bundle already has at 10.6 s each.


## 2026-11-13 - the outcome-weighted exporter exists, and the corpus says wait

`training/export_outcome_sft.py` joins every `eval_details_*/` checkpoint to its
trace, keeps resolved rollouts with a non-empty patch, and emits step rows in the
exact schema `sft_train.jsonl` uses, with `weight = gamma ** (calls - shortest)`.
Run over every scored rollout we own (v32 and v33):

```
rollouts read: 10 | resolved with a patch: 1 | with a trace: 1
  rich_4077       calls= 19 weight=1.0000
corpus: 19 step rows over 1 task(s); calls 19-19; gamma 0.7; weight 1.0000-1.0000
threshold: BELOW - need >=30 rows over >=8 tasks before a training run is worth a submission
```

That is the honest state of the RL corpus: one task, twenty rows, no spread for
gamma to act on. The exporter gates itself at 30 rows over 8 tasks so a run
cannot be spent on a corpus that teaches one task.


## 2026-11-13 - v35 ran: 2/10, a new task solved, and the test loop fired three times

`system.md: 9204 B sha256 dd7a7e017366b381`, `arm: base`, and
`vLLM prefix caching: {'extra_args': ['--enable-prefix-caching']}` - the flag
was accepted and `cached_tokens` still read 0, so vLLM's prefix cache is not
what moved the clock.

The loop did: **2/10 resolved** against v33's 1/10 and v32's 1/10, and
`rich_3676` is a task no earlier run solved (24 calls, 151 s).
`rich_4077` resolved again (24 calls, 269 s). 249 calls at 10.1 s each, the
fastest measured; `rich_3934` ended at 11 calls with an empty patch and exit -1,
the only hard failure.

`pytest` ran three times in 249 calls - twice on `fastapi_15588`, once on
`fastapi_15589` - so rule 12 moved from never to occasionally, not yet to
usually. Nine of ten patches still ship without a test run, which is why the
corpus for the RL track grew by two successes, not by eight: the exporter now
reads two tasks over 24 calls each and still reports BELOW the 30-row/8-task
gate.


## 2026-11-13 - v36: the test loop moves into the pace script

v35 proved the loop works when it runs (rich_3676 solved for the first time) and
that it rarely runs (3 pytest calls in 249, two of them on one task). Rule 12
sits in the hard-limits list; the pace script is the block the traces show the
model follows - it cut s/call from 13.1 to 10.6 in v33 and moved first edits
from call 28 to call 3 on half the tasks. So calls 7-16 now say: run the graded
test file, fix the one assertion it names, rerun, cap at two reruns, and "a
patch that has never been run against its own test is not done".


## 2026-11-14 - v36 fires the loop 9 times and runs the wrong test on two of three tasks

v36 mounted `system.md: 9510 B sha256 375b165cc2f2bd5c`, `arm: base`, and the
pace script worked: **9 pytest runs in 258 calls** against v35's 3 in 249.
Resolved stayed **2/10** (`rich_3676` 18 calls/2311 B patch, `rich_4077` 19
calls/423 B), at 10.3 s per call.

The commands explain the tie:

- `rich_4077` ran `tests/test_file_proxy.py` - the graded test - and resolved.
- `fastapi_15588` ran `tests/test_sse_validation.py` four times; that file is a
  guess, the task never named it.
- `fastapi_15589` ran `tests/test_dependencies/test_utils.py` once and then
  `pytest reproduce_issue.py` three times - a file it wrote itself, which also
  breaks rule 10.

So the loop now happens and the *target* is the defect. v37 keeps everything and
requires the path: the task's own test file, or the `tests/` file containing the
symbol (`grep -rln '<symbol>' tests/`), and states that a self-authored test
proves nothing. `fastapi_15661` and `rich_4079` ended with exit -1 and empty
patches at 18 and 28 calls - a separate harness-level loss worth watching.

## 2026-11-14 - v37: 3/10, the best local run, and the escape hatch that keeps the loop from firing

v37 mounted `system.md: 9837 B sha256 90747161d2923c1e`, `arm: base`, tag
`v37-testpath`. It resolves **3/10** - `rich_3676` (27 calls, 1042 B),
`rich_4077` (28 calls, 324 B), `rich_4079` (30 calls, 562 B) - against v36's
2/10, at 241 calls and 11.0 s per call. `rich_4079` is the first time a task
that previously died at exit -1 comes back resolved.

The path rule works where it fires. Graded test touched: **3 of 10** against 1
of 10 in v36.

| task | graded test | what the agent ran |
|---|---|---|
| `rich_4077` | `tests/test_file_proxy.py` | it - resolved |
| `rich_3934` | `tests/test_live.py` | it - failed, shipped 296 B anyway |
| `rich_4079` | `tests/test_markdown.py` | grepped it, never ran it - resolved |
| `fastapi_15023` | `tests/test_tutorial/.../test_tutorial002.py` | `test_stream_yield.py` x3, its own file |
| `fastapi_15588` | `tests/test_sse.py` | `tests/test_sse_validation_tmp.py`, its own file |
| `fastapi_15280`, `fastapi_15589`, `fastapi_15661`, `rich_3676`, `rich_4070` | - | no test command at all |

So the loop is now correct in 3 places and absent in 7, and it fell back to a
self-authored file twice - the exact thing v37 forbids. The rule is
conditional ("the path the task names, otherwise grep"), and when the
condition cannot be met the model returns to the v33 behaviour: write a repro
script and call it a test.

`rich_3934` is the important new failure: it ran the graded test, watched it
fail, and shipped a 296-byte patch without rerunning. Targeting is solved
there; the missing step is the rerun-after-edit.

Clock: `fastapi_15661` ended at 328 s with exit -1 and a 0-byte patch; the
other nine finished in 155-309 s on calls, not time. One wall-out per run is
the standing cost.

## 2026-11-15 - loop-v1 adapter: 1/10, a submit_patch repeat storm, arm closed

Cell R verified the published file before vLLM started (`220 tensors, payload
43,827,200 bytes`, sha `ad026bf4...`, `r=8 on q_proj/v_proj`), Cell A printed
`arm: adapter | 43,859,880 B weights`, Cell S loaded it (`max_lora_rank=8`). The
eval then resolved **1/10** against the base's 3/10 on the same ten tasks.

The failure is behavioural, not budget:

- **repeat storms** - `rich_4077` called `submit_patch` 76 times, `rich_4079` 61,
  `rich_3676` 44; `rich_3934` issued the same `edit_file` 20 times;
  `fastapi_15588` the same edit 6 times.
- **84 malformed tool calls** across the run (missing required args), against 6
  in v31's 220 calls.
- 5 of 10 tasks hit the 5.5-minute wall, 7 shipped empty patches. Mean **36.6 s
  per call** (79 calls in 2,894 s) against the base's 11.0 - a consequence of the
  loops generating 600k-970k tokens on the worst tasks, not of KV-cache cost.
- The one resolve, `rich_4077`, came from 3 *executed* calls in 58 s: the patch it
  wrote was right and everything after it was submit_patch spam.

Why: loop-v1 made every fifth target `submit_patch`, so 20% of the loss mass
taught exactly that token sequence, and four epochs at lr 2e-4 drove loss to 0.02
- memorisation, not learning. The model replays the most reinforced target
verbatim and repeats it when the harness accepts it. Same shape as the 820-tensor
rank-16 adapter that scored 0.0 on a repetition loop in October.

Decision rule stated before the result: **<= 0.12 -> the adapter arm is dropped
for good**. 1/10 local is far below that, so the arm is closed. The base arm's
v37 bundle stays the artifact, and tomorrow's quota goes to it.

## 2026-11-16 - v38: the call cap, not the clock, ended 3 of 10 v37 tasks

Recomputing per-call latency from the v37 traces (delta of `elapsed_s`, not the
cumulative field) gives **8.7 s per call** and **zero calls over 60 s**, so no
command ever hung and the 240 s command timeout is not costing anything. What
does bind is the 28-call cap: `fastapi_15280` and `rich_3934` ended exactly at 28
calls holding a patch that still failed, and `rich_4079` resolved on its 28th.

v38 raises `max_tool_calls` to **34** and moves the prompt's own number with it
(the pace line is what the model budgets against; `verify_prompts.py` pins the
two together). At 8.7 s a call, 34 calls is 296 s of the 330 s clock, so the cap
still expires before the clock and the 12 h wall (120 x 5.5 min = 11.0 h) is
untouched. Prompt stays 9,875-free: the byte count is identical at 9,837 B, sha
`470b8791`.

Also fixed while verifying: `tests/test_cell_r.py` patched `ARM = 'base'`
literally and broke the moment the shipped cell was set to `'adapter'`; it now
swaps whatever arm the cell holds. And `tests/test_loop_corpus.py` compared the
corpus's system turn to the *live* prompt, which fails by design when the prompt
moves ahead of a published dataset - it now checks the row against its own
recorded hash.

Bundle published 2026-11-16 05:25 UTC, base arm, 9,837 B prompt.

## 2026-11-18 - loop-v2 on ten tasks: 4/10, and the loop it trained still does not fire

The v39 session (adapter `118c931c`, loop-v2 recipe: 420 rows, 4 turns, 1 epoch
at 8e-5) resolved **4/10** - `fastapi_15589`, `rich_3676`, `rich_4077`,
`rich_4079` - one more than the base arm's 3/10 on the same tasks (v37, 28
calls). It is the best local read this project has produced, tied with the
2026-11-10 adapter+v30 run.

The run's own numbers:

| | v39 loop-v2, 34 calls |
|---|---|
| resolved | **4/10** |
| counted tool calls | 245 |
| task time / s per call | 2,789.5 s / **11.4** |
| clock-outs (>= 330 s) | 5 |
| empty patches | 2 (`fastapi_15023`, `fastapi_15280`) |
| `pytest` runs | **6, in 2 of 10 tasks** |
| malformed calls | 10, of which 9 in `rich_4070` |

The adapter was trained to demonstrate one behaviour v37's traces lacked: run the
graded test, read the failure, edit, run it again. It fired in two tasks and in
none of the four that resolved, so the +1 is not that mechanism; it is ordinary
editing that happened to land, plus six more calls of budget. `rich_4070`'s
malformed-call storm and the clock-bound empty patches are the v30 failure modes
unchanged.

What this buys: the bundle (loop-v2 adapter at 34 calls) is the artifact for the
next submission, and the hidden score decides the arm. What it does not buy: any
claim that the corpus taught the loop.

## 2026-11-18 - loop-v2 scored 0.13: arm retired, and the "16 lifetime" cap was a misread

ref `58493270`, `COMPLETE`, **0.13** for the v39 bundle (loop-v2 adapter
`118c931c`, 9,837 B `470b8791` prompt, 34 calls / 5.5 min). Seven scored adapter
runs: 0.08, 0.10, 0.10, 0.12, 0.12, 0.13, 0.13, 0.13, 0.15. The base arm at
28-34 calls: 0.12, 0.12, 0.13, 0.15, 0.15, 0.15, 0.17, 0.17. The band written before the run said the
arm stays out at 0.13-0.15 - it fired. Cell R's default is `ARM = 'base'` again.

The local 4/10 did not transfer, as the rule in AGENTS.md says it will not. The
trace census explains the shape: the four resolved tasks ran no pytest, the loop
fired in 2 of 10 tasks, 245 counted calls at 11.4 s each produced 5 clock-outs
and 2 empty patches, and the adapter's ~30% per-call price is on every task.

`competition_get_submission_limits` reads `numTotal: 16`, `numAllowedNow: 1`,
`limitedByTotal: false` - so sixteen scored rows are a count, not the 16-submission
cap. No submission was lost; the note in AGENTS.md is corrected.

## 2026-11-19 - v40: the 0.17 text at 34 calls, base arm

The v30 text (8,444 B) is the only prompt with a 0.17 on the board, twice on
identical bytes. v40 restores it with the cap raised 28 -> 34 and the milestones
re-timed (verify 7-18, submit by 26, empty-tree escape at 16), and corrects the
one sentence that was untrue at every budget: the `budget_warning` first appears
at call 24 under a 34-call cap, not call 10. The v37 test-loop prose comes out
with the text; it raised local pytest runs 0 -> 9 and scored 0.15.

Checks: `sync_cells.py` plain pass, `py_compile`, `test_lora_preflight.py`,
`test_truncation.py`, `test_declared_model_fallback.py`, `test_cell_r.py real`,
`test_notebook_import.py` after staging.

Bands: **>= 0.20** cap paid; **0.16-0.19** cap flat, next is the v31 text at 34;
**<= 0.15** the 8,444-byte text was not the cause, next is the v37 text at 34.


## 2026-11-19 - v40 local read: 2/10, clock-outs 4/10, and the 0.17 bundle's own read was 0/10

The session that produced the next submission ran the frozen ten-task hold-out on
the base arm: Cell R `arm 'base'` (adapters/ removed), Cell A `8460 B sha256
fd2d35e0`, `max_tool_calls 34`, `max_output_tokens 6144`, thinking 4096, Cell S
`LoRA off`. 261 counted calls in 2,769 s = **10.6 s/call**; mean 277 s per task;
slowest 341 s.

| task | resolved | calls | s/call | patch chars | +/- | seconds | what the trace shows |
|---|---|---|---|---|---|---|---|
| fastapi_15023 | no | 34 | 6.5 | 458 | +1/-0 | 213 | spent the cap reading, first edit at call 33; collection still dies on `inline_snapshot` |
| fastapi_15280 | no | 33 | 10.3 | 4,124 | +81/-1 | 339 | first edit at call 30, clock-cut with a patch in flight |
| fastapi_15588 | no | 24 | 13.3 | 1,396 | +14/-4 | 319 | 3 failed `old_string` edits, 2 test-file edits, 4 pytest runs |
| fastapi_15589 | no | 33 | 10.0 | 5,441 | +107/-8 | 330 | five scratch files, 8 edits, graded tests never run |
| fastapi_15661 | no | 22 | 15.5 | 1,166 | +39/-0 | 341 | first edit at call 13, clock-cut |
| rich_3676 | no | 28 | 6.1 | 1,983 | +12/-0 | 172 | 2 test-file edits, one import smoke test |
| rich_3934 | no | 9 | 37.5 | 349 | +8/-0 | 338 | 9 calls in 338 s, clock-cut |
| rich_4070 | no | 28 | 12.1 | 3,140 | +15/-12 | 338 | 20 malformed `edit_file` calls, 29 edits, 12-deep identical streak, 9 import lines deleted |
| rich_4077 | **yes** | 22 | 6.1 | 396 | +3/-0 | 134 | resolved, fastest of the run |
| rich_4079 | **yes** | 29 | 8.5 | 562 | +3/-2 | 246 | resolved |

Resolved 2/10, non-empty patches 10/10, clock-outs 4/10, malformed calls 20,
scratch files 9 in 5 patches, first edits at calls 33/30/4/7/13/17/4/4/4/22.

Two comparisons matter more than the 2/10:

- **The bundle that scored 0.17 read 0/10 on these tasks** (v30, 2026-11-03,
  222 calls, 12.6 s/call, 9/10 patches). This run is +2 local tasks and -2 s per
  call against it, so the loose end is the hidden set, not the local one.
- **v31's rule 8 is the difference in the storm.** The v30 text has no
  malformed-call escalation; the same defect read 38 malformed calls at v30, 6 at
  v31, and 20 here in a single response. Rule 8 costs calls when there is nothing
  to escalate, and saves a task when there is.

Next: submit this artifact (row 17) as soon as its Kaggle version number is read
off the Versions tab; the next build is the same text at `temperature: 0.4` if the
score lands in 0.16-0.19. The 5.5-minute clock cannot move (120 tasks x 5.5 min =
11.0 h of the 12 h wall), so the only remaining cheap knob is sampling.


## 2026-11-19 evening - a second pass of the identical v40 bundle: 2/10, one task in common, and v40 goes in as row 17

The return downloaded at 15:12 local is a **second independent run** of the v40
bytes, not a re-download: Cell A `8460 B fd2d35e0`, cap 34, `max_output_tokens`
6144, arm base, LoRA off, and it carries its own `eval_details_v40-cap34` with a
different per-task table. It resolved **2/10** (`rich_3676`, `rich_4077`) against
run 1's (`rich_4077`, `rich_4079`) - same count, **one task in common**, union
three. 283 calls in 2,773 s = 9.8 s/call; two clock-outs (`fastapi_15589` 340 s,
`fastapi_15661` 341 s) against run 1's four; four tasks at the 34-call cap.

Read: the local count is a rate (~20%), not a task set, and a one-task local
difference is noise. Per-task table and the ledger consequence are in
[score_history.md](score_history.md).

The bundle went in at 19:32 UTC as ref **`58576648`** (row 17); `numAllowedNow`
is 0, so the next submission is tomorrow's. The returned notebook also moved the
serving pin from `22340752` (the 2026-11-17 loop-v2 adapter bundle) to
`22431496` (v40), which `tests/test_notebook_import.py` now expects - the Cell A
line above is the proof of what that version actually contained.

## 2026-11-20 - v40 scored 0.12; v41 is the exact 0.17 prompt bytes at 28 calls with temperature 0.4

`kaggle competitions submissions` moved row 17 (`58576648`) to `COMPLETE` at
**0.12**, 2.9 tasks under row 7 and 1.7 under row 11 on the same prompt text with
only the call cap changed. The `<= 0.15` band fired.

Built instead of the band's stated action (v37 text at 34 calls), for the reason
recorded in [score_history.md](score_history.md): prompt length is monotone with
loss (8,444 B 0.17/0.15; 9,014 B 0.12; 9,163 B 0.13; 9,837 B 0.15), and v40
confounded text and cap. v41 restores the row-7 bytes exactly - `prompts/system.md`
8,444 B sha256 `9d6032f9...`, the sha this ledger already records for version 48 -
and changes one knob:

- `configs/sampling.yaml`: `temperature` 0.2 -> 0.4 (public ablation 51/129
  against 48/129); `max_output_tokens` stays 6144, thinking 4096.
- `eval_config.yaml`: `max_tool_calls` 34 -> 28, so the cap expires at 243 s of
  the 330 s clock instead of 333-360 s.
- `notebooks/cells/verify_prompts.py`: `V41_SYSTEM_SHA256 = 9d6032f9...`,
  "28 tool calls", "From call 10", "calls 7-16, verify", "by call 22", the
  28-call arithmetic, and a new pin that `temperature == 0.4`.
- `notebooks/cells/eval_phase1.py`: `RUN_TAG = 'v41-temp04'`.

Published as a new `bokhangnghunh/gemma4-devagent-submission` version from
`.freebuff/staging-v41` (seven files, no `adapters/`); `datasets files` shows
`prompts/system.md` at 8,444 B. Checks: `sync_cells.py --write` exit 1 by design,
plain pass `== all in sync ==` exit 0, `py_compile` clean, 124 preflight, 8
truncation, the fallback suite, `test_cell_r.py real`.

Next: row 17's artifact is spent; v41 needs its Kaggle version number from the
Versions tab and a submission once quota resets.

## 2026-11-21 - v41 ran before submitting: 1/10, and the clock beat the cap again

`v41-temp04` committed on the L4 (`Save & Run All`, 42.1 min, 214 calls). Cell A
printed the v41 fingerprint - `system.md: 8444 B sha256 9d6032f9`,
`max_tool_calls 28`, `temperature: 0.4`, `arm: base` - and the committed run
re-pointed `metadata.kaggle.dataSources` at submission dataset version
`22520947`, so the scored rerun mounts v41 rather than v40.

Resolved 1/10 (`rich_4077`, 13 calls, 95 s). Four tasks hit the 330 s clock at
18-25 calls, not at the cap: at this sampler a call costs 12-19 s on the long
tasks (11.8 s mean against the 8.68 s public figure), so a 28-call budget no
longer fits inside the clock for them. Two more (`fastapi_15280`,
`rich_4079`) ended at the 28-call cap with failing tests.

Ingested the return with `sync_cells.py --write` (eight cells adopted, 44
outputs kept, plain pass `== all in sync ==`), bumped
`tests/test_notebook_import.py` to `22520947`, and recorded the run in
`docs/score_history.md`. The local 1/10 does not gate the submission - 0/10
scored 0.17 and 4/10 scored 0.13 on this same table.
