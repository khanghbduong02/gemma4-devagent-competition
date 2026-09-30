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
- `git add -N` is needed for new files to appear in the scored patch.

Result: _(fill in after the run)_