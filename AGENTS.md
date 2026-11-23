# Agent instructions (standing rules — update when a session teaches a new one)

## Delivery: import, never paste
The user imports a notebook file into Kaggle; they never paste cells by hand.
An answer that says "copy/re-paste this cell" is the bug, not a workaround —
never send one.

`notebooks/sync_cells.py` owns every copy of a cell. Its `CELLS` list registers
each cell source (`training/train_lora_sft.py`, `notebooks/cells/*.py`) with the
notebook and cell id that must carry it:

- `notebooks/gemma-4-developer-agent-lora-sft.ipynb` — the training session (F/P/Q; DDP Cell D was retired to avoid repeat model-loading quota)
- `notebooks/gemma-4-developer-agent-khang-duong-adapter.ipynb` — the serving session (A/C/D/E/R), the file `docs/leaderboard_submission.md` tells the user to open

After ANY change to a cell source: `python notebooks/sync_cells.py --write`,
then a plain `python notebooks/sync_cells.py` pass, commit every file the write
touched (source, `notebooks/CELLS_TO_PASTE.md`, each notebook), and end the
reply with an explicit "import now: <notebook path>" line. A cell with no
notebook cell cannot be imported by anyone, so for a cell any session runs it
must not exist: on 2026-10-11 Cell R was fixed only in the paste doc, the
serving notebook kept the old cell, and the reply asked for a hand-paste.
Register the cell to its notebook first, then change it.

When the user hands a session's notebook back, it arrives with every cell's
`source` as one string (Kaggle's own form) instead of the list of lines this
repo writes, plus the run's outputs. Run `python notebooks/sync_cells.py
--write` and then a plain pass before committing: that normalises the
representation, keeps the outputs, and is how a run's evidence reaches the repo
in the form the checks read. The write path accepts both forms; it used to
refuse the string one. A return can also arrive with **every cell id freshly
assigned** by the editor, which no longer matches the `CELLS` registry: since
2026-10-12 `--write` adopts the cell whose whole source is already that source
file (renaming it to the registered id and keeping its outputs) instead of
appending a blank duplicate and orphaning the run's evidence. Check the write's
output for `adopted` lines, and diff the outputs against the raw return - a
normalisation that drops them is a failed delivery, not a tidy-up.

## The imported file is the artifact: LF, no BOM, committed

The user imports the working-tree `.ipynb`, not the git blob, so anything that
rewrites line endings on checkout swaps the artifact out from under the tests.
`core.autocrlf=true` on this Windows checkout made every notebook CRLF on disk
while the commits held LF; on 2026-10-11 the serving notebook went to Kaggle
that way and the import came back with a dead session and no inputs. Whether
CRLF caused that is unproven - that the imported bytes were not the tested
bytes is not. `.gitattributes` pins `*.ipynb text eol=lf`, `sync_cells.py`
writes LF JSON only, and `tests/test_notebook_import.py` proves the file on
disk equals the bytes staged to commit and that the serving notebook still
carries its four `metadata.kaggle.dataSources`. Never strip the inputs to
"fix" an import: that list is a decision, and a session that loses it starts
with nothing attached.

The **submission bundle** is bytes too. On 2026-11-23 the working-tree
`submission/prompts/system.md` read 6,943 B sha `2ce57bd5` while its blob and the
published dataset were the same text at 6,816 B `7aa9d164`: 127 CR bytes from the
checkout's line endings, which `git status` cannot see because autocrlf
normalises them away. A bundle staged from the working tree would ship a
different sha than the one that was tested, and Cell A would (rightly) refuse
it. `.gitattributes` pins `submission/prompts/*.md` to LF, and a staging tree is
written from git blobs as LF bytes, then checked with `wc -c` and `sha256sum`
before publish. Every script that reads or writes a notebook or log
passes `encoding='utf-8'` explicitly: on 2026-10-20 a rename script that
`open()`ed the notebook with the Windows default (cp1252) double-encoded
every non-ASCII output byte, and only a byte-compare against the raw return
caught it.

## The trainer is inline in Cell F; the standalone copy must match
`notebooks/cells/train_lora_sft.py` is Cell F's source verbatim. The notebook
runs that code and imports no trainer from `/kaggle/input`, so a trainer change
reaches training only after the cell source is edited, `python
notebooks/sync_cells.py --write` is run, and the notebook is committed. The
standalone `training/train_lora_sft.py` mirrors the cell for offline checks and
`tests/test_lora_preflight.py` executes both, so a one-sided edit fails there.
The SFT dataset still supplies `sft_train.jsonl`, the hold-out and the
manifest; republish it only when that data changes. The retired Cell D copied a
trainer from the attached dataset, and a published trainer copy is no longer
executed.

Two datasets, two sessions, never mixed up. `gemma4-devagent-sft-data` is
training input (the examples + hold-out + manifest) and goes in the
training notebook only; the scored session attaches the competition, the
wheelhouse, `gemma4-devagent-submission` and the Gemma model instance, and never
the SFT set. A pinned id is not the dataset's current version: the serving
notebook's `metadata.kaggle.dataSources` was captured on 2026-10-10, when the
newest submission version was 15 (the scored 820-tensor bundle), while the
trained adapter landed as version 16 — so an import that is not re-pointed
serves the old adapter and burns a submission with no error anywhere. The reverse trap appeared on 2026-11-02: the v29 return still carried
`21325104` even though that session mounted the v29 build (Cell A printed `1536`,
and the mounted `system.md`/`sampling.yaml` hashed to the publish), so a returned
notebook's pin is not evidence of what ran either - only the in-session Cell A
assert is. No endpoint
found so far exposes a dataset version id (`datasets/view` lists versions with
dates and notes but no ids; the by-number and by-id paths 404), so re-pointing is
a manual click in the session's Data panel. The returned notebook names the
version that was selected in its `metadata.kaggle.dataSources` - the 2026-11-03
v30 return carries `21642806` - but a selection is not proof of the mount: only
the in-session Cell A output is, which is why `tests/test_notebook_import.py`
pins the id and Cell A pins the contents. The fingerprint Cell R prints is what
proves which version arrived: 220 tensors / `r=8` / sha256 `b2e2f270...` is
version 16, 820 tensors / `r=16` is version 15.

## Verify a published dataset's bytes, not its sizes
Two CLI traps. Give `datasets version -p` a Windows path with **backslashes**:
the uploader's resumable-upload bookkeeping flattens only `os.path.sep`, so a
forward-slash path survives as nested directories under `%TEMP%/.kaggle/uploads`
that were never created, and every small file dies with `[Errno 2]` *after* the
adapter has uploaded (the version is still not created - the rebuild is atomic -
but each attempt re-uploads 39 MB). And a version that reports `Ready` is not
immediately downloadable: `404 ... DownloadDataset` for a few minutes is
expected, not a broken publish. Third trap (2026-10-20): without
`--dir-mode zip`, `datasets version -p <dir>` prints `Skipping folder:` per
subfolder mid-log yet still creates the version — grep the log for it. Fifth trap (2026-11-04): pointing `-p` at `submission/` uploads the
untracked local `submission/adapters/` as well - 43 MB, twice, `old/` included -
because gitignore does not stop the uploader. Publish from a staging directory
holding exactly the six shipped files (`agent.yaml`, `eval_config.yaml`,
`prompts/*`, `configs/*`, `sub_agents/*`, plus `dataset-metadata.json` for the
CLI to read), then prove it with `datasets files`: six files, no `adapters/`,
and `prompts/system.md` the size you just wrote.
Fourth data point the same day: `datasets download` 404ing for ~40 minutes
across three fresh versions while the SFT set downloads fine is dataset-side;
`datasets files` proving the tree is the fallback evidence, with the
in-session fingerprint as the backstop.

`kaggle` is not installed system-wide; a project-local copy lives at
`.freebuff/tools/kaggle-venv` (recreate with `D:/anaconda3/python.exe -m venv
.freebuff/tools/kaggle-venv`, then `.../Scripts/python.exe -m pip install
kaggle`). Not under `.freebuff/sandbox/`: `tests/test_cell_r.py` opens with
`shutil.rmtree(.freebuff/sandbox)`, so the suite deletes that directory every
time it runs — which is where the environment kept disappearing to. Auth is the `KAGGLE_API_TOKEN` environment variable.
`kaggle datasets files <owner>/<slug>` lists the latest version; download it
(`kaggle datasets download -p <dir> --unzip`) and sha256-compare against
`training/data/` - matching sizes are not proof, matching bytes are.

## Prove which code ran
Bump `SCRIPT_REVISION` on every trainer behavior change (printed at startup);
Cell D prints the copied script's size + sha256. The log must show a
dataset/notebook skew directly — never debug a log that can't prove its code.

## The prompt is captured from a trace, never reconstructed
`training/export_sft.py` reproduces what the harness sends. Until 2026-10-14 its
system turn, instructions block and layout framing were rebuilt from
HARNESS_README prose and a README description, and all three were wrong on
102/102 examples: the harness passes `submission/prompts/system.md` **verbatim**
(`{problem_description}` placeholder included — it does not substitute), section 5
is `## Instructions:` with different text, and the problem statement is printed
unmodified. The only thing that caught it was diffing the rebuilt prompt against
the `source: user` / `source: system` steps of a returned trace. So: any change to
the export template or the prompts gets diffed against the newest trace before it
is trusted, and the captured blocks carry their sha256 in the code and the
manifest (`4e17c536...` instructions, `a53c8e31...` system) so a later capture
that disagrees fails loudly — `export_sft.py` enforces both pins in
`check_captured_blocks()` before it reads a task, and the section-5 pin covers the
newline-joined block *with* its trailing newline (the `rstrip()` spelling hashes
differently), so an intentional prompt edit means re-capturing and updating the
pin, not deleting the check. `has_code_graph()` proving a graph exists locally is
not proof the harness mentions the code-graph tools: it mentioned them in 0 of the
10 captured prompts. A returned notebook's Output panel also carries
`eval_details_<tag>/` (per-task checkpoints) and `results/traces/*.json` (ATIF-v1.7,
the trajectories) — ask for both; `results/logs/*.log` came back 0 bytes, so a
capture path that depends on them captures nothing.

## A failed submission is not a spent submission
`kaggle competitions submission-limits <comp>` is the source of truth: a
"system error" submission costs no quota, a scored one costs a day, and only
one submission may be pending at a time. Kaggle scores a notebook by rerunning
the submitted *version* (it queues for an L4 and sits at "Notebook Running" for
hours), so the scored artifact is not the session's outputs and a re-run is not
a precondition for resubmitting - never spend a GPU session to "produce" the
zip again. `kaggle competitions submissions` shows only the status; the reason
is `errorDescription` on the SDK object. `kaggle kernels pull` strips notebook
outputs and nulls every `execution_count`, so it can never prove a submitted
version did not run. Host post on this class: discussion #747519; the swap
submission's own history: `docs/leaderboard_submission.md`.

## The hidden score is the only A/B; a local read is a floor
Two adapters - iteration 10's pruned 820-tensor rank-16 file and the trained
220-tensor rank-8 swap - both read `1/10`, trusted `1/7`, locally, resolving the
same single task, while the hidden score moved 0.10 -> 0.13 (~6 -> ~8 of ~60
visible tasks, ~0.017 per task). So a local A/B cannot resolve an adapter
change and must never gate a submission; the hidden delta is the measurement,
and a local number is a floor plus per-task failure descriptions. Before a
score lands, read the decision rule that was written down for it
([training_plan.md](docs/training_plan.md), "Decision rule for the result") and
report which band fired - at 0.13 that is "moved, by the smallest margin the
rule resolves", not a win of unknown size. Record every score with its
platform ref in [docs/score_history.md](docs/score_history.md) - one row per
submission: ref, arm, adapter, budget, thinking, prompt size, what changed - so
the next session compares against a table instead of a memory (`kaggle competitions submissions <comp>`, which also gives the
`publicScore`/status and, with `submission-limits`, whether the day's quota
was spent) - never a score from memory or a screenshot alone.

## The budget is the lever; the prose is not
Three prompt rewrites (iteration 6, v28, v29) were measured against the pinned
hold-out and none changed call composition, while the public record on the same
competition names the per-task budget as the difference between 0.08 and 0.24:
28 tool calls, ~5.5-8 minutes, thinking 4096, no adapter. Before editing
`prompts/system.md` again, price the change in calls and seconds. The call cap
must expire before the clock at the public calibration (28 x 8.68 s = 243 s of a
330 s task), 120 tasks x 5.5 min = 11.0 h must stay under the 12 h wall, and
`prompts/system.md` states the same numbers as `eval_config.yaml` - a prompt
that says 20 calls while the config allows 28 paces the agent to 20.
`tests/...` aside, `notebooks/cells/verify_prompts.py` pins both numbers and
Cell A fails loudly on a stale mount.
The call cap is *soft*: `rich_4070` ran 41
tool calls under a 28-call cap on 2026-11-03 and `fastapi_15023` ran 32, so the
cap never cuts a task short and no budget change can be justified by "the cap
fires before the clock". The clock is the only hard stop.

## Talk: every reply ends with numbered steps
The user wants step-by-step guidance, not just a status report. Every
substantive reply closes with what to do next as explicit numbered steps
(click/import/attach/run, in order), each naming the exact file, version, or
button. Never assume they know which version is latest or where to click.

## Verify before commit (all must pass, exit-status-checked)
`sync_cells.py` (a `--write` pass may exit 1 because it reports the drift it
just fixed, so the plain pass after it is the one that must be exit 0),
`py_compile` on touched files, `tests/test_lora_preflight.py`,
`tests/test_truncation.py`, `tests/test_declared_model_fallback.py`,
`tests/test_cell_r.py real`, and - after `git add`, because it compares the
disk file with the staged blob - `tests/test_notebook_import.py`.
No torch/GPU here: torch-level proof comes from the Kaggle ladder log. Commit only relevant files; leave unrelated
untracked or ignored paths (`submission/adapters/**/*.safetensors`, `.freebuff/`, …) alone.

## Freebuff is personal: nothing under `.freebuff/` is tracked
The standing suite lives in `tests/`. `.freebuff/` is one person's local tooling -
the test sandbox, the kaggle venv, run returns - and a teammate's clone never
needs it: never `git add` a path under `.freebuff/`, and if something there has
to be shared, move it to a normally named path first.

## Quota: a submission needs a version number and a ledger check
Submissions are 1/day. `Lifetime submissions: 16` in
`kaggle competitions submission-limits` is the **count used, not the cap** -
the SDK object also carries `limitedByTotal` (false on 2026-11-19) and
`numAllowedNow` (1), which say whether a submission can go out. Do not read the
count as exhaustion again: the 2026-11-18 session briefly did, after sixteen
scored rows, while the API was still allowing one. Before telling the user to
submit anything, name the **Kaggle version number** and check it against the
ledger in `docs/score_history.md` (version -> artifact -> ref -> score). On 2026-11-16 a
"reproduction check" sent version 48 again - an artifact already scored 0.17 as
row 7 - so it could not produce new information and cost a lifetime submission.
Submitting an already-scored bundle measures noise; measure that locally and
free. If the version number is unknown because Kaggle's API refuses per-version
pulls, ask for it or read it off the Versions tab *before* spending the
submission, and record the number in the ledger the moment the ref arrives.
