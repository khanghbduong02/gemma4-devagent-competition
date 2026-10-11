# Agent instructions (standing rules — update when a session teaches a new one)

## Delivery: import, never paste
The user imports a notebook file into Kaggle; they never paste cells by hand.
An answer that says "copy/re-paste this cell" is the bug, not a workaround —
never send one.

`notebooks/sync_cells.py` owns every copy of a cell. Its `CELLS` list registers
each cell source (`training/train_lora_sft.py`, `notebooks/cells/*.py`) with the
notebook and cell id that must carry it:

- `notebooks/gemma-4-developer-agent-lora-sft.ipynb` — the training session (D/F/P/Q)
- `notebooks/gemma-4-developer-agent-khang-duong-adapter.ipynb` — the serving session (A/C/D/E/R), the file `docs/leaderboard_submission.md` tells the user to open

After ANY change to a cell source: `python notebooks/sync_cells.py --write`,
then a plain `python notebooks/sync_cells.py` pass, commit every file the write
touched (source, `notebooks/CELLS_TO_PASTE.md`, each notebook), and end the
reply with an explicit "import now: <notebook path>" line. A cell with no
notebook cell cannot be imported by anyone, so for a cell any session runs it
must not exist: on 2026-10-11 Cell R was fixed only in the paste doc, the
serving notebook kept the old cell, and the reply asked for a hand-paste.
Register the cell to its notebook first, then change it.

## The trainer ships via the dataset, not the notebook
Cell D copies `train_lora_sft.py` from the attached SFT dataset
(`/kaggle/input/.../gemma4-devagent-sft-data/training/`), so a notebook-only
update never reaches training. After committing a trainer fix: refresh the
(gitignored) payload copy at `training/data/training/train_lora_sft.py`,
publish a new dataset version (`kaggle datasets version -p training/data
--dir-mode zip`, subfolder needs zip mode), confirm status `ready` and the new
file size, and tell the user to attach the latest version — Kaggle pins
dataset versions, and a stale re-run burns a whole session silently.

## Prove which code ran
Bump `SCRIPT_REVISION` on every trainer behavior change (printed at startup);
Cell D prints the copied script's size + sha256. The log must show a
dataset/notebook skew directly — never debug a log that can't prove its code.

## Talk: every reply ends with numbered steps
The user wants step-by-step guidance, not just a status report. Every
substantive reply closes with what to do next as explicit numbered steps
(click/import/attach/run, in order), each naming the exact file, version, or
button. Never assume they know which version is latest or where to click.

## Verify before commit (all must pass, exit-status-checked)
`sync_cells.py` (a `--write` pass may exit 1 because it reports the drift it
just fixed, so the plain pass after it is the one that must be exit 0),
`py_compile` on touched files, `.freebuff/test_lora_preflight.py`,
`.freebuff/test_truncation.py`, `.freebuff/test_declared_model_fallback.py`,
`.freebuff/test_cell_r.py real`. No torch/GPU here: torch-level proof comes
from the Kaggle ladder log. Commit only relevant files; leave unrelated
untracked paths (`submission/adapters/`, `.freebuff/sandbox/`, …) alone.
