"""Every notebook in `notebooks/` has to be importable as the file on disk.

Run from the repo root:  python tests/test_notebook_import.py

The user does not paste cells; they import a file into Kaggle. So the working
tree file is the artifact, and this checks the four ways it can stop being one:

  1. the file carries CR bytes or a BOM - Kaggle's own exports carry neither
     (see `*-arm-a.ipynb`, zero CR, zero stray bytes), and on 2026-10-11 the
     serving notebook was CRLF in the worktree while its blob was LF: the
     import came back with a dead session and no inputs;
  2. the worktree bytes differ from the bytes staged for commit - the reviewed
     artifact and the imported one have to be the same document;
  3. the file is not valid nbformat 4.5, or its cell ids are missing/duplicated,
     which is how an editor round-trip corrupts a notebook;
  4. the serving notebook lost its `metadata.kaggle.dataSources` - the four
     inputs the session must attach. That list is a decision, never a cleanup:
     a session imported without it starts with nothing attached.

Run it after `git add` and before commit: a modified-but-not-staged notebook
fails here on purpose, exactly like `sync_cells.py` fails on a stale cell.
"""
import json
import subprocess
import sys
from pathlib import Path

NOTEBOOKS_DIR = Path('notebooks')

# The session settings the SERVING notebook must carry: the competition, the
# wheelhouse dataset, the submission bundle and the Gemma model instance, on an
# L4, with internet off. Never strip this list to "fix" an import - the four
# inputs are a decision, and a session imported without them starts with nothing
# attached.
SERVING = Path('notebooks/gemma-4-developer-agent-khang-duong-adapter.ipynb')
# The submission pin is the entry that moves, by hand, in the session's Data
# panel: no endpoint exposes a dataset version id (`datasets/view` lists versions
# with dates and notes but no ids), so re-pointing cannot be done from the repo.
# It was 20529783 - version 15, the 820-tensor rank-16 adapter that scored 0.10 -
# until the adapter swap, then 20612894 (versions 16/17, 220 tensors / sha256
# `b2e2f270...`, the trained rank-8 file that scored 0.13), and is now 20848178:
# the return that came back with this id served 220 tensors / sha256
# `1261e329...`, the iter12-retrained rank-8 file that submission dataset v19
# carries (Cell R's fingerprint in that run's own outputs proves it). 20507977
# was the wheelhouse from the archived 2026-10-10 return through the 0.13 swap;
# the same v19 return carries 20645374 in that position with the metric/...
# wheelhouse mount present in its outputs, so the wheelhouse moved upstream too.
# The value asserted here is the pin a scoring session was last observed to run
# with, so a silent change to it fails this check instead of a submission.
EXPECTED_SOURCES = [
    {'sourceType': 'competition', 'sourceId': 149921},
    {'sourceType': 'datasetVersion', 'sourceId': 20645374},
    {'sourceType': 'datasetVersion', 'sourceId': 20848178},
    {'sourceType': 'modelInstanceVersion', 'sourceId': 897258},
]

CR = b'\r'
BOM = b'\xef\xbb\xbf'
LF = b'\n'

FAILURES = []


def check(name, ok, detail=''):
    print(f'{"PASS" if ok else "FAIL"}  {name}{"  " + detail if detail else ""}')
    if not ok:
        FAILURES.append(name)


def git(*args, binary=False):
    out = subprocess.run(['git', *args], capture_output=True, check=True).stdout
    return out if binary else out.decode('utf-8')


tracked = set(git('ls-files', NOTEBOOKS_DIR.as_posix()).split())
paths = sorted(NOTEBOOKS_DIR.glob('*.ipynb'))
check('there is at least one notebook to hand over', bool(paths), f'{len(paths)} files')

for path in paths:
    rel = path.as_posix()
    raw = path.read_bytes()
    print(f'\n{path.name}  {len(raw):,} bytes')
    check(f'{path.name}: tracked in git', rel in tracked)

    if rel in tracked:
        staged = git('show', f':{rel}', binary=True)
        head = git('show', f'HEAD:{rel}', binary=True)
        check(f'{path.name}: the file on disk == the bytes staged to commit',
              raw == staged,
              'identical' if raw == staged else f'{len(raw):,} vs {len(staged):,} bytes')
        if staged != head:
            print(f'NOTE  {path.name}: staged change not committed yet '
                  '(commit it before handing the file over)')

    check(f'{path.name}: no BOM', not raw.startswith(BOM))
    cr = raw.count(CR)
    check(f'{path.name}: LF-only, no CR byte', cr == 0, f'{cr} CR byte(s)')

    try:
        nb = json.loads(raw.decode('utf-8'))
        check(f'{path.name}: parses as UTF-8 JSON', True)
    except (ValueError, UnicodeDecodeError) as exc:
        check(f'{path.name}: parses as UTF-8 JSON', False, f'{type(exc).__name__}: {exc}')
        continue

    check(f'{path.name}: nbformat 4.5',
          nb.get('nbformat') == 4 and nb.get('nbformat_minor') == 5,
          f"{nb.get('nbformat')}.{nb.get('nbformat_minor')}")
    ids = [c.get('id') for c in nb.get('cells', [])]
    check(f'{path.name}: every cell has a unique id',
          bool(ids) and all(ids) and len(set(ids)) == len(ids),
          f'{len(ids)} cells, {len(set(ids))} ids')
    outputs = sum(len(c.get('outputs') or []) for c in nb.get('cells', []))
    print(f'      cells={len(ids)} outputs={outputs} lines={raw.count(LF)}')

    kaggle = (nb.get('metadata') or {}).get('kaggle')
    if path == SERVING:
        check(f'{path.name}: carries metadata.kaggle', bool(kaggle))
        if kaggle:
            check(f'{path.name}: the four attached inputs are unchanged',
                  kaggle.get('dataSources') == EXPECTED_SOURCES,
                  json.dumps(kaggle.get('dataSources')))
            check(f"{path.name}: accelerator nvidiaL4, internet off",
                  kaggle.get('accelerator') == 'nvidiaL4'
                  and kaggle.get('isInternetEnabled') is False,
                  f"{kaggle.get('accelerator')} internet={kaggle.get('isInternetEnabled')}")
    elif kaggle:
        print(f'      metadata.kaggle present '
              f'({len(kaggle.get("dataSources") or [])} dataSources, '
              f'not the session this file runs)')

print()
if FAILURES:
    print(f'{len(FAILURES)} FAILED: {FAILURES}')
    sys.exit(1)
print('every notebook is importable as the file it is committed as')
