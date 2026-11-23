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
  4. a notebook lost its `metadata.kaggle.dataSources` - the inputs the session
     must attach. That list is a decision, never a cleanup: a session imported
     without it starts with nothing attached, and an unresolved version id in it
     costs the whole list, not the one entry (2026-11-07: `datasetVersion
     21257148` was in no return after 2026-11-01 and every import came back with
     an empty Input panel).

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
TRAINING = Path('notebooks/gemma-4-developer-agent-lora-sft.ipynb')
# Kaggle records the exact dataset source selected in the returned notebook;
# compare against the captured completed run rather than a stale local pin.
EXPECTED_SOURCES = [
    {'sourceType': 'competition', 'sourceId': 149921},
    {'sourceType': 'datasetVersion', 'sourceId': 20645374},
    # Submission dataset gets a new version after the bundle is refreshed; Kaggle's
    # source id here is version-specific and must match that published version.
    # 22603223 is the 2026-11-22 v42 base bundle: the v42 run's Cell A printed
    # `system.md: 6816 B sha256 7aa9d164` and `max_tool_calls 28`, and Cell R
    # printed `arm: base | no adapters/, no adapter line` - which is what makes
    # the pin a selection rather than proof. v43 (2026-11-23, 8,444 B 6736d4cd)
    # is published; this pin moves only when a v43 run returns with its id.
    # 22520947 was the 2026-11-20 v41
    # base bundle (8444 B 9d6032f9, 28 calls), 22431496 the 2026-11-19
    # v40 base bundle (8460 B fd2d35e0, 34 calls), 22340752 the 2026-11-17
    # loop-v2 adapter bundle, 22192565 the loop-v1 adapter, 21982647 the v32
    # base, 21695033 the v31 base.
    {'sourceType': 'datasetVersion', 'sourceId': 22603223},
    {'sourceType': 'modelInstanceVersion', 'sourceId': 897258},
]


# The training session's five inputs, from the 2026-11-14 loop-v1 return - the
# file that session handed back, whose Cell F printed
# `/kaggle/input/.../gemma4-devagent-sft-data/sft_train.jsonl -> 525 examples`.
# That line is the evidence for the re-point: 525 is the loop corpus, so
# 22140737 is the v8 version published that morning, not the old 21293082 (181
# rows). The submission bundle moved with it to 22145827. A stale version id is
# the one thing in the file that can make Kaggle hand back a notebook with an
# empty Input panel, and it did, every import.
EXPECTED_TRAINING_SOURCES = [
    {'sourceType': 'competition', 'sourceId': 149921},
    {'sourceType': 'datasetVersion', 'sourceId': 18130090},   # 4-bit base model
    {'sourceType': 'datasetVersion', 'sourceId': 22140737},   # sft_train.jsonl (loop-v1, 525)
    {'sourceType': 'datasetVersion', 'sourceId': 22145827},   # submission bundle
    {'sourceType': 'kernelVersion', 'sourceId': 355860314},   # wheelhouse
]

EXPECTATIONS = {SERVING: EXPECTED_SOURCES, TRAINING: EXPECTED_TRAINING_SOURCES}
IMPORTABLE = {'competition', 'datasetVersion', 'kernelVersion', 'modelInstanceVersion'}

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
    expected = EXPECTATIONS.get(path)
    if expected is not None:
        check(f'{path.name}: carries metadata.kaggle', bool(kaggle))
        if kaggle:
            sources = kaggle.get('dataSources') or []
            check(f'{path.name}: the attached inputs are the recorded ones',
                  sources == expected, json.dumps(sources))
            check(f'{path.name}: every source is one Kaggle can import',
                  all(isinstance(s.get('sourceId'), int)
                      and s.get('sourceType') in IMPORTABLE for s in sources)
                  and len({s.get('sourceId') for s in sources}) == len(sources))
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
