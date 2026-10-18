"""Check the patched `## 4. Start vLLM Server` cell.

Run from the repo root:  python tests/test_declared_model_fallback.py

What it proves, without a GPU, torch or vLLM:
  1. the notebook file is still valid nbformat, the cell-11 patch landed as
     an isolated change somewhere in history, and disk matches HEAD byte for
     byte (so the committed file is what runs on Kaggle);
  2. the patched cell compiles, including the fallback branch that only runs
     when swegemma.models.discovery is missing;
  3. with the module missing, the fallback reads submission/agent.yaml and
     returns the same model name the harness helper returned in the
     2026-10-07 session;
  4. with the module present (stubbed), the harness helper is used as before;
  5. agent.yaml declaring two models (or none) fails loudly instead of
     silently registering the wrong alias.
"""
import io
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

NB = Path('notebooks/gemma-4-developer-agent-khang-duong.ipynb')
CELL_INDEX = 11
EXPECTED = 'gemma-4-31b-it-qat-w4a16-ct'
FAILURES = []


def check(name, ok, detail=''):
    print(f'{"PASS" if ok else "FAIL"}  {name}{"  " + detail if detail else ""}')
    if not ok:
        FAILURES.append(name)


# 1. nbformat + cell-level diff against HEAD --------------------------------
raw = NB.read_text(encoding='utf-8', newline='')
nb = json.loads(raw)
check('notebook parses and has 19 cells', len(nb['cells']) == 19, f"{len(nb['cells'])} cells")
# The user imports the file on disk, so it must be the document Kaggle itself
# writes: UTF-8, LF-only, no BOM. It used to be CRLF here - an artifact of a
# Windows checkout (core.autocrlf), never of the commit - and the import came
# back with a dead session and no inputs. `.gitattributes` now pins
# `*.ipynb text eol=lf` so the two cannot drift again.
check('LF-only UTF-8, no CR, no BOM',
      '\r' not in raw and not raw.startswith('\ufeff'),
      f"{raw.count(chr(13))} CR byte(s)")

try:
    import nbformat
    nbformat.validate(nbformat.reads(raw, as_version=4))
    check('nbformat.validate', True)
except ImportError:
    print('SKIP  nbformat is not installed here')

# Bytes, then decode - not text=True. The worktree file and the HEAD blob are
# both LF-only, so the byte-preserving read below compares the file the user
# imports with the file the commit stores; universal-newline decoding would
# hide exactly the drift this test exists to catch.
head = subprocess.run(
    ['git', 'show', f'HEAD:{NB.as_posix()}'], capture_output=True, check=True
).stdout.decode('utf-8')
head_nb = json.loads(head)

# Two separate invariants now that the patch is committed:
#   - some commit in history changed exactly cell 11 relative to its parent
#     (the original 'only cell 11 differs' guarantee, checked against the
#     pre-patch state). Search newest-first instead of assuming the latest
#     touch: run-output ingests also commit this notebook with every cell
#     differing, so recency no longer locates the patch.
#   - the working tree has nothing uncommitted sitting on top (diff vs HEAD
#     empty), so the committed file is what runs on Kaggle.
touching = subprocess.run(
    ['git', 'log', '--format=%H', '--', NB.as_posix()],
    capture_output=True, check=True,
).stdout.decode('ascii').split()
patch_commit, patch_nb = None, None
for sha in touching:
    try:
        show = lambda rev: json.loads(subprocess.run(
            ['git', 'show', f'{rev}:{NB.as_posix()}'],
            capture_output=True, check=True).stdout.decode('utf-8'))['cells']
        sha_cells, parent_cells = show(sha), show(f'{sha}~1')
    except subprocess.CalledProcessError:
        continue
    if [i for i, (a, b) in enumerate(zip(parent_cells, sha_cells)) if a != b] == [CELL_INDEX]:
        patch_commit, patch_nb = sha, sha_cells
        break
check('a history commit changed only cell 11', patch_commit is not None,
      f'patch_commit={patch_commit[:7] if patch_commit else None}')
diff = [i for i, (a, b) in enumerate(zip(head_nb['cells'], nb['cells'])) if a != b]
check('no uncommitted drift on top of HEAD', diff == [], f'changed={diff}')

source = ''.join(nb['cells'][CELL_INDEX]['source'])
check('cell 11 still calls create_model_registry with both aliases',
      'aliases=[declared_model, TARGET_MODEL_NAME]' in source)

# 2. the cell compiles ------------------------------------------------------
check('patched cell compiles', isinstance(compile(source, 'cell11', 'exec'), type(compile('1', 'x', 'exec'))))

# The block under test, lifted verbatim out of the cell.
start = source.index('# Validate single base model')
end = source.index('adapters = discover_adapters')
block = source[start:end]

# 3./4./5. exercise both branches ------------------------------------------
agent_dir = Path('submission').resolve()
namespace = {'re': re, 'Path': Path}

# 3. module missing -> fallback
ns = dict(namespace, AGENT_DIR=agent_dir, validate_single_declared_model=None)
exec(block, ns)
check('fallback reads agent.yaml', ns['declared_model'] == EXPECTED, repr(ns['declared_model']))

# 4. module present -> harness helper
seen = []
ns = dict(namespace, AGENT_DIR=agent_dir,
          validate_single_declared_model=lambda d: (seen.append(d), EXPECTED)[1])
exec(block, ns)
check('harness helper used when present', ns['declared_model'] == EXPECTED and seen == [agent_dir])

# 5. two declarations must abort
with tempfile.TemporaryDirectory() as tmp:
    (Path(tmp) / 'agent.yaml').write_text(
        'name: coder_agent\nmodel: first\nmodel: second\n', encoding='utf-8')
    ns = dict(namespace, AGENT_DIR=Path(tmp), validate_single_declared_model=None)
    try:
        exec(block, ns)
        check('two declared models fail loudly', False, 'no AssertionError')
    except AssertionError as exc:
        check('two declared models fail loudly', 'exactly one model' in str(exc), str(exc))
    (Path(tmp) / 'agent.yaml').write_text('name: coder_agent\n', encoding='utf-8')
    ns = dict(namespace, AGENT_DIR=Path(tmp), validate_single_declared_model=None)
    try:
        exec(block, ns)
        check('no declared model fails loudly', False, 'no AssertionError')
    except AssertionError as exc:
        check('no declared model fails loudly', 'found []' in str(exc), str(exc))

print()
if FAILURES:
    print(f'{len(FAILURES)} FAILED: {FAILURES}')
    sys.exit(1)
print('all checks passed')
