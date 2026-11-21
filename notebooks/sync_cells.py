#!/usr/bin/env python3
"""Keep every copy of a Kaggle cell byte-identical to its source file.

Each cell exists in three places and they drift silently:

    notebooks/cells/<name>.py                  the source of truth, CRLF
    notebooks/CELLS_TO_PASTE.md                the ```python block under its heading
    the notebook whose file and cell id are listed below

There are two notebooks, because there are two kinds of session:

    notebooks/gemma-4-developer-agent-lora-sft.ipynb              training (F/P/Q)
    notebooks/gemma-4-developer-agent-khang-duong-adapter.ipynb   serving (A/C/D/E/R)

The serving notebook became a target on 2026-10-11, after Cell R was fixed in
the paste doc but nowhere importable: this tool knew one notebook, so the fix
could not reach the notebook the user actually opens, and the reply had to ask
for a hand-paste - the exact workflow this project forbids. A cell with no
notebook cell of its own is invisible to an import; only a cell no session run
depends on (Cell B, the optional deployment-cost measurement) may stay that way.

    python notebooks/sync_cells.py            # verify (exit 1 on any drift)
    python notebooks/sync_cells.py --write    # rewrite the doc + notebooks from the sources

`--write` also regenerates the derived cell below. Never hand-edit that one.

A notebook is written as `json.dumps(nb, indent=1, sort_keys=False,
ensure_ascii=False)` in UTF-8 with LF endings and a final newline, which is the
only serialisation that reproduces the file byte for byte (checked on every
run), so a hand-edited notebook is reported instead of silently rewritten.

LF is not cosmetic. The user imports the working-tree file into Kaggle, so a
notebook that leaves here with CRLF is a different artifact from the one the
checks read; on 2026-10-11 the serving notebook was written CRLF and the import
came back with a dead session and no inputs. Kaggle's own downloads
(`*-arm-a.ipynb`, `*-arm-b.ipynb`) carry no CR at all, and `.gitattributes`
pins `*.ipynb text eol=lf` so a Windows checkout cannot reintroduce them.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CELLS_DIR = ROOT / 'notebooks' / 'cells'
PASTE_DOC = ROOT / 'notebooks' / 'CELLS_TO_PASTE.md'
TRAINING = ROOT / 'notebooks' / 'gemma-4-developer-agent-lora-sft.ipynb'
SERVING = ROOT / 'notebooks' / 'gemma-4-developer-agent-khang-duong-adapter.ipynb'
NOTEBOOKS = (TRAINING, SERVING)
RETIRED_CELLS = {
    TRAINING: {
        'lora-sft-cell-d': "# Retired: the four-process run spent about 3h20 loading the same base model\n# for roughly 9 minutes of training. Do not run; use Cell F once instead.\n",
        'lora-sft-cell-p': "# Retired diagnostic: this Unsloth-only probe ran extra model forwards.\n# Cell F now uses the single transformers + peft loader; do not run this cell.\n",
    },
}

# heading is the exact paste-doc heading line; notebook + cell_id are where the
# cell has to appear for an import to carry it (None only for a cell no session
# runs); after is the cell a cell added by --write follows.
CELLS = [
    {'file': CELLS_DIR / 'train_lora_sft.py',
     'heading': '## Cell F - Train the LoRA adapter (stage 1 SFT)',
     'notebook': TRAINING, 'cell_id': 'lora-sft-cell-f'},
    {'file': CELLS_DIR / 'check_adapter.py',
     'heading': '## Cell Q - Check an adapter you already trained',
     'notebook': TRAINING, 'cell_id': 'lora-sft-cell-q'},
    {'file': CELLS_DIR / 'bundle_setup.py',
     'heading': '## Cell R - Set up the working bundle, then set the arm',
     'notebook': SERVING, 'cell_id': '8ee5c828'},
    {'file': CELLS_DIR / 'verify_prompts.py',
     'heading': '## Cell A - Verify the submission bundle and harness versions',
     'notebook': SERVING, 'cell_id': '188c00ba'},
    {'file': CELLS_DIR / 'start_vllm.py',
     'heading': '## Cell S - Start vLLM with the arm the bundle actually holds',
     'notebook': SERVING, 'cell_id': '41440d7b'},
    {'file': CELLS_DIR / 'preserve_old_results.py',
     'heading': '## Cell C - Preserve previous results',
     'notebook': SERVING, 'cell_id': 'c6b8d4ee'},
    {'file': CELLS_DIR / 'eval_phase1.py',
     'heading': '## Cell D - Eval cell - the one that actually runs the agent',
     'notebook': SERVING, 'cell_id': '2736ffb0'},
    # W5's data collection: k rollouts per task plus the per-token log-probs.
    # A separate cell, not an option inside Cell D: Cell D is the scored path and
    # is imported for submissions, while this one only ever feeds training.
    {'file': CELLS_DIR / 'collect_rollouts.py',
     'heading': '## Cell K - Collect k rollouts per task, with log-probs',
     'notebook': SERVING, 'cell_id': 'grpo-cell-k', 'after': '2736ffb0'},
    {'file': CELLS_DIR / 'diagnose_traces.py',
     'heading': '## Cell E - Diagnostics cell',
     'notebook': SERVING, 'cell_id': '17df7418'},
]

# The one cell that is not hand-written: it is Cell F's checker, verbatim, plus
# its own main block. Generated so the two can never disagree.
DERIVED = CELLS_DIR / 'check_adapter.py'
DERIVED_FROM = CELLS_DIR / 'train_lora_sft.py'
DERIVED_START = '# safetensors dtype -> bytes per value'
DERIVED_END = '\n\n\n# ---------------------------------------------------------------------------\n# sequences'
DERIVED_HEADER = '''\
# Cell Q - verify an adapter that already exists: no training, no GPU, seconds.
#
# Use it on the adapter a training session produced, once it is somewhere you
# can point at: /kaggle/working/lora_out/final_adapter in the session that
# trained it, an attached dataset after Save Version, or adapters/<slot>/ inside
# a packaged submission. Paste this cell into ANY notebook session (CPU only is
# fine - it never touches torch) and it prints a verdict per file.
#
# Why it exists: the first LoRA run ended with a check that printed
# "(not checked)" for all 616 lora_B tensors, because it only looked at their
# dtype. Dtype cannot tell a trained adapter from an untrained one - peft
# initialises every lora_B to zeros and both are stored as F32 - so it proved
# nothing. This reads the values.
#
# What it is looking for: a lora_B that is still exactly zero to every bit
# received no gradient, so shipping it changes nothing. Only the language tower
# decides that. The vision tower is expected to be all zero (the SFT data is
# text-only) and is reported separately. REAL means the language tower moves;
# NO-OP means nothing would change; PARTIAL means some modules were missed;
# DIVERGED means a lora_B holds inf/nan.
#
# This file is GENERATED from notebooks/cells/train_lora_sft.py by
# notebooks/sync_cells.py: the checker below is the same code Cell F runs at
# [6/6]. Edit Cell F and re-run that tool; never edit this file.
import array
import hashlib
import json
import math
import os
import struct
import sys
from pathlib import Path

'''

DERIVED_MAIN = '''

# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------
# Set this to a directory or a file to check exactly that; leave it empty to
# look under every attached dataset and under /kaggle/working. It is the knob to
# reach for when the search finds nothing (the adapter may be somewhere else) or
# finds files you are not interested in.
PATHS = []
SEARCH_ROOTS = [Path('/kaggle/input'), Path('/kaggle/working')]

ADAPTER_FILE = 'adapter_model.safetensors'


def find(root):
    """Walk `root` once: every adapter file under it, plus up to ten other
    .safetensors, for the 'where is it then?' message when the adapter is not
    here (the base model's shards are what usually turn up)."""
    adapters, others = [], []
    for dirpath, _, filenames in os.walk(root):
        for name in filenames:
            if name == ADAPTER_FILE:
                adapters.append(Path(dirpath) / name)
            elif name.endswith('.safetensors') and len(others) < 10:
                others.append(Path(dirpath) / name)
    return sorted(adapters), sorted(others)


if __name__ == '__main__':
    # ipykernel's own argv is not all noise: it is
    # ['ipykernel_launcher.py', '-f', '/root/.local/share/jupyter/runtime/
    #  kernel-<uuid>.json'], and that connection file DOES exist. So a bare
    # exists() check adopts it as a candidate - and because that makes `named`
    # non-empty, it also stops the search below from ever running. Only
    # directories and .safetensors count.
    named = [Path(a) for a in sys.argv[1:]
             if Path(a).exists() and (Path(a).is_dir() or Path(a).suffix == '.safetensors')]
    named += [Path(p) for p in PATHS]

    found, nearby = [], []
    for target in named:
        if target.is_dir():
            hits, others = find(target)
            found += hits
            nearby += others
        else:
            found.append(target)
    if not named:
        for root in SEARCH_ROOTS:
            if root.is_dir():
                hits, others = find(root)
                found += hits
                nearby += others
    found = [f for f in dict.fromkeys(found) if f.is_file()]

    print('== Cell Q: is this adapter real? ==')
    for gone in [str(p) for p in PATHS if not Path(p).exists()]:
        print(f'  warning: this PATHS entry does not exist here: {gone}')

    if not found:
        print('  no adapter_model.safetensors under',
              [str(t) for t in named] or [str(r) for r in SEARCH_ROOTS])
        if nearby:
            print(f'  {_plural(len(nearby), "other .safetensors file")} did turn up, so'
                  ' the mount is readable:')
            for path in nearby:
                print(f'    {path}')
            print('  if one of those is the adapter, point PATHS at its folder.')
        else:
            print('  no .safetensors there at all, so the adapter is not attached to'
                  ' this session.')
        print('  to name it explicitly, e.g. in the session that trained it:')
        print("    PATHS = ['/kaggle/working/lora_out/final_adapter']")

    verdicts = []
    for path in found:
        print()
        verdicts.append(print_adapter_report(path))
        config = path.parent / 'adapter_config.json'
        if config.exists():
            conf = json.loads(config.read_text(encoding='utf-8'))
            print(f'    adapter_config.json: r={conf.get("r")}'
                  f' alpha={conf.get("lora_alpha")}'
                  f' dropout={conf.get("lora_dropout")}'
                  f' base={conf.get("base_model_name_or_path")}')
            targets = conf.get('target_modules')
            if isinstance(targets, list) and len(targets) > 2 and all(len(t) == 1 for t in targets):
                targets = ''.join(targets)      # a string that arrived as its characters
            if isinstance(targets, str):
                # peft accepts a regex here, so this is not always a list - the
                # trained adapter's is an 842 character pattern. sorted() on a
                # string "sorts" its characters one at a time, which is what
                # this printed the first time it met one.
                head = targets if len(targets) <= 120 else targets[:117] + '...'
                print(f'    target_modules: a {len(targets):,} character pattern'
                      ' (a regex, not a list)')
                print(f'      {head}')
            elif targets:
                print(f'    target_modules ({len(targets)}): {sorted(targets)}')
    print()
    if not verdicts:
        print('  nothing was checked, so this run says nothing about the adapter.')
    elif any(v == 'REAL' for v in verdicts):
        print('  => at least one file above is a real update.')
        print('     Next: the behavioural proof is an A/B against the base on the')
        print('     hold-out tasks in a fresh vLLM session - the numbers here only')
        print('     prove the adapter is not a no-op.')
    elif all(v == 'UNREADABLE' for v in verdicts):
        print('  => none of the files above could be read as an adapter, so nothing')
        print('     was actually checked - point PATHS at the adapter file.')
    else:
        print('  => NONE of the files above is a usable update. Do not ship them;')
        print('     re-run Cell F and read its [6/6] block.')
'''


def read(path: Path) -> str:
    return path.read_text(encoding='utf-8', newline='')      # newline='' keeps the CRLFs


def write(path: Path, text: str) -> None:
    path.write_text(text, encoding='utf-8', newline='')


def source_text(cell: dict) -> str:
    """A cell's `source` as one string.

    nbformat allows both a list of lines and a single string; Kaggle's own
    exports use the string and this tool writes the list, and every reader here
    wants the same text either way.
    """
    src = cell.get('source') or ''
    return src if isinstance(src, str) else ''.join(src)


def nb_dumps(nb: dict) -> bytes:
    """The notebook as Kaggle sees it: UTF-8, LF only, one final newline."""
    return (json.dumps(nb, indent=1, sort_keys=False, ensure_ascii=False)
            + '\n').encode('utf-8')


def fence_body(doc: str, heading: str) -> tuple[str, int, int]:
    """(the code block under `heading`, its start, its end-exclusive index).

    Anchored on `\\r\\n```python\\r\\n` so an indented fence inside a cell's own
    header comment cannot be mistaken for the block.
    """
    head = doc.index('\r\n' + heading + '\r\n')
    open_marker = '\r\n```python\r\n'
    start = doc.index(open_marker, head) + len(open_marker)
    stop = doc.find('\r\n## ', head + len(heading))
    if doc.count(open_marker, head, len(doc) if stop == -1 else stop) != 1:
        raise AssertionError(f'{heading!r} does not have exactly one ```python block')
    end = doc.index('\r\n```\r\n', start) + len('\r\n')
    return doc[start:end], start, end


def derive() -> str:
    text = read(DERIVED_FROM).replace('\r\n', '\n')
    start = text.index(DERIVED_START)
    end = text.index(DERIVED_END, start)
    return (DERIVED_HEADER + text[start:end] + DERIVED_MAIN).replace('\n', '\r\n')


def build(check_only: bool) -> list[str]:
    problems: list[str] = []

    def note(ok: bool, message: str) -> None:
        print(f'  {"ok  " if ok else "FAIL"} {message}')
        if not ok:
            problems.append(message)

    # One load per notebook; every write happens at the end, so a failure
    # halfway through leaves nothing half-written.
    books: dict[Path, dict] = {}
    by_id: dict[Path, dict] = {}
    for path in NOTEBOOKS:
        raw = path.read_bytes()
        nb = json.loads(raw.decode('utf-8'))
        note(nb_dumps(nb) == raw, f'{path.name} round-trips byte for byte')
        # The user imports this file; a CR anywhere means Kaggle is handed a
        # document no other tool wrote, and the blob/diff checks above no
        # longer describe what was tested.
        note(b'\r' not in raw and not raw.startswith(b'\xef\xbb\xbf'),
             f'{path.name} is LF-only UTF-8, no BOM (importable as saved)')
        note(nb['nbformat'] == 4 and nb['nbformat_minor'] == 5,
             f"{path.name}: nbformat {nb['nbformat']}.{nb['nbformat_minor']}")
        books[path] = nb
        by_id[path] = {c.get('id'): c for c in nb['cells']}
    doc = read(PASTE_DOC)
    note(doc.count('\r\n') == doc.count('\n') and '\r' not in doc.replace('\r\n', ''), 'paste doc is all-CRLF')

    if not check_only:
        for book, retired in RETIRED_CELLS.items():
            for cell in books[book]['cells']:
                replacement = retired.get(cell.get('id'))
                if replacement is not None and cell.get('cell_type') == 'code':
                    cell['source'] = replacement.splitlines(keepends=True)
                    if replacement.endswith('\n'):
                        cell['source'].append('')
                    note(True, f'{book.name}: retired executable cell {cell["id"]}; '
                              f'{len(cell.get("outputs") or [])} output(s) kept')

    derived = derive()
    if not check_only:
        write(DERIVED, derived)
    note(DERIVED.exists() and read(DERIVED) == derived,
         f'{DERIVED.name} matches the checker in {DERIVED_FROM.name}'
         + ('' if DERIVED.exists() else ' (missing - run --write)'))

    fences = 0
    for cell in CELLS:
        name = cell['file'].name
        if not cell['file'].exists():
            note(False, f'{name}: missing (run --write if it is the generated cell)')
            continue
        want = read(cell['file'])
        note(want.count('\r\n') == want.count('\n') and '\r' not in want.replace('\r\n', ''),
             f'{name}: {len(want.encode("utf-8"))} bytes, all-CRLF')

        try:
            body, start, end = fence_body(doc, cell['heading'])
        except (ValueError, AssertionError) as exc:
            hint = (f'  -> add a section headed {cell["heading"]!r} with one '
                    '```python block to the paste doc, then re-run --write')
            note(False, f'{name}: no paste-doc section ({exc})')
            print(hint)
            continue
        fences += 1
        if body == want:
            note(True, f'{name} == the paste-doc block under {cell["heading"][:24]}...')
        else:
            note(False, f'{name} != the paste-doc block ({len(body)} vs {len(want)} bytes)')
            if not check_only:
                write(PASTE_DOC, doc[:start] + want + doc[end:])
                doc = read(PASTE_DOC)
                note(fence_body(doc, cell['heading'])[0] == want,
                     f'{name}: paste doc rewritten and re-checked')

        book = cell['notebook']
        if cell['cell_id'] is None:
            note(book is None, f'{name} is paste-doc only (no notebook cell)')
            continue
        nb = books[book]
        cells_by_id = by_id[book]
        # The notebook stores one element per line, newline included, plus a
        # trailing empty element. A '\n'.join() here silently eats the last byte.
        lines = want.replace('\r\n', '\n').splitlines(keepends=True)
        if want.endswith('\n'):
            lines.append('')
        nbcell = cells_by_id.get(cell['cell_id'])
        if nbcell is None and not check_only:
            # A notebook Kaggle hands back can arrive with EVERY cell id fresh:
            # the editor reassigns them, so the id this tool writes is gone while
            # the cell - and this run's outputs on it - is still there. Adding a
            # blank cell under the right id would leave the run's evidence on an
            # orphan (and put an empty duplicate in the file the next import
            # carries), so adopt the cell whose source already IS this source
            # file, keeping its outputs, and rename it to the registered id.
            # Matched on the whole source, so a same-named helper elsewhere does
            # not qualify; only an unambiguous single match is adopted.
            want_lf = want.replace('\r\n', '\n')
            matches = [c for c in nb['cells']
                       if c.get('cell_type') == 'code'
                       and source_text(c).replace('\r\n', '\n') == want_lf]
            if len(matches) == 1:
                nbcell = matches[0]
                was = nbcell.get('id')
                cells_by_id.pop(was, None)
                nbcell['id'] = cell['cell_id']
                cells_by_id[cell['cell_id']] = nbcell
                note(True, f'{name}: adopted {book.name} cell {was!r} as'
                          f' {cell["cell_id"]} ({len(nbcell.get("outputs") or [])}'
                          ' outputs kept)')
            elif len(matches) > 1:
                note(False, f'{name}: {len(matches)} {book.name} cells have this'
                            ' source - refusing to guess which one to adopt')
                continue
        if nbcell is None:
            if check_only:
                note(False, f'{name}: no {book.name} cell {cell["cell_id"]!r} - run --write')
                continue
            # Same key order as the cells already in the file, so the notebook
            # keeps reading as one hand-written document.
            nbcell = {'cell_type': 'code', 'execution_count': None,
                      'id': cell['cell_id'], 'metadata': {}, 'outputs': [],
                      'source': lines}
            # A new cell goes where its session needs it, not at the end: Cell
            # P only makes sense right after Cell F, the run whose failure it
            # probes, and the cells below it run after the probe's answer.
            at = len(nb['cells'])
            after = cell.get('after')
            if after is not None:
                for i, existing in enumerate(nb['cells']):
                    if existing.get('id') == after:
                        at = i + 1
                        break
            nb['cells'].insert(at, nbcell)
            cells_by_id[cell['cell_id']] = nbcell
            note(True, f'{name}: added {book.name} cell {cell["cell_id"]} at {at}'
                      f' ({len(lines)} lines)')
            continue
        if nbcell['source'] == lines:
            note(True, f'{name} == {book.name} cell {cell["cell_id"]} ({len(lines)} lines)')
        else:
            note(False, f'{name} != {book.name} cell {cell["cell_id"]}'
                        f' ({len(nbcell["source"])} stored vs {len(lines)} lines)')
            if not check_only:
                # prove the line convention on the OLD content before mutating:
                # every element but the last is one full line, newline included.
                # The last element is '' (what --write writes), the final line
                # with its newline (how the Kaggle editor saves a cell), or the
                # final line without one (a source file before it was normalised).
                # A notebook Kaggle hands back stores each cell as ONE string
                # instead of a list of lines (the same text, a different
                # representation). It is reported as drift - it is not the
                # serialisation this file writes - but it is normal input,
                # so accept it here rather than refusing to write.
                old = source_text(nbcell).splitlines(keepends=True)
                assert old and all(l.endswith('\n') for l in old[:-1]), \
                    f'{cell["cell_id"]}: unexpected source convention - refusing to write'
                nbcell['source'] = lines

    if not check_only:
        for path, nb in books.items():
            write(path, nb_dumps(nb).decode('utf-8'))
            note(nb_dumps(json.loads(path.read_bytes().decode('utf-8'))) == path.read_bytes(),
                 f'{path.name} rewritten and still round-trips')

    note(fences == len(CELLS), f'{fences} of {len(CELLS)} cell blocks are in the paste doc')
    # The training notebook's cell order is part of the doc too: a hand-move
    # drifts the running order and nobody notices until a session runs top-down.
    want_order = ['lora-sft-md', 'lora-sft-prelude',
                  'lora-sft-cell-f', 'lora-sft-cell-p', 'lora-sft-cell-q']
    got_order = [c.get('id') for c in books[TRAINING]['cells']]
    note(got_order == want_order,
         f'{TRAINING.name} cell order == {want_order}'
         + ('' if got_order == want_order else f' (got {got_order})'))
    return problems


def main() -> None:
    check_only = '--write' not in sys.argv
    print(f'== sync_cells: {"checking" if check_only else "writing"} '
          f'{len(CELLS)} cells across {PASTE_DOC.name} and {len(NOTEBOOKS)} notebooks ==')
    problems = build(check_only)
    if check_only:
        print(f'== {"all in sync" if not problems else str(len(problems)) + " PROBLEM(S)"} ==')
    sys.exit(1 if problems else 0)


if __name__ == '__main__':
    main()
