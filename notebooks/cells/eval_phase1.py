# REPLACES the eval cell (the one that starts with `import asyncio`, "## 5. Run Phase 1").
# Changes vs the original cell:
#   - runs a fixed, balanced 10-task sample from the frozen hold-out set
#   - checkpoints each finished task to eval_details_<RUN_TAG>/<id>.json and skips
#     tasks already done, so a crash/restart does not lose finished work
#   - saves resolved / exit code / test_output for EVERY task (the old cell only
#     kept the last one)
# Set RUN_TAG to a NEW value (iter3, iter4, ...) every time you change prompts or
# configs, otherwise old checkpoints will be reused and the tasks skipped.
# This is evaluation-only: the fixed sample below is hold-out data and must
# never be minted into training examples.
import asyncio
import concurrent.futures
import json
from collections import defaultdict
from itertools import zip_longest

import pandas as pd
import yaml
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps._configs import EventsCompactionConfig
from swegemma.config import EvalConfig, build_submission_limits
from swegemma.evaluate import Evaluator

# ---------------------------------------------------------------------------
# src-layout fix (iteration 9 extension)
# ---------------------------------------------------------------------------
# The subprocess sandbox installs the workspace through sandbox/setup.py's
# execute_fast_path(), which writes a workspace_paths.pth containing the
# workspace root and its immediate subdirectories. site.py APPENDS those
# paths, so they land AFTER site-packages, and a released wheel of the same
# distribution shadows the workspace source: httpx_3672, requests_7315 and
# requests_7427 were graded against wheels/httpx-0.28.1 etc. no matter what
# the agent patched. This helper rewrites that .pth writer so it also emits
# executable `import sys; sys.path.insert(...)` lines for the workspace root
# and for immediate subdirectories that are packages or are named src, which
# puts the workspace ahead of site-packages in every later sandbox python.
#
# It self-locates the setup script in the installed swegemma package and also
# reports the read-only competition copy. Supports both source-level
# ``Path.write_text("\\n".join(paths_to_add) + "\\n")`` and the installed
# helper's captured-stdout writer ``dst.write_text(cat_res.stdout, encoding=...)``.
# Every run prints [src-fix] lines;
# if none says PATCHED, the httpx/requests scores in this run are still wheel
# confounded (the diagnose cell prints the same report at the end). This is a
# development-loop measurement fix only: it never touches the submission and
# is not part of submission.zip.
SRC_FIX_REPORT = []


def patch_src_layout_shadowing(data_dir=None, search_roots=None, verbose=True):
    """Put the workspace ahead of site-packages in the subprocess sandbox venv.

    Rewrites the write_text() that produces workspace_paths.pth inside the
    sandbox setup script (swegemma package copy, or data_dir/sandbox/setup.py),
    appending executable .pth lines that insert the workspace paths at the
    front of sys.path. Idempotent; returns the report list.
    """
    global SRC_FIX_REPORT
    import os
    import re
    from pathlib import Path

    marker = '_swegemma_src_fix'
    # Replacement source for:  <lhs>.write_text("\n".join(paths_to_add) + "\n")
    replacement = (
        '@INDENT@@LHS@.write_text(\n'
        '@INDENT@    "\\n".join(paths_to_add) + "\\n"\n'
        '@INDENT@    + "".join(\n'
        '@INDENT@        # _swegemma_src_fix: executable .pth lines run at interpreter startup\n'
        '@INDENT@        f"import sys; sys.path.insert({_i}, {_p!r})\\n"\n'
        '@INDENT@        for _i, _p in enumerate(\n'
        '@INDENT@            _p for _p in paths_to_add\n'
        '@INDENT@            if _p == paths_to_add[0]\n'
        '@INDENT@            or os.path.basename(_p) == "src"\n'
        '@INDENT@            or os.path.exists(os.path.join(_p, "__init__.py"))\n'
        '@INDENT@        )\n'
        '@INDENT@    )\n'
        '@INDENT@)'
    )
    needle = re.escape('"\\n".join(paths_to_add)')
    pattern = re.compile(
        r'(?P<indent>[ \t]*)(?P<lhs>[\w.]+)\.write_text\(\s*' + needle + r'\s*(?:\+\s*"\\n"\s*)?\)'
    )
    captured_stdout_pattern = re.compile(
        r'(?P<indent>[ \t]*)(?P<lhs>[\w.]+)\.write_text\('
        r'(?P<arg>cat_res\.stdout|result\.stdout)'
        r'(?P<tail>\s*,\s*encoding\s*=\s*[\'"]utf-8[\'"]\s*)?\)'
    )

    if search_roots is None:
        roots = []
        try:
            import swegemma

            roots.append(Path(swegemma.__file__).resolve().parent)
        except Exception as exc:  # noqa: BLE001 - report and keep going
            roots.append(None)
            swegemma_error = repr(exc)
        else:
            swegemma_error = None
        if data_dir:
            dd = Path(str(data_dir))
            if dd.exists():
                roots.append(dd / 'sandbox' if (dd / 'sandbox').is_dir() else dd)
    else:
        roots = [Path(p) for p in search_roots]
        swegemma_error = None

    report = []
    if swegemma_error is not None:
        report.append(f'swegemma import failed: {swegemma_error}')
    seen = set()
    for root in roots:
        if root is None or not root.exists():
            continue
        for path in sorted(root.rglob('*.py')):
            key = str(path)
            if key in seen:
                continue
            seen.add(key)
            try:
                text = path.read_text(encoding='utf-8', errors='replace')
            except Exception as exc:  # noqa: BLE001
                report.append(f'unreadable: {path} ({exc})')
                continue
            if 'workspace_paths.pth' not in text and 'def execute_fast_path' not in text:
                continue
            if marker in text:
                report.append(f'already patched: {path}')
                continue
            def captured_writer(match):
                indent = match.group('indent')
                lhs = match.group('lhs')
                arg = match.group('arg')
                tail = match.group('tail') or ''
                return (
                    f'{indent}{lhs}.write_text(\n'
                    f'{indent}    {arg} + "".join(\n'
                    f'{indent}        # _swegemma_src_fix: prepend workspace paths at interpreter startup\n'
                    f'{indent}        f"import sys; sys.path.insert({{_i}}, {{_p!r}}){chr(92)}n"\n'
                    f'{indent}        for _i, _p in enumerate(\n'
                    f'{indent}            _p for _p in paths_to_add\n'
                    f'{indent}            if _p == paths_to_add[0]\n'
                    f'{indent}            or os.path.basename(_p) == "src"\n'
                    f'{indent}            or os.path.exists(os.path.join(_p, "__init__.py"))\n'
                    f'{indent}        )\n'
                    f'{indent}    ){tail})'
                )

            new_text, count = pattern.subn(
                lambda m: replacement.replace('@INDENT@', m.group('indent')).replace('@LHS@', m.group('lhs')),
                text,
            )
            if count == 0:
                new_text, count = captured_stdout_pattern.subn(captured_writer, text)
            if count == 0:
                # Do not leave a false impression that the helper is fixed when
                # its writer changes again; report the exact nearby write line.
                snippet = [ln.strip() for ln in text.splitlines()
                           if 'workspace_paths.pth' in ln or 'write_text' in ln][:5]
                report.append(f'pattern not found in {path}; relevant lines: {snippet}')
                continue
            try:
                path.write_text(new_text, encoding='utf-8')
                report.append(f'PATCHED {path} ({count} site)')
            except Exception as exc:  # noqa: BLE001 - read-only input mounts are expected
                report.append(f'found but not writable: {path} ({exc})')

    SRC_FIX_REPORT = report
    if verbose:
        for line in report:
            print(f'[src-fix] {line}', flush=True)
        if not any(line.startswith('PATCHED') for line in report):
            print(
                '[src-fix] WARNING: no sandbox setup script was patched - httpx/requests '
                'grading may still use the released wheels this run',
                flush=True,
            )
    return report


patch_src_layout_shadowing(data_dir=globals().get('DATA_DIR'))

# v28: a fresh tag, so a second attempt in the same session cannot silently reuse
# trained-v27 checkpoints (the loop below skips any task with a saved detail).
RUN_TAG = 'v31-patch-hygiene'
HOLDOUT_SAMPLE = [
    'fastapi_15661', 'fastapi_15588', 'fastapi_15589', 'fastapi_15280', 'fastapi_15023',
    'rich_4077', 'rich_4070', 'rich_4079', 'rich_3934', 'rich_3676',
]
N_TASKS = len(HOLDOUT_SAMPLE)
# Mirror of training/holdout_tasks.json (frozen 2026-10-18: 24 ids). The Kaggle
# session cannot read that file, so the list lives here too - update both if
# the holdout ever changes.
HOLDOUT_IDS = frozenset([
    'fastapi_15661', 'fastapi_15588', 'fastapi_15589', 'httpx_3672', 'rich_4077',
    'fastapi_15280', 'requests_7427', 'rich_4070', 'fastapi_15023', 'requests_7315',
    'fastapi_11194', 'fastapi_13920', 'fastapi_14297', 'fastapi_14371', 'fastapi_14479',
    'fastapi_14794', 'fastapi_15785', 'fastapi_9753', 'rich_2725', 'rich_3105',
    'rich_3471', 'rich_3676', 'rich_3934', 'rich_4079',
])
# Test dependencies missing from the LOCAL wheel data (see check_test_deps.py). The
# hosts confirmed the hidden tasks all pass with their gold patches, so this is a
# local-only gap; tasks that mention them cannot be graded here, so the fill-in
# tasks skip them. (Lower bound: existing tests may import them too.)
ENV_BLOCKED = ['inline_snapshot', 'httpbin']

DETAILS_DIR = WORKING_DIR / f'eval_details_{RUN_TAG}'
DETAILS_DIR.mkdir(parents=True, exist_ok=True)


def run_sync(coro_or_fn, *args, **kwargs):
    """Run an async coroutine synchronously inside a notebook event loop."""
    fn = (lambda: coro_or_fn(*args, **kwargs)) if callable(coro_or_fn) else (lambda: coro_or_fn)
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop is not None and loop.is_running():
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(lambda: asyncio.run(fn())).result()
    return asyncio.run(fn())


def _clip(s, head=2500, tail=3500):
    return s if len(s) <= head + tail else s[:head] + '\n...[snipped]...\n' + s[-tail:]


def pick_tasks(all_tasks, n, always, exclude=frozenset()):
    """The always-include tasks first, then round-robin across repos.

    `exclude` (e.g. HOLDOUT_IDS when TRAIN_ONLY) drops ids from both the
    always-include head and the fill, so a collection sample holds no task
    that can never become training data."""
    by_id = {t.instance_id: t for t in all_tasks}
    chosen = [by_id[i] for i in always if i in by_id and i not in exclude]
    dropped = [i for i in always if i in by_id and i in exclude]
    seen = {t.instance_id for t in chosen}
    by_repo = defaultdict(list)
    skipped = 0
    for t in all_tasks:
        if t.instance_id in seen or t.instance_id in exclude:
            continue
        if any(m in (getattr(t, 'test_patch', '') or '') for m in ENV_BLOCKED):
            skipped += 1
            continue
        by_repo[t.repo].append(t)
    print(f'Skipped {skipped} env-blocked tasks when filling the sample')
    if dropped:
        print(f"Dropped {len(dropped)} excluded always-include tasks: {dropped}")
    for group in zip_longest(*by_repo.values()):
        for t in group:
            if t is not None and len(chosen) < n:
                chosen.append(t)
    return chosen[:n]


# Read evaluation settings from the submission's eval_config.yaml
eval_config_file = AGENT_DIR / 'eval_config.yaml'
raw_eval_cfg = yaml.safe_load(eval_config_file.read_text(encoding='utf-8'))
eval_section = raw_eval_cfg.get('evaluation', raw_eval_cfg)

timeout_seconds = int(eval_section.get('timeout_seconds', 300))
max_tool_calls = int(eval_section.get('max_tool_calls', 100))
max_time_minutes = float(eval_section.get('max_time_minutes', 60.0))
turns_raw = eval_section.get('max_turns', eval_section.get('max_llm_calls'))
max_turns = int(turns_raw) if turns_raw is not None else None

task_by_id = {t.instance_id: t for t in tasks}
missing_holdout = [iid for iid in HOLDOUT_SAMPLE if iid not in task_by_id]
if missing_holdout:
    raise ValueError(f'hold-out tasks missing from competition data: {missing_holdout}')
if not set(HOLDOUT_SAMPLE) <= HOLDOUT_IDS:
    raise ValueError('HOLDOUT_SAMPLE contains an id outside the frozen hold-out set')
SAMPLE_TASKS = [task_by_id[iid] for iid in HOLDOUT_SAMPLE]
print('Frozen hold-out tasks:', [t.instance_id for t in SAMPLE_TASKS])
limits, gen_constraints = build_submission_limits()

# Configure Evaluator to run Phase 1 (agent patch generation) and Phase 2 (verification)
# using the subprocess sandbox backend and the submission's eval_config parameters
eval_config = EvalConfig(
    tasks_path=TASKS_PATH,
    snapshots_dir=DATA_DIR / 'snapshots',
    results_dir=WORKING_DIR / 'results',
    submission_dir=AGENT_DIR,
    models=models,
    sandbox='subprocess',
    timeout_seconds=timeout_seconds,
    max_time_minutes=max_time_minutes,
    max_tool_calls=max_tool_calls,
    max_turns=max_turns,
    limits=limits,
    generation_constraints=gen_constraints,
    adapter_manifest=adapters,
    context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
    events_compaction_config=EventsCompactionConfig(
        compaction_interval=5,  # real harness value (HARNESS_README 7.2); the starter notebook used 15
        overlap_size=2,
        token_threshold=14336,
        event_retention_size=5,
    ),
    graph_dir=GRAPH_DIR,
    embeddings_dir=EMBEDDINGS_DIR,
    wheels_dir=DATA_DIR / 'wheels',
    verbose=False,
)

evaluator = Evaluator(eval_config)
predictions = []

for idx, task in enumerate(SAMPLE_TASKS, start=1):
    detail_path = DETAILS_DIR / f'{task.instance_id}.json'
    if detail_path.exists():
        d = json.loads(detail_path.read_text())
        d['resolved'] = bool(d.get('resolved') and (d.get('patch') or '').strip())
        print(f'[{idx}/{len(SAMPLE_TASKS)}] {task.instance_id}: SKIPPED, checkpoint found '
              f'({detail_path.name}, resolved={d["resolved"]}). Change RUN_TAG to force a rerun.')
        predictions.append({'id': task.instance_id, 'prediction': d.get('patch') or ''})
        continue

    print(f'[{idx}/{len(SAMPLE_TASKS)}] Evaluating {task.instance_id} ({task.repo})...')
    result = run_sync(
        evaluator.evaluate_task,
        task=task,
        task_index=idx,
        total_tasks=len(SAMPLE_TASKS),
    )
    patch = result.agent_patch or ''
    predictions.append({'id': task.instance_id, 'prediction': patch})
    detail_path.write_text(json.dumps({
        'id': task.instance_id,
        'repo': task.repo,
        'resolved': bool(result.resolved),
        'exit_code': result.test_exit_code,
        'patch': patch,
        'tool_calls': result.tool_calls,
        'duration_seconds': result.duration_seconds,
        'status': str(result.status),
        'end_status': str(result.end_status),
        'error_message': result.error_message or '',
        'test_output': _clip(result.test_output or ''),
    }, indent=2))
    print(
        f'  -> resolved={result.resolved}, '
        f'exit_code={result.test_exit_code}, '
        f'patch_chars={len(patch)}, '
        f'tool_calls={result.tool_calls}, '
        f'duration={result.duration_seconds:.1f}s'
    )

submission_df = pd.DataFrame(predictions, columns=['id', 'prediction'])
display(submission_df)

done = [json.loads(p.read_text()) for p in sorted(DETAILS_DIR.glob('*.json'))]
usable = lambda d: bool(d.get('resolved') and (d.get('patch') or '').strip())
print(f"\nResolved with non-empty patches {sum(usable(d) for d in done)}/{len(done)} tasks in this run ({RUN_TAG})")

# Tasks excluded from the local-trust subtotal: this Kaggle image could not
# patch the read-only competition sandbox setup, so source-layout repos may
# resolve against released wheels. They remain useful for trajectory collection
# only when both trace and gold-test checkpoint say resolved.
LOCAL_UNTRUSTED = ['httpx_3672', 'requests_7315', 'requests_7427']
trusted = [d for d in done if d['id'] not in LOCAL_UNTRUSTED]
print(f"Locally trustworthy subset ({len(trusted)} tasks, wheels/snapshot confounds "
      f"excluded): resolved with non-empty patches {sum(usable(d) for d in trusted)}/{len(trusted)}")
