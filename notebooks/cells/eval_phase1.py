# REPLACES the eval cell (the one that starts with `import asyncio`, "## 5. Run Phase 1").
# Changes vs the original cell:
#   - runs N_TASKS tasks spread across repos (the two known tasks always included)
#   - checkpoints each finished task to eval_details_<RUN_TAG>/<id>.json and skips
#     tasks already done, so a crash/restart does not lose finished work
#   - saves resolved / exit code / test_output for EVERY task (the old cell only
#     kept the last one)
# Set RUN_TAG to a NEW value (iter3, iter4, ...) every time you change prompts or
# configs, otherwise old checkpoints will be reused and the tasks skipped.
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

RUN_TAG = 'iter9'
N_TASKS = 10
# Tasks to keep for run-to-run comparison (the ones that were gradable in iter3).
ALWAYS_INCLUDE = ['fastapi_15661', 'fastapi_15588', 'fastapi_15589', 'httpx_3672', 'rich_4077']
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


def pick_tasks(all_tasks, n, always):
    """The always-include tasks first, then round-robin across repos."""
    by_id = {t.instance_id: t for t in all_tasks}
    chosen = [by_id[i] for i in always if i in by_id]
    seen = {t.instance_id for t in chosen}
    by_repo = defaultdict(list)
    skipped = 0
    for t in all_tasks:
        if t.instance_id in seen:
            continue
        if any(m in (getattr(t, 'test_patch', '') or '') for m in ENV_BLOCKED):
            skipped += 1
            continue
        by_repo[t.repo].append(t)
    print(f'Skipped {skipped} env-blocked tasks when filling the sample')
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

SAMPLE_TASKS = pick_tasks(tasks, N_TASKS, ALWAYS_INCLUDE)
print('Tasks:', [t.instance_id for t in SAMPLE_TASKS])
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
        print(f'[{idx}/{len(SAMPLE_TASKS)}] {task.instance_id}: SKIPPED, checkpoint found '
              f'({detail_path.name}, resolved={d["resolved"]}). Change RUN_TAG to force a rerun.')
        predictions.append({'id': task.instance_id, 'prediction': d['patch']})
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
print(f"\nResolved {sum(d['resolved'] for d in done)}/{len(done)} tasks in this run ({RUN_TAG})")

# Locally untrustworthy tasks, excluded only from the reported subtotal: the
# subprocess sandbox cannot install a src-layout workspace (its venv has no pip,
# and the .pth fast path adds the repo root but not src/), so httpx/requests run
# against the released wheels in DATA_DIR/wheels, and requests_7315's snapshot
# also lacks the base_commit object its test_patch context needs. They stay in the
# sample for run-to-run comparability; read the 7 fastapi/rich tasks for prompt
# changes and the 10-task line only across runs with the same confounds.
LOCAL_UNTRUSTED = ['httpx_3672', 'requests_7315', 'requests_7427']
trusted = [d for d in done if d['id'] not in LOCAL_UNTRUSTED]
print(f"Locally trustworthy subset ({len(trusted)} tasks, wheels/snapshot confounds "
      f"excluded): resolved {sum(d['resolved'] for d in trusted)}/{len(trusted)}")