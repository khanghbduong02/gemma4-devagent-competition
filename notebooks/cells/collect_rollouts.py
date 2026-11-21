# Cell K - collect k rollouts per task, with the per-token log-probs (W5).
#
# Cell D runs each hold-out task once and keeps a summary. A GRPO group needs k
# samples of the SAME task, and the trainer needs the log-probability the
# sampling policy gave every token - neither is in a finished eval. This cell
# runs train-pile tasks k times and records the transcript.
#
# What it writes, in WORKING_DIR so it survives the session:
#   grpo_rollouts_<K_TAG>/<task>__s<k>.json   one record per rollout
#   grpo_rollouts_<K_TAG>.jsonl               the same records, one per line
# A record holds, for each agent turn: the exact messages and tool schemas vLLM
# saw, and the token/logprob list vLLM returned. `training/grpo_real.py` reads
# the JSONL; nothing in this session trains.
#
# Sampling is forced to temperature 1.0 / top_p 1.0. vLLM's logprobs are the
# untempered log-softmax, so a rollout drawn at temperature 0.4 would have its
# ratio computed against a distribution it was not sampled from. This is a data
# collection cell, not a scored run: submission/configs/sampling.yaml is not
# touched.
#
# Cost: len(COLLECT_TASKS) * K_SAMPLES * ~5.5 min. 5 tasks at k=8 is about
# 3.7 h; k=4 is the smoke test. Checkpoints are per (task, sample), so a
# restarted session resumes instead of re-running.
#
# Requires Cell D (tasks, HOLDOUT_IDS, evaluator, run_sync) and Cell S
# (server_instance, adapter_names, MODEL_PATH, TARGET_MODEL_NAME). The tap is
# the one fragile part: it patches litellm's completion function, so if it
# reports 0 captured calls after the first rollout, vLLM returned no logprobs
# and every record will carry an empty `turns` list.
import asyncio
import json
import sys
import time
import urllib.request

import litellm

K_TAG = 'grpo-v1'
# Train-pile only. These five are the ones the audit measured as non-degenerate
# under the dense reward; the sixth does not exist yet, which is why W5's unblock
# reads 5/6. Never add a hold-out id here - the guard below refuses the run.
COLLECT_TASKS = [
    'fastapi_14986', 'requests_6629', 'rich_4075', 'rich_4076', 'requests_7505',
]
K_SAMPLES = 4              # 8 is the group size the trainer expects
SAMPLE_TEMPERATURE = 1.0
SAMPLE_TOP_P = 1.0
MAX_TURNS_KEPT = 40        # the harness allows 28 calls; the cap is a memory guard
TEST_OUTPUT_CLIP = 6000
# The adapter-off pass costs one extra prefill per turn (~30 per rollout). It
# fills `ref_logprobs`, which is what the KL term needs; without it the trainer
# runs with --no-kl and still has the ratio. Off by default because it roughly
# doubles the session's wall clock.
REFERENCE_PASS = False

if not globals().get('HOLDOUT_IDS'):
    raise SystemExit('run Cell D first: this cell reuses its HOLDOUT_IDS and evaluator')
if 'evaluator' not in globals() or 'run_sync' not in globals():
    raise SystemExit('run Cell D first: no evaluator/run_sync in this session')
if 'server_instance' not in globals():
    raise SystemExit('run Cell S first: vLLM must be up for a rollout')

missing = [i for i in COLLECT_TASKS if i not in task_by_id]
if missing:
    raise ValueError(f'COLLECT_TASKS not in the competition data: {missing}')
inside = [i for i in COLLECT_TASKS if i in HOLDOUT_IDS]
if inside:
    raise SystemExit(f'refusing to collect on hold-out tasks: {inside}')
POLICY_MODEL = (adapter_names[0] if adapter_names else TARGET_MODEL_NAME)
BASE_MODEL = TARGET_MODEL_NAME
print(f'collecting k={K_SAMPLES} on {len(COLLECT_TASKS)} tasks, policy={POLICY_MODEL!r}, '
      f'reference={BASE_MODEL!r}, temperature={SAMPLE_TEMPERATURE}')

OUT_DIR = WORKING_DIR / f'grpo_rollouts_{K_TAG}'
OUT_DIR.mkdir(parents=True, exist_ok=True)
JOURNAL = WORKING_DIR / f'grpo_rollouts_{K_TAG}.jsonl'


def _clip_text(text, limit=TEST_OUTPUT_CLIP):
    text = text or ''
    return text if len(text) <= limit else text[:limit] + '\n...[clipped]...'


class LogprobTap:
    """Record every completion vLLM returns, with its token log-probs.

    ADK reaches vLLM through litellm's `acompletion`, so wrapping that function
    is the only place that sees both the request vLLM got and the logprobs it
    sent back. `logprobs=True` is added here, after ADK has built the call, so
    the tool-call parsing path is untouched.
    """

    def __init__(self):
        self.active = False
        self.turns = []
        self.calls = 0
        self.misses = 0

    def __call__(self, fn):
        async def wrapper(*args, **kwargs):
            if not self.active:
                return await fn(*args, **kwargs)
            messages = kwargs.get('messages')
            if messages is None and len(args) > 1:
                messages = args[1]            # acompletion(model, messages, ...)
            kwargs['logprobs'] = True
            kwargs['top_logprobs'] = 0
            kwargs['temperature'] = SAMPLE_TEMPERATURE
            kwargs['top_p'] = SAMPLE_TOP_P
            response = await fn(*args, **kwargs)
            self.calls += 1
            try:
                content = getattr(getattr(response.choices[0], 'logprobs', None),
                                  'content', None)
            except (AttributeError, IndexError) as exc:
                content = None
                print('[tap] could not read choices:', repr(exc))
            if not content:
                self.misses += 1
                return response
            if len(self.turns) < MAX_TURNS_KEPT:
                self.turns.append({
                    'messages': messages or [],
                    'tools': kwargs.get('tools') or [],
                    'completion': [{'token': t.token, 'logprob': float(t.logprob)}
                                   for t in content],
                })
            return response

        wrapper._grpo_tap = True
        return wrapper


tap = LogprobTap()
_wrapped = {}


def _install(module):
    """Patch `module.acompletion` once per underlying function."""
    fn = getattr(module, 'acompletion', None)
    if fn is None or getattr(fn, '_grpo_tap', False):
        return False
    wrapper = _wrapped.get(id(fn))
    if wrapper is None:
        wrapper = tap(fn)
        _wrapped[id(fn)] = wrapper
    setattr(module, 'acompletion', wrapper)
    return True


patched = ['litellm'] if _install(litellm) else []
for _name, _module in list(sys.modules.items()):
    # ADK may hold `from litellm import acompletion`; patch every loaded module
    # in the call path, not just the package attribute.
    if _module is not None and (_name.startswith('google.adk')
                                or _name.startswith('swegemma')):
        if _install(_module):
            patched.append(_name)
print(f'[tap] patched {len(patched)} module(s): {patched}')


def render_prompt(tokenizer, messages, tools):
    kwargs = {'tokenize': False, 'add_generation_prompt': True}
    if tools:
        kwargs['tools'] = tools
    return tokenizer.apply_chat_template(messages, **kwargs)


def score_completion(base_url, model, prompt, tokens, timeout=180):
    """Log-probs of `tokens` under `model`, aligned by decoded token.

    Mirrors training/grpo_real.py::score_completion, which is the tested copy;
    returns None on any misalignment so a template drift drops the turn instead
    of training on shifted tokens.
    """
    body = json.dumps({'model': model, 'prompt': prompt, 'max_tokens': 1,
                       'temperature': 0.0, 'prompt_logprobs': 0}).encode('utf-8')
    request = urllib.request.Request(
        base_url.rstrip('/') + '/v1/completions', data=body,
        headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode('utf-8'))
    choices = payload.get('choices') or []
    entries = (choices[0] if choices else {}).get('prompt_logprobs') or []
    if len(entries) < len(tokens):
        return None
    out = []
    for want, entry in zip(tokens, entries[-len(tokens):]):
        if not entry:
            return None
        best = max(entry.values(), key=lambda v: v.get('logprob', -1e9))
        if best.get('decoded_token') not in (None, want):
            return None
        out.append(float(best['logprob']))
    return out


def attach_reference(record, tokenizer, base_url):
    """Fill `ref_logprobs` (adapter off) for every turn; count what aligned."""
    from transformers import AutoTokenizer  # noqa: F401 - imported by the caller
    filled = dropped = 0
    for turn in record['turns']:
        tokens = [t['token'] for t in turn['completion']]
        try:
            prompt = render_prompt(tokenizer, turn['messages'], turn['tools'])
        except Exception as exc:  # noqa: BLE001 - template differences are data, not crashes
            print('  [ref] template failed:', repr(exc))
            dropped += 1
            continue
        try:
            logprobs = score_completion(base_url, BASE_MODEL,
                                        prompt + ''.join(tokens), tokens)
        except Exception as exc:  # noqa: BLE001 - one bad turn must not end the run
            print('  [ref] scoring failed:', repr(exc))
            logprobs = None
        turn['ref_logprobs'] = logprobs
        filled += logprobs is not None
        dropped += logprobs is None
    return filled, dropped


tokenizer = None
if REFERENCE_PASS:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))
    print(f'[ref] tokenizer loaded from {MODEL_PATH}; one extra prefill per turn')

started = time.time()
written = skipped = 0
for idx, task_id in enumerate(COLLECT_TASKS, start=1):
    task = task_by_id[task_id]
    for k in range(K_SAMPLES):
        checkpoint = OUT_DIR / f'{task_id}__s{k}.json'
        if checkpoint.exists():
            skipped += 1
            continue
        print(f'[{idx}/{len(COLLECT_TASKS)}] {task_id} sample {k} ...', flush=True)
        tap.turns.clear()
        tap.active = True
        try:
            result = run_sync(evaluator.evaluate_task, task=task,
                              task_index=idx, total_tasks=len(COLLECT_TASKS))
        finally:
            tap.active = False
        record = {
            'schema': 1,
            'tag': K_TAG,
            'task': task_id,
            'repo': task.repo,
            'sample': k,
            'resolved': bool(result.resolved),
            'test_output': _clip_text(result.test_output),
            'tool_calls': result.tool_calls,
            'duration_seconds': result.duration_seconds,
            'temperature': SAMPLE_TEMPERATURE,
            'policy_model': POLICY_MODEL,
            'turns': list(tap.turns),
        }
        if REFERENCE_PASS and tokenizer is not None:
            filled, dropped = attach_reference(
                record, tokenizer, server_instance.base_url)
            record['reference_filled'] = filled
            record['reference_dropped'] = dropped
            print(f'  [ref] {filled} turn(s) aligned, {dropped} dropped')
        checkpoint.write_text(json.dumps(record), encoding='utf-8')
        with JOURNAL.open('a', encoding='utf-8', newline='\n') as journal:
            journal.write(json.dumps(record) + '\n')
        written += 1
        print(f'  -> resolved={record["resolved"]}, turns={len(record["turns"])}, '
              f'calls={record["tool_calls"]}, '
              f'{record["duration_seconds"]:.1f}s, {time.time() - started:.0f}s elapsed')
        if written == 1 and not record['turns']:
            print('[tap] WARNING: the first rollout captured no logprobs. The records '
                  'will be useless to training/grpo_real.py; check that vLLM returns '
                  'logprobs for this build before spending the rest of the budget.')

print(f'\n{written} rollout(s) written, {skipped} already on disk, '
      f'{tap.calls} completion(s) tapped, {tap.misses} with no logprobs')
print(f'journal: {JOURNAL}')
print('next: download the journal and run training/grpo_real.py --inspect on it')
