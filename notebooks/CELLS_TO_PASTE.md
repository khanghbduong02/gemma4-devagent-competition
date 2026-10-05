# Cells to paste into the Kaggle notebook (iteration 9)

This is a plain-language guide. Each section below is one whole cell. To use it:

1. Open your Kaggle notebook (the one titled `gemma-4-developer-agent-khang-duong`).
2. Find the cell described in **Where it goes**.
3. If it says *REPLACES*, delete the old cell's contents and paste this in. If it says *New cell*, add a new code cell (the `+ Code` button) and paste this in.
4. Do one cell at a time and run it before moving on.

If a code block is long, hover over it and use the copy button (top-right of the block).

> You do NOT need to retype anything. Everything between the ``` fences is the complete cell.

## Summary

| | What it is | New or replaces? | When to run |
|---|---|---|---|
| **A** | Verify the submission bundle and harness versions | New cell. | Every session (it is fast and needs no GPU). |
| **B** | Gate 1 - measure the LoRA deployment cost | New cell. | ONLY when you want to measure (costs ~15 min of GPU). SKIP it on the scored run - just leave it unrun. |
| **C** | Preserve previous results | New cell. | Optional. |
| **D** | Eval cell - the one that actually runs the agent | REPLACES eval cell. | Every scored run. |
| **E** | Diagnostics cell | REPLACES last cell. | Every run (free - it only reads files already on disk). |

## Cell A - Verify the submission bundle and harness versions

- **Where it goes:** Right AFTER the cell that copies the Dataset into `/kaggle/working/submission`.
- **New or replaces:** New cell - add it.
- **When to run:** Every session (it is fast and needs no GPU).
- **What it does:** Checks that the bundle you copied is really the iteration-9 tree (it asserts the pace block in `system.md` and the 4.5-minute cap in `eval_config.yaml`), then prints the harness versions. If an assert fails, the Kaggle Dataset version is stale and you must re-upload it. Plain `yaml.safe_load` cannot parse the harness's `!include` tag, so this cell resolves those includes itself.

```python
# Run on Kaggle right after the cell that copies the Dataset into /kaggle/working/submission.
# Confirms the working copy is the current iteration and prints harness versions.
# If an assert fails, the mounted Dataset version is stale or incomplete.
#
# The agent configs use the harness's non-standard `!include` tag. Plain
# yaml.safe_load has no constructor for it ("could not determine a constructor
# for the tag '!include'"), so this cell resolves includes itself.
import os
from importlib import metadata
from pathlib import Path

import yaml

AGENT_DIR = Path(os.environ.get("AGENT_DIR", "/kaggle/working/submission"))


class IncludeLoader(yaml.SafeLoader):
    """safe_load semantics plus `!include`, resolved relative to the including file."""

    def __init__(self, stream):
        self._base = Path(getattr(stream, "name", ".")).resolve().parent
        super().__init__(stream)


def _include(loader, node):
    target = (loader._base / loader.construct_scalar(node)).resolve()
    if target.suffix in (".yaml", ".yml"):
        with target.open(encoding="utf-8") as handle:
            return yaml.load(handle, Loader=IncludeLoader)
    return target.read_text(encoding="utf-8")


IncludeLoader.add_constructor("!include", _include)


def load_yaml(path):
    """Parse a config with the same `!include` semantics the harness uses."""
    with (AGENT_DIR / path).open(encoding="utf-8") as handle:
        return yaml.load(handle, Loader=IncludeLoader)


def flat(path):
    return " ".join((AGENT_DIR / path).read_text(encoding="utf-8").split())


print("AGENT_DIR:", AGENT_DIR)


system_flat = flat("prompts/system.md")
analyzer_flat = flat("prompts/analyzer.md")

assert "## Hard rules (read first)" in system_flat, "system.md is the OLD version"
assert "## Pace" in system_flat and "{problem_description}" in system_flat, "system.md is not the iteration-6+ version"
assert "mandatory input parameters" in system_flat, "system.md lacks the malformed-call rule"
assert "Never send the same tool call twice" in system_flat, "system.md lacks the loop-breaker rule"
assert "Never submit an empty patch" in system_flat, "system.md lacks the empty-patch rule"
assert "Never rewrite or regenerate a tracked file" in system_flat, "system.md lacks the no-rewrite rule"
assert "about 20 calls" in system_flat, "system.md pace is not calibrated to the real call budget"
assert "by call 6" in system_flat, "system.md lacks the first-edit-by-call-6 milestone"
# Iteration 8: the failures were decisions at the edit step, so the assertions now
# pin the rules that fix them (test-file edits, import deletion, wrong target,
# docs_src examples) and the read cap that keeps calls cheap.
assert "Never edit test files or runner configuration" in system_flat, "system.md lacks the test-file rule"
assert "Never delete imports or definitions" in system_flat, "system.md lacks the defer-not-delete rule"
assert "Fix the object that owns the wrong behavior" in system_flat, "system.md lacks the fix-the-named-object rule"
assert "Docs tasks edit the example, not the prose" in system_flat, "system.md lacks the docs_src rule"
assert "third consecutive read-only call" in system_flat, "system.md lacks the read-cap rule"
# Iteration 9: the pace block moves above the rules (salience) and the two
# near-miss killers get a mechanical check (grep before deleting an import,
# smoke-test the import after editing).
assert "Pace: spend the clock like this" in system_flat, "system.md pace block is not at the top"
assert "import smoke test" in system_flat, "system.md lacks the import smoke test"
assert "count its uses" in system_flat, "system.md rule 13 lacks the grep-the-name check"
assert "define the method" in system_flat, "system.md rule 14 lacks the inherited-method recipe"
assert "sed -n 'X,Yp'" in system_flat, "system.md lacks the truncated-read anchor rule"
assert "[analyzer v5]" in analyzer_flat, "analyzer.md is not the v5 version"
assert "{problem_description}" in analyzer_flat

sampling = load_yaml("configs/sampling.yaml")
assert sampling["max_output_tokens"] == 8192, "sampling.yaml is the OLD version"
assert sampling["thinking_config"]["include_thoughts"] is True, "thinking must stay ON (iter 5 loops)"

ev = load_yaml("eval_config.yaml")["evaluation"]
# (cap + 60 s setup/verify) * 120 tasks must stay well under the 12 h limit.
# Iteration 9: 4 -> 4.5 min, worst case (270 + 60) * 120 / 3600 = 11.0 h. Exact
# equality, not <=, so a stale mounted dataset (cap 4) fails loudly here instead
# of quietly running a shorter clock than the iteration was calibrated for.
assert ev["max_time_minutes"] == 4.5, f"per-task cap is not the iteration-9 value: {ev}"
# The harness warns near these caps; at 100 they never fire inside 4 minutes.
assert ev["max_tool_calls"] <= 30 and ev["max_turns"] <= 30, f"caps too large to warn in time: {ev}"

root_cfg = load_yaml("agent.yaml")
assert root_cfg["instruction"].lstrip().startswith("You are an autonomous software engineering agent"), (
    "agent.yaml instruction did not resolve to prompts/system.md"
)
assert root_cfg["generate_content_config"] == sampling, "agent.yaml sampling include did not resolve"
# Iteration 7 removed the code_analyzer AgentTool: 0/10 traces called it in
# iterations 5 and 6 while it cost schema tokens on every request.
delegates = [t["agent_tool"]["config_path"] for t in root_cfg["tools"] if isinstance(t, dict)]
assert delegates == [], f"iteration 7 ships no sub-agent; found {delegates}"

analyzer_cfg = load_yaml("sub_agents/code_analyzer.yaml")
assert "run_command" in analyzer_cfg["tools"], "analyzer needs run_command for grep"
assert "search_similar_code" not in analyzer_cfg["tools"], "analyzer must not have search_similar_code"
assert "[analyzer v5]" in analyzer_cfg["instruction"], "analyzer instruction did not resolve to prompts/analyzer.md"
assert analyzer_cfg["generate_content_config"] == sampling, "analyzer sampling include did not resolve"

print("OK: iteration-9 prompts and configs are in place, all !include tags resolved")
print("sampling:", sampling)
print("eval_config:", ev)

# Harness versions the public notebooks reference: swegemma 0.2.7, adk_submission 0.2.11, google-adk 1.36.1
for pkg in ("swegemma", "adk_submission", "google-adk", "vllm"):
    try:
        print(f"  {pkg:<16} {metadata.version(pkg)}")
    except metadata.PackageNotFoundError:
        print(f"  {pkg:<16} not installed in this session")
```

## Cell B - Gate 1 - measure the LoRA deployment cost

- **Where it goes:** In a FRESH session, BEFORE the `## 4. Start vLLM Server` cell.
- **New or replaces:** New cell - add it.
- **When to run:** ONLY when you want to measure (costs ~15 min of GPU). SKIP it on the scored run - just leave it unrun.
- **What it does:** Starts vLLM twice (once without an adapter, once with a sample adapter) and prints how many KV-cache tokens each one leaves. You already ran this: 46,352 -> 37,552. Needs a GPU accelerator; on a CPU-only session it skips the servers and says so.

```python
# Iteration 9 extension - Gate 1: measure the LoRA deployment cost.
#
# Run this cell ONCE in a fresh Kaggle session, BEFORE the main "## 4. Start
# vLLM Server" cell. It starts vLLM twice with the same flags the main cell
# uses (ports 8111/8112 so it can coexist briefly with a server on 8000) and
# stops each server before the next one starts - two 31B servers must never be
# resident on 4x L4 at the same time. After the cell, the main cell can still
# start normally on 8000. For the scored/submission run, skip this cell: it
# costs about 15 minutes of GPU time.
#
# REQUIRES A GPU ACCELERATOR. With "Accelerator: None" vLLM dies at config
# construction with "Failed to infer device type" and no KV number can ever be
# produced, because the KV budget is a property of device memory. On a CPU-only
# session the cell now skips both vLLM starts and runs only the GPU-free half
# (adapter plumbing + the sample lora_B no-op check), then says so in the verdict.
#
# Run A: today's bundle, no adapter files.
# Run B: a copy of the working submission with the sample adapters placed in
#        adapters/main_lora/ and the `adapter:` line enabled in agent.yaml.
# For each run it reports:
#   - the vLLM "GPU KV cache size" line, read from a server log file or from
#     server attributes, and the /metrics fallback num_gpu_blocks*block_size;
#   - the configured and served max_model_len;
#   - whether the sample adapter's lora_B weights are all zero (the wheelhouse
#     sample adapters are documented no-ops until v23; if they are zero, run B
#     only measures the deployment cost, not any behaviour change).
#
# Needs from earlier cells: AGENT_DIR (the working submission copy). TARGET_MODEL
# and TARGET_MODEL_PATH are re-derived here so the cell can run standalone.
import json
import re
import shutil
import struct
import subprocess
import time
import urllib.request
from pathlib import Path

import torch
from adk_submission import VllmConfig, VllmServer, discover_adapters
from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS

WORKING_DIR = Path('/kaggle/working')
DATA_DIR = Path('/kaggle/input/competitions/gemma-4-developer-agent')
MODEL_PATH = Path('/kaggle/input/models/google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2')
SAMPLE_ADAPTER_DIR = DATA_DIR / 'sample_submission' / 'adapters' / 'main_lora'
PROBE_SUB = WORKING_DIR / 'kv_probe_submission'
AGENT_DIR = Path(globals().get('AGENT_DIR', WORKING_DIR / 'submission'))

PORTS = {'base': 8111, 'adapter': 8112}
PROMPT_TOKENS = (10000, 30000)  # this agent's prompts, from trace metrics


def manifest_names(manifest):
    """Adapter names from an AdapterManifest, a plain dict, or an iterable.

    `discover_adapters` returns AdapterManifest(adapters={name: AdapterInfo}),
    which is not itself iterable - `list(manifest)` raises TypeError.
    """
    if not manifest:
        return []
    adapters = getattr(manifest, 'adapters', None)
    if isinstance(adapters, dict):
        return list(adapters)
    if isinstance(manifest, dict):
        return list(manifest)
    try:
        return [getattr(a, 'name', str(a)) for a in manifest]
    except TypeError:
        return [str(manifest)]


def make_config(port):
    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 1
    return VllmConfig(
        model=str(MODEL_PATH),
        port=port,
        host='127.0.0.1',
        tool_call_parser='gemma4',
        reasoning_parser='gemma4',
        max_model_len=32768,
        dtype='bfloat16' if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else 'auto',
        gpu_memory_utilization=0.90,
        enable_auto_tool_choice=True,
        enable_lora=True,
        max_loras=8,
        max_lora_rank=128,
        tensor_parallel_size=4 if gpu_count >= 4 else (2 if gpu_count >= 2 else 1),
        startup_timeout=60 * 20,
    )


def make_adapter_submission():
    """Copy the working submission, add the sample adapters, enable adapter:."""
    if PROBE_SUB.exists():
        shutil.rmtree(PROBE_SUB)
    shutil.copytree(AGENT_DIR, PROBE_SUB)
    dest = PROBE_SUB / 'adapters' / 'main_lora'
    dest.mkdir(parents=True, exist_ok=True)
    copied = []
    for f in sorted(SAMPLE_ADAPTER_DIR.glob('*')):
        shutil.copy2(f, dest / f.name)
        copied.append(f.name)
    yml = PROBE_SUB / 'agent.yaml'
    text = yml.read_text(encoding='utf-8')
    text = re.sub(r'(?m)^\s*#\s*adapter:\s*main_lora.*$', 'adapter: main_lora', text, count=1)
    yml.write_text(text, encoding='utf-8')
    line = next((l.strip() for l in text.splitlines() if l.strip().startswith('adapter:')), '(none)')
    print(f'  probe submission: {PROBE_SUB} (adapters: {copied}, {line})')
    return PROBE_SUB


def safetensors_lora_b_report(path):
    """Check whether the sample adapter's lora_B tensors are all zero."""
    try:
        data = path.read_bytes()
        header_len = struct.unpack('<Q', data[:8])[0]
        header = json.loads(data[8 : 8 + header_len])
        blob = data[8 + header_len :]
        out = {}
        for name, info in header.items():
            if 'lora_B' not in name:
                continue
            start, end = info['data_offsets']
            raw = blob[start:end]
            if info['dtype'] == 'BF16':
                words = struct.unpack(f'<{len(raw) // 2}H', raw)
                floats = [struct.unpack('<f', struct.pack('<I', w << 16))[0] for w in words]
                out[name] = 'ALL ZERO' if not any(floats) else f'NONZERO (max {max(abs(x) for x in floats):.4g})'
            else:
                out[name] = f"{info['dtype']} (not checked)"
        return out
    except Exception as exc:  # noqa: BLE001 - diagnostic cell
        return {str(path): f'could not read: {exc!r}'}


def find_log_texts(server, before):
    """Texts that may contain the vLLM startup log with the KV cache line."""
    texts = []
    for attr in ('log_file', 'log_path', 'logfile', 'logs', 'stdout_path', 'stderr_path', 'log'):
        value = getattr(server, attr, None)
        if isinstance(value, (str, Path)) and Path(value).exists():
            texts.append((f'server.{attr}={value}', Path(value).read_text(encoding='utf-8', errors='replace')))
        elif isinstance(value, str) and value:
            texts.append((f'server.{attr}', value))
    patterns = ['*.log', '*/*.log', 'vllm*.txt', '*.txt']
    candidates = []
    for pat in patterns:
        candidates += list(WORKING_DIR.glob(pat)) + list(Path('/tmp').glob(pat))
    for path in candidates:
        try:
            mtime = path.stat().st_mtime
        except OSError:
            continue
        if str(path) not in before or mtime > before.get(str(path), 0):
            texts.append((str(path), path.read_text(encoding='utf-8', errors='replace')))
    return texts


def kv_from_text(text):
    m = re.search(r'GPU KV cache size:\s*([\d,]+)\s*tokens', text)
    return int(m.group(1).replace(',', '')) if m else None


def kv_from_metrics(port):
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{port}/metrics', timeout=5) as resp:
            body = resp.read().decode('utf-8', 'replace')
    except Exception as exc:  # noqa: BLE001
        return None, f'metrics unavailable: {exc}'
    m = re.search(r'vllm:cache_config_info\{([^}]*)\}', body)
    if not m:
        return None, 'no vllm:cache_config_info metric'
    labels = dict(re.findall(r'(\w+)="([^"]*)"', m.group(1)))
    blocks = int(labels.get('num_gpu_blocks', 0) or 0)
    block_size = int(labels.get('block_size', 0) or 0)
    if blocks and block_size:
        return blocks * block_size, f'num_gpu_blocks={blocks} x block_size={block_size}'
    return None, f'labels={labels}'


def served_max_model_len(port):
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/models', timeout=5) as resp:
            payload = json.loads(resp.read().decode('utf-8', 'replace'))
        for item in payload.get('data', []):
            if item.get('max_model_len'):
                return item['max_model_len']
    except Exception:
        pass
    return None


def stop_server(server, port):
    for method in ('stop', 'shutdown', 'close', 'terminate', 'kill'):
        fn = getattr(server, method, None)
        if callable(fn):
            try:
                fn()
                print(f'  stopped via server.{method}()')
                break
            except Exception as exc:  # noqa: BLE001
                print(f'  server.{method}() failed: {exc!r}')
    for _ in range(90):
        try:
            urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/models', timeout=2)
            time.sleep(2)
        except Exception:
            return True
    subprocess.run(['pkill', '-f', f'--port {port}'], check=False)
    time.sleep(5)
    print('  port did not close cleanly; sent pkill')
    return False


def snapshot_logs():
    out = {}
    for pat in ('*.log', '*/*.log', 'vllm*.txt', '*.txt'):
        for path in list(WORKING_DIR.glob(pat)) + list(Path('/tmp').glob(pat)):
            try:
                out[str(path)] = path.stat().st_mtime
            except OSError:
                pass
    return out


def measure(label, port, adapter_manifest):
    names = manifest_names(adapter_manifest)
    print(f'\n== Run {label}: port {port}, adapters={names or "none"} ==')
    before = snapshot_logs()
    row = {'label': label, 'port': port, 'manifest': names,
           'configured_max_model_len': 32768, 'kv_tokens': None, 'kv_source': 'not found'}
    server = None
    started = time.time()
    try:
        server = VllmServer(make_config(port), adapter_manifest=adapter_manifest)
        server.start()
        row['start_seconds'] = round(time.time() - started, 1)
        row['served_max_model_len'] = served_max_model_len(port)
        print(f'  started in {row["start_seconds"]}s '
              f'(served max_model_len={row["served_max_model_len"]})')
        found = []
        for source, text in find_log_texts(server, before):
            value = kv_from_text(text)
            if value is not None:
                found.append((source, value))
        if found:
            row['kv_source'], row['kv_tokens'] = found[0]
        else:
            value, detail = kv_from_metrics(port)
            row['kv_tokens'], row['kv_source'] = value, f'/metrics {detail}'
        print(f'  KV cache: {row["kv_tokens"]} tokens ({row["kv_source"]})')
    except Exception as exc:  # noqa: BLE001
        row['error'] = repr(exc)
        print(f'  RUN FAILED: {exc!r}')
    finally:
        if server is not None:
            stop_server(server, port)
    return row


print('Gate 1: starting vLLM twice (about 15 minutes total).')
adapter_sub = make_adapter_submission()
adapter_manifest = discover_adapters(str(adapter_sub), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
print('discovered adapter manifest:', adapter_manifest)

GPU_COUNT = torch.cuda.device_count() if torch.cuda.is_available() else 0
if GPU_COUNT == 0:
    print('\n== No GPU on this session: Gate 1 cannot be measured ==')
    print('  vLLM exits with "Failed to infer device type" before it can report a KV cache,')
    print('  and the LoRA KV budget is a property of device memory, so a CPU kernel cannot')
    print('  answer it. Set Settings -> Accelerator to a GPU (nvidiaL4 for this competition),')
    print('  restart the session, then re-run this cell. The GPU-free half below still checks')
    print('  the adapter plumbing and the sample lora_B no-op check.\n')
    rows = []
else:
    rows = [measure('base (today\'s bundle)', PORTS['base'], [])]
    rows.append(measure('with sample adapter', PORTS['adapter'], adapter_manifest))

print('\n== Gate 1 results ==')
if rows:
    for row in rows:
        print(f"  {row['label']}: kv_tokens={row['kv_tokens']} ({row['kv_source']}), "
              f"configured/served max_model_len={row['configured_max_model_len']}/{row.get('served_max_model_len')}, "
              f"start={row.get('start_seconds')}s" + (f", error={row['error']}" if row.get('error') else ''))
else:
    print('  (no runs: this session has no GPU)')

for f in sorted(SAMPLE_ADAPTER_DIR.glob('*.safetensors')):
    print(f'\nno-op check {f.name}:')
    for name, verdict in safetensors_lora_b_report(f).items():
        print(f'  {name}: {verdict}')

print('\n== Verdict ==')
if not rows:
    probe_names = manifest_names(adapter_manifest)
    print('Gate 1 NOT measured: no GPU device in this session (vLLM cannot start without one).')
    print('  What this GPU-free run did establish:')
    print(f'    - the probe submission was built at {PROBE_SUB}, adapters={", adapters/".join(probe_names) or "(none)"};')
    print(f'    - discover_adapters found {probe_names} (rank/size printed above);')
    print('    - the sample lora_B no-op check is printed above (all-zero means the wheelhouse')
    print('      sample adapters cannot change behaviour, so they only ever measure cost).')
    print('  Re-run this cell in a GPU session to get the two KV numbers.')
else:
    base_kv = rows[0]['kv_tokens']
    adapter_kv = rows[1]['kv_tokens'] if len(rows) > 1 else None
    if base_kv and adapter_kv:
        ratio = adapter_kv / base_kv
        print(f'KV cache {base_kv} -> {adapter_kv} tokens ({ratio:.0%} of base).')
        if adapter_kv < PROMPT_TOKENS[0]:
            print(f'This agent sends roughly {PROMPT_TOKENS[0]}-{PROMPT_TOKENS[1]} tokens per call, so a rank-128 '
                  f'LoRA slot set at {adapter_kv} KV tokens CANNOT serve the main agent on this host. '
                  'Options: analyzer-only adapter, smaller max_lora_rank/max_loras, or a longer-context host.')
        elif ratio > 0.9:
            print('The adapter barely changes the KV cache; a main-agent adapter is deployable in principle. '
                  'Next: prove the adapter changes behaviour (the sample weights above are the no-op check).')
        else:
            print('Intermediate drop: compare against the 10-30k-token prompt range before deciding.')
    elif not manifest_names(adapter_manifest):
        print('No adapter was discovered under the probe submission; run B did not test LoRA at all.')
    else:
        print('One run did not report a KV cache size; read the per-run sources above (a failed start is a '
              'Gate-1 answer too).')

shutil.rmtree(PROBE_SUB, ignore_errors=True)
print('\nDone. The main vLLM cell can now start on port 8000.')
```

## Cell C - Preserve previous results

- **Where it goes:** Right BEFORE the eval cell, and only if a `results/` folder from an earlier run already exists in this session.
- **New or replaces:** New cell - add it.
- **When to run:** Optional.
- **What it does:** The eval always writes to `/kaggle/working/results`, so this moves an existing folder aside to `/kaggle/working/results_<ITER>` so you can compare runs. On a fresh session there is nothing to move and it just prints that.

```python
# Run on Kaggle right BEFORE the eval cell ("## 5. Run Phase 1 ..."), only when a
# results/ folder from an earlier run exists in this same session.
# The eval cell always writes to /kaggle/working/results, so this keeps the
# previous traces for comparison. On a fresh session there is nothing to move.
import shutil
from pathlib import Path

OLD = Path("/kaggle/working/results")
ITER = "iter0"  # change to iter1, iter2, ... for later runs

if OLD.exists():
    dest = Path(f"/kaggle/working/results_{ITER}")
    if dest.exists():
        shutil.rmtree(dest)
    shutil.move(str(OLD), str(dest))
    print("Moved previous results to", dest)
else:
    print("No previous results/ folder; nothing to move.")
```

## Cell D - Eval cell - the one that actually runs the agent

- **Where it goes:** At the `## 5. Run Phase 1 Inference and Phase 2 Verification` markdown.
- **New or replaces:** REPLACES the stock eval cell.
- **When to run:** Every scored run.
- **What it does:** This is the cell that runs your agent on the tasks. It REPLACES the original cell (the one that starts with `import asyncio`). It adds: checkpointing each finished task to disk so a crash does not lose work, saving the outcome of EVERY task, and the built-in `[src-fix]` sandbox patch that makes src-layout repos import the workspace source instead of the released wheels. `RUN_TAG` is already set to `iter9`.

```python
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
# reports the read-only competition copy. Every run prints [src-fix] lines;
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
            new_text, count = pattern.subn(
                lambda m: replacement.replace('@INDENT@', m.group('indent')).replace('@LHS@', m.group('lhs')),
                text,
            )
            if count == 0:
                snippet = [ln.strip() for ln in text.splitlines() if 'workspace_paths.pth' in ln or 'write_text' in ln][:3]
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
```

## Cell E - Diagnostics cell

- **Where it goes:** After the eval cell finishes.
- **New or replaces:** REPLACES the stock last cell.
- **When to run:** Every run (free - it only reads files already on disk).
- **What it does:** Prints a per-task table (resolved / exit code / time), the `[src-fix]` report, and the prompt capture, so you can see WHY each task failed. It REPLACES the original last cell (the one that starts with `RESULTS_DIR = WORKING_DIR / 'results'`).

```python
# Diagnostic cell. In the Kaggle notebook it REPLACES the last cell (the one that
# starts with `RESULTS_DIR = WORKING_DIR / 'results'`). Run it after the eval cell.
# Reads only files already on disk, so it does not spend quota.
#
# Needs from earlier cells: WORKING_DIR, and `predictions` (list of dicts built
# by the eval cell) for the patch printout.
import glob
import re
import json
import os
from collections import Counter
from pathlib import Path

RESULTS_DIR = str(Path(WORKING_DIR) / "results")  # noqa: F821


def trunc(x, n=200):
    s = x if isinstance(x, str) else json.dumps(x, default=str)
    s = s.replace("\n", " | ")
    return s if len(s) <= n else s[:n] + f"... [+{len(s) - n}]"


# Iteration 8 checks: a patch that deletes import lines or touches test files can
# never help (hard rules 12-13), so both are counted and flagged.
TEST_PATH_RE = re.compile(r"(^|/)(tests?/)|(^|/)test_[^/]*\.py$|(^|/)conftest\.py$|(^|/)pytest\.ini$")
# Iteration 9: hard rule 16 asks for one `python3 -c "import <module>"` smoke
# test after the edits; the count says whether that step happened at all.
SMOKE_RE = re.compile(r"-c.{0,8}\b(from|import)\b")


def patch_stats(patch):
    """Line counts plus the iteration-8 checks: deleted imports, test-file paths."""
    added = removed = deleted_imports = 0
    touches_tests = False
    for ln in (patch or "").splitlines():
        if ln.startswith("+++") or ln.startswith("---"):
            path = ln[4:].strip()
            if TEST_PATH_RE.search(path):
                touches_tests = True
            continue
        if ln.startswith("+"):
            added += 1
        elif ln.startswith("-"):
            removed += 1
            body = ln[1:].lstrip()
            if body.startswith("import ") or body.startswith("from "):
                deleted_imports += 1
    return added, removed, deleted_imports, touches_tests


print("=" * 90)
smokes_by_task = {}
print(f"{'task':<18}{'steps':>6}{'calls':>7}{'edit_fail':>10}{'cmd_err':>8}"
      f"{'dup_calls':>10}{'repeat_run':>11}{'edits':>7}{'git_reset':>10}"
      f"{'submitted':>10}{'tokens':>10}")

for path in sorted(glob.glob(f"{RESULTS_DIR}/traces/*.json")):
    t = json.load(open(path))
    steps = t["steps"]
    calls = Counter()
    edit_fail = cmd_err = git_reset = 0
    sigs = Counter()
    seq = []
    submitted = False
    failed_previews = []
    malformed = empty_search = 0
    first_edit = None
    read_calls = test_edits = call_no = 0
    import_smokes = 0
    for s in steps:
        for tc in s.get("tool_calls") or []:
            name = tc.get("function_name") or tc.get("name")
            args = tc.get("arguments") or tc.get("args") or {}
            calls[name] += 1
            call_no += 1
            sig = (name, json.dumps(args, sort_keys=True, default=str))
            sigs[sig] += 1
            seq.append(sig)
            if name == "submit_patch":
                submitted = True
            if name == "read_file":
                read_calls += 1
            if name in ("edit_file", "write_file"):
                if first_edit is None:
                    first_edit = call_no
                target = ""
                if isinstance(args, dict):
                    target = str(args.get("filepath") or args.get("file_path") or args.get("path") or "")
                if TEST_PATH_RE.search(target):
                    test_edits += 1
            cmd = json.dumps(args, default=str)
            if name == "run_command" and SMOKE_RE.search(cmd):
                import_smokes += 1
            if name == "run_command" and any(
                k in cmd for k in ("git checkout", "git reset", "git stash", "git clean")
            ):
                git_reset += 1
        obs = s.get("observation")
        if obs:
            blob = json.dumps(obs, default=str)
            if "FileEditError" in blob:
                edit_fail += blob.count("FileEditError")
                for tc in s.get("tool_calls") or []:
                    if (tc.get("function_name") or tc.get("name")) == "edit_file":
                        a = tc.get("arguments") or tc.get("args") or {}
                        failed_previews.append(trunc(a.get("old_string", ""), 110))
            malformed += blob.count("mandatory input parameters")
            empty_search += len(re.findall(r'results\\*"\s*:\s*\[\]', blob))
            if "CommandError" in blob:
                cmd_err += blob.count("CommandError")
    dup = sum(v - 1 for v in sigs.values() if v > 1)
    # Longest run of the SAME call back to back: iteration 5's failure shape was
    # a verbatim repeat storm (40 identical greps, 38 identical failed edits),
    # so the streak matters more than the total duplicate count.
    run = best_run = 0
    best_sig = None
    for i, sig in enumerate(seq):
        run = run + 1 if i and sig == seq[i - 1] else 1
        if run > best_run:
            best_run, best_sig = run, sig
    edits = calls.get("edit_file", 0) + calls.get("write_file", 0)
    top_sig, top_n = sigs.most_common(1)[0] if sigs else ((None, None), 0)
    fm = t.get("final_metrics", {})
    name = os.path.basename(path).replace("trace_", "").replace(".json", "")
    smokes_by_task[name] = import_smokes
    print(f"{name:<18}{len(steps):>6}{sum(calls.values()):>7}{edit_fail:>10}{cmd_err:>8}"
          f"{dup:>10}{best_run:>11}{edits:>7}{git_reset:>10}{str(submitted):>10}"
          f"{fm.get('total_tokens', 0):>10}")
    print("   tool mix:", dict(calls))
    print(f"   first edit at call: {first_edit} | read_file calls: {read_calls} "
          f"| test-file edits: {test_edits} | import smoke tests: {import_smokes}")
    if best_run > 2 and best_sig:
        print(f"   REPEAT STORM: {best_run} x the same call -> "
              f"{trunc(best_sig[0] + ' ' + best_sig[1], 150)}")
    if top_n > 2 and top_sig[0]:
        print(f"   most repeated call: {top_n} x {trunc(top_sig[0] + ' ' + top_sig[1], 150)}")
    if edits == 0:
        print("   NO EDIT ATTEMPTED -> empty patch unless run_command wrote the fix")
    print("   analyzer prompt loaded ([analyzer v5] seen in trace):", "[analyzer v5]" in json.dumps(t, default=str))
    print(f"   MALFORMED tool calls (missing required args): {malformed} | EMPTY search_similar_code results: {empty_search}")
    for pv in failed_previews[:4]:
        print("   failed edit old_string:", pv)
    if len(failed_previews) > 4:
        print(f"   ... and {len(failed_previews) - 4} more failed edits")

print("=" * 90)

# Per-task outcome from the checkpoint files written by the eval cell
details_dir = None
try:
    details_dir = Path(WORKING_DIR) / f"eval_details_{RUN_TAG}"  # noqa: F821
except NameError:
    cands = sorted(Path(WORKING_DIR).glob("eval_details_*"), key=os.path.getmtime)  # noqa: F821
    details_dir = cands[-1] if cands else None

if details_dir and details_dir.exists():
    rows = [json.loads(p.read_text()) for p in sorted(details_dir.glob("*.json"))]
    print(f"\nOutcome per task ({details_dir.name})")
    for r in rows:
        calls = r["tool_calls"]
        # ~13 s per model call is the real constraint in iterations 6-7: the
        # 4-minute cap allows about 18 decisive calls, so s/call decides how
        # much of the task the agent can see.
        spc = r["duration_seconds"] / calls if calls else 0.0
        added, removed, deleted_imports, touches_tests = patch_stats(r.get("patch"))
        flags = ""
        if removed > 40:
            flags += "  <-- WHOLE-FILE REWRITE?"
        if deleted_imports:
            flags += f"  <-- {deleted_imports} IMPORT LINES DELETED"
        if touches_tests:
            flags += "  <-- PATCH TOUCHES TEST FILES"
        if "Failed to apply test_patch" in (r.get("error_message") or ""):
            flags += "  <-- HARNESS-BLOCKED (test_patch)"
        if smokes_by_task and (r.get("patch") or "").strip() and not smokes_by_task.get(r["id"]):
            flags += "  <-- NO IMPORT SMOKE TEST (rule 16)"
        print(f"  {r['id']:<22} resolved={r['resolved']!s:<6} exit={r['exit_code']!s:<4} "
              f"calls={calls!s:<4} {spc:>4.1f}s/call patch_chars={len(r['patch']):<7} "
              f"+{added}/-{removed:<5} {r['duration_seconds']:.0f}s "
              f"{r['error_message'][:60]}{flags}")
    print(f"\nResolved {sum(r['resolved'] for r in rows)}/{len(rows)}")
    mean_s = sum(r["duration_seconds"] for r in rows) / len(rows)
    worst_s = max(r["duration_seconds"] for r in rows)
    # ~120 hidden tasks run one after another inside a 12-hour limit; add ~60 s/task
    # for sandbox setup and verification. Local GPU speed may differ from 4x L4.
    proj_h = (mean_s + 60) * 120 / 3600
    print(f"Mean agent time {mean_s:.0f}s, slowest {worst_s:.0f}s -> projected full run "
          f"~{proj_h:.1f} h for 120 tasks (limit 12 h; local GPU may differ from 4x L4)")
    timeouts = sum(1 for r in rows if "timeout" in (r.get("error_message") or "").lower())
    empties = sum(1 for r in rows if not (r.get("patch") or "").strip())
    empty_timeouts = sum(1 for r in rows if "timeout" in (r.get("error_message") or "").lower()
                         and not (r.get("patch") or "").strip())
    rewrites = sum(1 for r in rows if patch_stats(r.get("patch"))[1] > 40)
    blocked = sum(1 for r in rows
                  if "Failed to apply test_patch" in (r.get("error_message") or ""))
    deleted_imp = sum(patch_stats(r.get("patch"))[2] for r in rows)
    test_touch = sum(1 for r in rows if patch_stats(r.get("patch"))[3])
    total_calls = sum(r["tool_calls"] for r in rows)
    print(f"Timeouts: {timeouts}/{len(rows)} | empty patches: {empties}/{len(rows)} "
          f"(all of them timeouts: {empty_timeouts}) | patches deleting >40 lines: {rewrites} "
          f"| patches deleting imports: {deleted_imp} | patches touching tests: {test_touch} "
          f"| harness-blocked test_patch: {blocked}")
    if total_calls:
        print(f"Mean {mean_s / total_calls * len(rows):.1f}s per model call "
              f"({total_calls} calls in {sum(r['duration_seconds'] for r in rows):.0f}s total)")
    try:  # set by the eval cell; shows the worst case the shipped cap allows
        cap = float(max_time_minutes) * 60  # noqa: F821
        print(f"Worst case at the {max_time_minutes:g}-min cap: "  # noqa: F821
              f"({cap:.0f} + 60) * 120 / 3600 = {(cap + 60) * 120 / 3600:.1f} h")
    except NameError:
        pass
    for r in rows:
        if not r["resolved"]:
            print("\n" + "-" * 90)
            print(f"{r['id']} (not resolved) test_output tail:")
            to = r["test_output"]
            print((to if len(to) <= 3000 else to[:1200] + "\n...[snipped]...\n" + to[-1800:]) or "(no test output)")
            print(f"--- patch ---\n{r['patch'][:1500] or '(EMPTY PREDICTION)'}")
else:
    print("No eval_details_* folder found; run the new eval cell first.")

# Iteration 9 probe: the subprocess sandbox grades src-layout repos against the
# released wheels (its venv has no pip and the workspace .pth lands after
# site-packages), so httpx/requests scores stay unreadable. Print what the
# installed sandbox module exposes so the next iteration can patch the path
# injection instead of guessing at it.
try:
    import inspect as _inspect
    import swegemma.sandbox.subprocess as _sb
    print("\nSandbox path-injection symbols:",
          [n for n in dir(_sb) if any(k in n.lower() for k in ("pth", "path", "fast", "site"))])
    for _fn in ("execute_fast_path", "_write_pth", "write_pth"):
        if hasattr(_sb, _fn):
            print(f"--- {_fn} (first 40 lines) ---")
            print("\n".join(_inspect.getsource(getattr(_sb, _fn)).splitlines()[:40]))
            break
except Exception as exc:
    print("\nSandbox probe failed:", exc)
# Iteration 9 extension: did the eval cell's src-layout fix take? PATCHED means
# the sandbox venv now prefers the workspace source over the released wheels,
# so httpx/requests scores from this run can be trusted.
_report = globals().get("SRC_FIX_REPORT")
if _report is not None:
    print("\n[src-fix report]")
    for _line in _report:
        print("  ", _line)
    if not any(str(_l).startswith("PATCHED") for _l in _report):
        print("   -> no PATCHED line: src-layout tasks are still wheel confounded this run")
else:
    print("\n[src-fix report] not available; run the eval cell in this session first")

# Iteration 9 extension: capture the exact build_agent_prompt text so
# training/export_sft.py can replace its RECONSTRUCTED standard-instructions
# section with the real wording. The Phase 1 transcript holds it verbatim.
_logs = sorted(Path(WORKING_DIR).glob("results/logs/*.log"))  # noqa: F821
if _logs:
    _txt = _logs[0].read_text(encoding="utf-8", errors="replace")
    _at = _txt.find("You are evaluating a software engineering task")
    print(f"\n[prompt capture] from {_logs[0].name} (marker at {_at}):")
    if _at >= 0:
        print(_txt[_at:_at + 5000])
    else:
        print(_txt[:3500])
else:
    print("\n[prompt capture] no results/logs/*.log found")
```
