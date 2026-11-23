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
| **F** | Train the LoRA adapter (stage 1 SFT) | New cell. | Only when you want to train - its own GPU session, never the scored one. |
| **P** | Probe - the shape of the key that reaches SDPA | New cell. | Temporary. Only after Cell F fails inside training, in that same session. |
| **Q** | Check an adapter you already trained | New cell. | Any time - after Cell F's `[6/6]`, or in a later session with the adapter attached. No GPU, seconds. |
| **R** | Set up the working bundle, then set the arm | New cell. Paste it right after the cell that copies the Dataset, or instead of it. | Every session, BEFORE Cell A. Set `ARM` for arm A or arm B. |

## Cell A - Verify the submission bundle and harness versions

- **Where it goes:** Right AFTER the cell that copies the Dataset into `/kaggle/working/submission`.
- **New or replaces:** New cell - add it.
- **When to run:** Every session (it is fast and needs no GPU).
- **What it does:** Checks that the bundle you copied is really the iteration-9 tree (it asserts the pace block in `system.md` and the 4.5-minute cap in `eval_config.yaml`), then prints the harness versions. If an assert fails, the Kaggle Dataset version is stale and you must re-upload it. Plain `yaml.safe_load` cannot parse the harness's `!include` tag, so this cell resolves those includes itself.

```python
# Run on Kaggle right after the cell that copies the Dataset into /kaggle/working/submission.
# Confirms the working copy is the expected adapter bundle and prints harness versions.
# If an assert fails, the mounted Dataset version is stale or incomplete.
#
# The agent configs use the harness's non-standard `!include` tag. Plain
# yaml.safe_load has no constructor for it ("could not determine a constructor
# for the tag '!include'"), so this cell resolves includes itself.
import hashlib
import json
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

# The pins below are the reason a stale mount fails loudly instead of quietly
# serving the last bundle. They move with an intentional prompt edit - never
# away: a bundle that lost a rule that a failed run paid for is the bug.
assert "## Hard limits" in system_flat, "system.md is the OLD version"
assert "## Pace: spend the clock like this" in system_flat, (
    "system.md pace block is not at the top"
)
assert "{problem_description}" in system_flat, "system.md lost the repeated issue"
assert "mandatory input parameters" in system_flat, "system.md lacks the malformed-call rule"
assert "means your call lost an argument" in system_flat, (
    "system.md rule 8 no longer says a malformed call lost an argument"
)
assert "never more than once" in system_flat, (
    "system.md rule 8 has no single-retry limit"
)
assert "drop that edit and make a different one" in system_flat, (
    "system.md rule 7 has no escape from a repeatedly failing anchor"
)
# v30: the budget in the prompt must equal the budget in eval_config.yaml - a
# bundle whose prompt still says 20 calls paces to 20 calls while the clock runs
# to 28, which is exactly the mismatch that produced the v29 empties.
assert "28 tool calls" in system_flat, "system.md pace is not calibrated to the real call budget"
system_bytes = (AGENT_DIR / "prompts/system.md").read_bytes()
print(
    f"system.md: {len(system_bytes)} B sha256 "
    f"{hashlib.sha256(system_bytes).hexdigest()[:16]} - a stale mount prints an older size here"
)
assert "28 tool calls" in system_flat and "20 tool calls" not in system_flat, (
    "system.md still carries the retired 20-call budget"
)
# v40: a stale dataset pin is the one failure that scores the wrong bundle
# without an error anywhere - the run completes, the patch is graded, and the
# score belongs to the previous prompt. Pin the bytes so a stale mount stops
# the session before vLLM starts (a notebook error costs no submission quota).
assert system_bytes.startswith(b"You are an autonomous software engineering agent"), (
    "system.md does not start with the harness instruction - wrong file"
)
# v43: the 8,444-byte v30 body is back. The v42 prune (6,816 B) scored 0.13
# (row 19), 2.4 tasks under row 18's 0.17 on the same budget and sampler, so the
# deletion was not free - and this body is still the only text that has ever
# scored above 0.15 (0.17 on rows 7, 15 and 18). One knob moves against row 18:
# the first-edit milestone 4-6 -> 3-4 (locate 1-3 -> 1-2), because the v40/v41
# traces land the first edit at a median of call 10.5 and four tasks ended on the
# clock still reading.
V43_SYSTEM_SHA256 = "6736d4cd99074bf7c3bab5e4c2d2df0d29a0a8c1518a1e8958a10a076132609b"
assert hashlib.sha256(system_bytes).hexdigest() == V43_SYSTEM_SHA256, (
    "the mounted prompts/system.md is not the v43 text: expected sha256 "
    f"{V43_SYSTEM_SHA256[:16]}, got {hashlib.sha256(system_bytes).hexdigest()[:16]} "
    f"({len(system_bytes)} B). The attached gemma4-devagent-submission version is "
    "stale - select the 2026-11-23 version (8,444 B system.md) in the Data panel, "
    "rerun Cell R, then run this cell again."
)
assert "budget_warning" in system_flat, "system.md does not name the harness budget_warning field"
# v33: the warning is not a call-10 signal. The 2026-11-11 traces show the
# field reading "Only 8 tool call(s) remaining (20/28 used)", so a prompt that
# promised it from call 10 taught the agent to wait for a receipt that lands
# with two thirds of the clock spent.
# v40: the prompt is the v30 text - the only one that ever scored 0.17, and it
# did it twice on byte-identical bundles (57962857, 58417309) - with the call cap
# raised 28 -> 34 and the milestones re-timed so the extra six calls are
# reachable. The test-loop prose the 2026-11-12 census bought is gone with it: at
# 28 calls it raised the local pytest rate 0 -> 9 and still scored 0.15 (v37), so
# it was not the lever.
assert "calls 7-16, verify" in system_flat, (
    "system.md pace is not scaled to the 34-call budget"
)
assert "From call 10" in system_flat, (
    "system.md promises the budget_warning earlier than the harness sends it: at "
    "34 calls the field first appears at call 24 (tool_calls >= 20 and remaining "
    "<= 10), and the v33 traces show an agent waiting for a receipt that never came"
)
# v41 pacing: the v30 text verbatim, which is the 0.17/0.15 schedule - first
# edit by call 6, `budget_warning` from call 10, submit by call 22 of 28. The
# 34-call retiming v40 shipped scored 0.12; six extra calls did not buy a task.
assert "calls 1-2, locate" in system_flat, "system.md does not shorten the locate window"
assert "calls 3-4, first edit" in system_flat, "system.md lacks the call-4 first-edit milestone"
assert "by call 22" in system_flat, "system.md lacks the submit-by-call-22 milestone"
assert "136 seconds" in system_flat, "system.md pace lacks the measured burst cost"
assert "15.6 s" not in system_flat, "system.md still quotes the retracted 15.6 s per-call average"
assert "No heredocs and no scratch scripts" in system_flat, "system.md lacks the no-heredoc rule"
assert "reproduction script you leave behind" not in system_flat
assert "anything you create inside `/workspace` lands in the patch" in system_flat, (
    "system.md rule 10 no longer says a scratch file lands in the patch"
)
assert "run_skill_script" not in system_flat, "system.md still tells the agent to call the unused skill"
assert "Never edit test files or runner configuration" in system_flat, "system.md lacks the test-file rule"
assert "Never delete imports or definitions" in system_flat, "system.md lacks the defer-not-delete rule"
assert "count uses outside import lines" in system_flat, "system.md rule 2 lacks the grep-the-name check"
assert "define the fix in that class" in system_flat, "system.md rule 3 lacks the inherited-method recipe"
assert "Fix the object that owns the wrong behavior" in system_flat, "system.md lacks the fix-the-named-object rule"
assert "Docs tasks edit the example, not the prose" in system_flat, "system.md lacks the docs_src rule"
assert "Never read a path you already read" in system_flat, "system.md lacks the read-cap rule"
assert "Smoke-test the import" in system_flat, "system.md lacks the import smoke test"
assert "sed -n 'X,Yp'" in system_flat, "system.md lacks the truncated-read anchor rule"
assert "[analyzer v5]" in analyzer_flat, "analyzer.md is not the v5 version"
assert "{problem_description}" in analyzer_flat

sampling = load_yaml("configs/sampling.yaml")
assert sampling["max_output_tokens"] == 6144, (
    f"max_output_tokens is not the pinned 6144: {sampling['max_output_tokens']} - "
    "8192 is the v30 value that turned a 24,577-token prompt into a 32,769-token "
    "request and lost fastapi_15280 to ContextWindowExceededError, and a stale "
    "dataset version still carries it"
)
assert sampling["temperature"] == 0.4, (
    f"temperature is not the pinned 0.4: {sampling['temperature']} - 0.2 is the value every submission up to v40 shipped"
)
assert sampling["thinking_config"]["include_thoughts"] is True, "thinking must stay ON (iter 5 loops)"
# v30: back to 4096. The 1536 cap was measured on 2026-11-02 and did not pay -
# it cut the largest step from 4136 to 1988 tokens while total agent time rose
# and resolved fell 2/10 -> 1/10; the hidden score fell 0.12 -> 0.08. A public
# in-place cut 4096 -> 1024 cost 0.18 -> 0.15, so this pin guards the direction
# of the change: reasoning budget is bought back, not trimmed.
assert sampling["thinking_config"]["thinking_budget"] == 4096, (
    f"thinking budget is not the pinned 4096: {sampling['thinking_config']} - a "
    "stale dataset version still carries the v29 1536 cap"
)

ev = load_yaml("eval_config.yaml")["evaluation"]
# The 12 h wall: 120 tasks * 5.5 min = 11.0 h of task time, leaving ~1 h for
# model start and packaging. 8 min would be 16 h if every task used it.
assert ev["max_time_minutes"] == 5.5, f"per-task cap is not the pinned 5.5-minute value: {ev}"
assert ev["max_time_minutes"] * 120 / 60 <= 11.0, (
    f"120 tasks at this cap break the 12 h wall: {ev}"
)
# The call cap must expire BEFORE the clock at the public per-call calibration
# (8.68 s on 4x L4; 9.8-10.6 s measured on our v40 traces): 28 * 8.68 = 243 s < 330 s. If this ever inverts, the clock
# kills tasks mid-edit again, which is how 3-5 of every 10 lost their patch.
assert ev["max_tool_calls"] == 28, f"tool-call cap is not the pinned 28: {ev}"
assert ev["max_tool_calls"] * 8.68 < ev["max_time_minutes"] * 60, (
    f"call budget no longer fits the clock: {ev}"
)
assert 20 <= ev["max_tool_calls"], "budget_warning only fires once tool_calls >= 20"
assert ev["max_tool_calls"] <= ev["max_turns"], (
    f"turns must not cut a task short before the call cap: {ev}"
)
assert ev["timeout_seconds"] == 240, f"command timeout is not the pinned 240 s: {ev}"

root_cfg = load_yaml("agent.yaml")
assert root_cfg["instruction"].lstrip().startswith("You are an autonomous software engineering agent"), (
    "agent.yaml instruction did not resolve to prompts/system.md"
)
assert root_cfg["generate_content_config"] == sampling, "agent.yaml sampling include did not resolve"
# The arm is whatever Cell R built, and the two are opposites: `base` deletes
# adapters/ and comments the line out, `adapter` mounts the weights and appends
# `adapter: main_lora`. This cell used to demand the base arm unconditionally and
# killed the first real adapter run at In [3] ("v30 is the base arm", 2026-11-08),
# so each arm now checks its own invariant instead of the other's.
adapters_dir = AGENT_DIR / "adapters"
if adapters_dir.is_dir():
    mounted = sorted(path.name for path in adapters_dir.iterdir() if path.is_dir())
    assert mounted == ["main_lora"], f"adapters/ holds {mounted}, expected exactly ['main_lora']"
    assert root_cfg.get("adapter") == "main_lora", (
        f"the adapter arm mounted {mounted} but agent.yaml serves {root_cfg.get('adapter')!r} - "
        "the harness would serve the base model and the run would be wasted"
    )
    weights = adapters_dir / "main_lora" / "adapter_model.safetensors"
    assert weights.is_file(), f"agent.yaml names an adapter with no weights: {weights}"
    recipe = json.loads(
        (adapters_dir / "main_lora" / "adapter_config.json").read_text(encoding="utf-8")
    )
    targets = recipe["target_modules"]
    targets = {targets} if isinstance(targets, str) else set(targets)
    assert recipe["r"] == 8 and targets == {"q_proj", "v_proj"}, (
        f"adapter recipe is not the trained rank-8 q/v one: r={recipe['r']} targets={sorted(targets)}"
    )
    arm = "adapter"
    print(f"arm: adapter | {weights.stat().st_size:,} B weights | r=8 on q_proj/v_proj")
else:
    assert "adapter" not in root_cfg, (
        f"agent.yaml serves {root_cfg.get('adapter')!r} but no adapters/ is mounted - "
        "base arm and adapter arm disagree"
    )
    arm = "base"
    print("arm: base | no adapters/, no adapter line")
delegates = [t["agent_tool"]["config_path"] for t in root_cfg["tools"] if isinstance(t, dict)]
assert delegates == [], f"iteration 7 ships no sub-agent; found {delegates}"
analyzer_cfg = load_yaml("sub_agents/code_analyzer.yaml")
assert "run_command" in analyzer_cfg["tools"], "analyzer needs run_command for grep"
assert "search_similar_code" not in analyzer_cfg["tools"], "analyzer must not have search_similar_code"
assert "[analyzer v5]" in analyzer_cfg["instruction"], "analyzer instruction did not resolve to prompts/analyzer.md"
assert analyzer_cfg["generate_content_config"] == sampling, "analyzer sampling include did not resolve"

print(f"OK: v43 prompts and configs are in place on the {arm} arm, all !include tags resolved - "
      "v43 is the 8,444-byte v30 text that has scored 0.17 three times (rows 7, 15 and 18), "
      "with the first-edit milestone moved to call 4 (locate 1-2, edit 3-4) and every other "
      "byte unchanged, at 28 calls / 5.5 min / 4096 thinking and no adapter on the shipped arm")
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

## Cell S - Start vLLM with the arm the bundle actually holds

- **Where it goes:** Right AFTER `## Cell A` and before `## 5. Run Phase 1`, replacing the notebook's own "## 4. Start vLLM Server" cell.
- **New or replaces:** Replaces that cell (registered as cell `41440d7b`).
- **When to run:** Once per session, after `## Cell R` and `## Cell A` pass. Every later cell talks to this server.
- **What it does:** Starts the vLLM server for the declared model and - since v30 - sizes the LoRA reservation from what the bundle holds. The old cell always passed `enable_lora=True, max_loras=8, max_lora_rank=128`, reserving KV cache for slots nothing uses; a prompt-only bundle now starts with LoRA off, an adapter bundle reserves one slot at the rank its `adapter_config.json` declares. It prints `LoRA off: ...` or `LoRA on: N adapter(s) ...` before starting, so the log says which arm is served.

```python
import json
import litellm
import re
import torch
from adk_submission import VllmConfig, VllmServer, discover_adapters
from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS
# 2026-10-09: this cell used to die here with
#   ModuleNotFoundError: No module named 'swegemma.models.discovery'
# while the two imports above it (adk_submission, swegemma.config) worked and
# the 2026-10-07 arm-A session started vLLM from this exact cell. The module
# is present in some wheelhouse builds of swegemma and absent in others, so
# it is now optional: the check it did is a one-line read of agent.yaml and
# is repeated below when it is missing. Do not remove the fallback.
try:
    from swegemma.models.discovery import validate_single_declared_model
except ModuleNotFoundError:
    validate_single_declared_model = None

litellm.drop_params = True

TARGET_MODEL_NAME = 'gemma-4-31b-it-qat-w4a16-ct'
MODEL_PATH = Path('/kaggle/input/models/google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2')
INFERENCE_API_KEY = 'EMPTY'

# Validate single base model and discover any PEFT LoRA adapters in the submission directory
if validate_single_declared_model is not None:
    declared_model = validate_single_declared_model(AGENT_DIR)
else:
    # agent.yaml declares the served model at top level (`model: gemma-4-...`).
    # Line scan, not yaml.safe_load: agent.yaml uses the harness's `!include`
    # tag, and safe_load has no constructor for it.
    _declared = re.findall(
        r'(?m)^model:\s*([^\s#]+)',
        (Path(AGENT_DIR) / 'agent.yaml').read_text(encoding='utf-8'),
    )
    assert len(_declared) == 1, f'agent.yaml must declare exactly one model, found {_declared}'
    declared_model = _declared[0]
    print(f'swegemma.models.discovery is missing in this session; agent.yaml declares {declared_model!r}')
# v30 ships a prompt-only bundle, so there is nothing to discover: skip the
# call entirely rather than trusting it with an empty adapters/ tree. With
# adapter files present it runs exactly as before, and a failure there stays
# loud (a silent [] would serve the base model during an adapter A/B).
adapter_files = sorted(Path(AGENT_DIR).glob('adapters/*/adapter_model.safetensors'))
if adapter_files:
    adapters = discover_adapters(str(AGENT_DIR), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
else:
    adapters = []
    print('no adapters/ in this bundle:', AGENT_DIR)

gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 1
tp_size = 4 if gpu_count >= 4 else (2 if gpu_count >= 2 else 1)

print(f'MODEL_PATH exists: {MODEL_PATH.exists()}')
if not MODEL_PATH.exists():
    print('Searching for the actual mounted path...')
    for p in Path('/kaggle/input').rglob('config.json'):
        if 'gemma' in str(p).lower():
            print(' →', p.parent)

# v30: size the LoRA reservation from what the bundle actually holds. The hosts
# confirmed vLLM takes LoRA memory out of the KV cache, yet this cell reserved
# 8 slots at rank 128 for every bundle - including a prompt-only one. With no
# adapters it now starts vLLM with LoRA off and passes no sizing at all, so the
# whole KV cache stays with the model; with an adapter it reserves one slot at
# the rank that adapter_config.json declares.
lora_rank = 0
for cfg_file in sorted(Path(AGENT_DIR).glob('adapters/*/adapter_config.json')):
    try:
        declared = json.loads(cfg_file.read_text(encoding='utf-8')).get('r')
        lora_rank = max(lora_rank, int(declared or 0))
    except (ValueError, OSError) as exc:
        print('could not read', cfg_file, repr(exc))
def manifest_names(manifest):
    """Adapter names from an AdapterManifest, a plain dict, or an iterable.

    `discover_adapters` returns AdapterManifest(adapters={name: AdapterInfo}),
    which has no __len__ and is not itself iterable. Calling len() on it is what
    killed the 2026-11-08 serving run at max_loras, after Cell R had already
    verified the adapter - so the count comes from here and the manifest itself
    still goes to VllmServer unchanged.
    """
    if not manifest:
        return []
    inner = getattr(manifest, 'adapters', None)
    if isinstance(inner, dict):
        return list(inner)
    if isinstance(manifest, dict):
        return list(manifest)
    try:
        return [getattr(item, 'name', str(item)) for item in manifest]
    except TypeError:
        return [str(manifest)]


adapter_names = manifest_names(adapters)
lora_kwargs = {}
if adapter_names:
    lora_kwargs = {'enable_lora': True,
                   'max_loras': max(1, len(adapter_names)),
                   'max_lora_rank': lora_rank or 128}
    print(f'LoRA on: {len(adapter_names)} adapter(s) {adapter_names}, '
          f'max_loras={lora_kwargs["max_loras"]}, max_lora_rank={lora_kwargs["max_lora_rank"]}')
else:
    print('LoRA off: the bundle carries no adapters, so no KV cache is reserved for slots')

# v33: every request re-prefills the whole conversation. The v32 traces
# report total_cached_tokens: 0 on all 219 calls while each one re-sent 8-10k
# prompt tokens, and the run paid 13.1 s per call against the public bundle's
# 8.68 s. vLLM only reports cached tokens when prefix caching is on, so ask
# for it when this harness build exposes the knob. The introspection is
# deliberate: VllmConfig is a fixed-field config in some wheelhouse builds
# and an invented keyword would kill Cell S before vLLM ever starts. This
# print is the evidence the next trace needs either way.
import inspect
_vllm_params = list(inspect.signature(VllmConfig).parameters)
_prefix_kwargs = {}
for _candidate in ('enable_prefix_caching', 'prefix_caching'):
    if _candidate in _vllm_params:
        _prefix_kwargs = {_candidate: True}
        break
# v34: the 2026-11-12 session printed the whole signature and there is no
# prefix-caching field, but VllmConfig takes extra_args, so the same switch
# reaches vLLM 0.19.1 as a CLI flag without touching the harness.
if not _prefix_kwargs and 'extra_args' in _vllm_params:
    _prefix_kwargs = {'extra_args': ['--enable-prefix-caching']}
print('vLLM prefix caching:',
      _prefix_kwargs or f'NOT EXPOSED by VllmConfig({", ".join(_vllm_params)})')

vllm_cfg = VllmConfig(
    model=str(MODEL_PATH),
    port=8000,
    host='127.0.0.1',
    tool_call_parser='gemma4',
    reasoning_parser='gemma4',
    max_model_len=32768,
    dtype='bfloat16' if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else 'auto',
    gpu_memory_utilization=0.90,
    enable_auto_tool_choice=True,
    tensor_parallel_size=tp_size,
    startup_timeout=60 * 20,
    **_prefix_kwargs,
    **lora_kwargs,
)
server_instance = VllmServer(vllm_cfg, adapter_manifest=adapters)
server_instance.start()
print(f'vLLM server started on {server_instance.base_url} (tp={tp_size})')

# Register model and LoRA adapter aliases for Google ADK
models = server_instance.create_model_registry(
    aliases=[declared_model, TARGET_MODEL_NAME],
    model_prefix='openai/',
    api_key=INFERENCE_API_KEY,
)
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
ITER = "trained-v27"  # previous adapter run whose outputs are archived here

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
RUN_TAG = 'v43-firstedit4'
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
```

## Cell K - Collect k rollouts per task, with log-probs

- **Where it goes:** After Cell D, before Cell E.
- **New or replaces:** NEW. It is not part of a scored run, so a submission bundle never needs it.
- **When to run:** Only when collecting RL data (W5), never for a submission.
- **What it does:** Runs each train-pile task `K_SAMPLES` times through the same `Evaluator` Cell D uses, so every rollout is a real agent episode with the real grader. It patches litellm at the completion boundary to ask vLLM for `logprobs`, and stores each agent turn exactly as vLLM saw it (messages, tool schemas) plus the token/log-prob list it returned. Records are checkpointed per `(task, sample)` under `grpo_rollouts_<K_TAG>/` and appended to one JSONL that `training/grpo_real.py` reads. It refuses to run on any id in Cell D's `HOLDOUT_IDS`, forces temperature 1.0 (vLLM's logprobs are untempered, so a 0.4 rollout would be ratiod against a distribution it was not drawn from), and can optionally fill adapter-off `ref_logprobs` for the KL term (`REFERENCE_PASS`, roughly doubles wall clock).

```python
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

# v31 check: the patch is the workspace diff, so a scratch script the agent
# leaves in the repo ships as the submission - v30 lost one task whose entire
# patch was a `repro.py` that never touched the bug. Count what was written
# that was never meant to be shipped.
SCRATCH_RE = re.compile(
    r"^(?:repro|scratch|tmp|temp|check|try|debug|probe)[\w\-]*\.(?:py|txt|md)$", re.I
)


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

run_malformed = run_scratch = 0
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
    scratch_writes = []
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
                base = target.replace("\\", "/").rsplit("/", 1)[-1]
                if SCRATCH_RE.match(base) and not TEST_PATH_RE.search(target):
                    scratch_writes.append(target)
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
    print(f"   SCRATCH files written into the repo (they ship in the patch): {scratch_writes or 'none'}")
    run_malformed += malformed
    run_scratch += len(scratch_writes)
    for pv in failed_previews[:4]:
        print("   failed edit old_string:", pv)
    if len(failed_previews) > 4:
        print(f"   ... and {len(failed_previews) - 4} more failed edits")

print("=" * 90)
print(f"v31 patch-hygiene check: {run_malformed} malformed tool calls, "
      f"{run_scratch} scratch files written into the repo "
      "(v30: 38 malformed in 269 calls, 10 scratch files; v31: 6 in 220, still "
      "7 scratch files - only the first rule held)")

# Per-task outcome from the checkpoint files written by the eval cell
details_dir = None
try:
    details_dir = Path(WORKING_DIR) / f"eval_details_{RUN_TAG}"  # noqa: F821
except NameError:
    cands = sorted(Path(WORKING_DIR).glob("eval_details_*"), key=os.path.getmtime)  # noqa: F821
    details_dir = cands[-1] if cands else None

if details_dir and details_dir.exists():
    rows = [json.loads(p.read_text()) for p in sorted(details_dir.glob("*.json"))]
    for row in rows:
        row["resolved"] = bool(row.get("resolved") and (row.get("patch") or "").strip())
    print(f"\nOutcome per task ({details_dir.name}; resolved requires a non-empty patch)")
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
    print(f"\nResolved with non-empty patches {sum(r['resolved'] for r in rows)}/{len(rows)}")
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
<!--
## Cell D - Retired DDP training alternative

Retired: the four-process alternative loaded the same 31B model repeatedly and
took about 3h20 for roughly 9 minutes of training. Use Cell F once on a single
nvidiaL4 instead; this cell is not part of the importable training notebook.

The old executable cell used the obsolete `--backend` interface and installed
Unsloth, so it no longer matched the trainer.
-->

## Cell F - Train the LoRA adapter (stage 1 SFT)

- **Where it goes:** New cell, at the very BOTTOM of the notebook, after everything else.
- **New or replaces:** New cell - add it.
- **When to run:** Only when you want to train. It is the slowest cell in the notebook (tens of minutes) and needs a GPU.
- **What it does:** Loads the 4-bit Gemma 4 31B from an attached Kaggle dataset, trains a rank-8 q/v LoRA on the assistant turns in `sft_train.jsonl` (system/user messages are context only), checkpoints under `/kaggle/working/lora_out/torch`, then copies the finished adapter into `adapters/main_lora/` and enables that slot in the copied `agent.yaml`. It finishes by checking that trained `lora_B` weights are nonzero (`REAL`, `NO-OP`, `PARTIAL`, or `DIVERGED`). **Cell Q** is the standalone checker and does not reload or retrain the model.
- **Single model load:** Cell F uses transformers + peft + bitsandbytes directly. The old automatic Unsloth fallback loaded the 31B weights twice on the returned run, spending about 3h20 before the short training phase; this path goes straight to the loader that passed forward/backward preflight.

> **Run it in its OWN session, not the scored one.** Installing the training stack can change torch/transformers, and the vLLM server needs the versions pinned by the competition wheelhouse. Train here, then use a fresh session for evaluation.

- **One-time setup, before the first run:**
  1. Upload your local `training/data/` folder (it holds `sft_train.jsonl`, `sft_holdout.jsonl`, `manifest.json`) as a Kaggle Dataset and attach it to this notebook. The cell finds `sft_train.jsonl` anywhere under `/kaggle/input`.
  2. Attach the public dataset `mitahi1810/gemma-4-31b-it-unsloth-bnb-4bit` (Add Input -> Datasets). **Do not download the base model.** No Hugging Face token is needed: the hub API reports `"gated": false` for `unsloth/gemma-4-31B-it-unsloth-bnb-4bit`, so there is no licence to accept and nothing to 401. Add the `HF_TOKEN` secret only if the self-staging recipe below returns a real 401.
  3. Attach a wheelhouse built in an Internet session - a `**/wheelhouse` directory of `.whl` files, about 150 MB - because an L4 session has no network and PyPI is unreachable there.

     **Why not download the base model?** Because an offline L4 session cannot persist it. The 4-bit repo is **19,081,791,721 B = 19.08 GB (17.77 GiB)** of shards, and Kaggle caps `/kaggle/working` at **19.5 GB** while measuring nearer **18 GB free**. Two attempts died on exactly that: `os error 28` inside `xet_get` first (Xet keeps a second copy under `local_dir`; `pip uninstall -y hf-xet` is what turns it off, since the env flag is ignored by some versions - the traceback moving to `http_get` is how you know), then `os error 28` inside `http_get` with the 4,161 MB shard refused at 3,065 MB free. **No setting makes 19.08 GB of payload fit a 19.5 GB cap.**

     **The base is already on Kaggle as a dataset.** `mitahi1810/gemma-4-31b-it-unsloth-bnb-4bit` was checked file by file against the hub on 2026-10-06 and every size matches - the four shards (4,955,672,168 / 4,968,118,751 / 4,996,516,483 / 4,161,484,319 B), `model.safetensors.index.json` (349,481), `tokenizer.json` (32,169,626), `config.json` (5,586), `processor_config.json` (1,688), `generation_config.json` (208), `README.md` (27,903) and `.gitattributes` (1,570) - i.e. `unsloth/gemma-4-31B-it-unsloth-bnb-4bit` at revision `8e256fc6d63003fc0ca8c91b976e6dcc38433385`. Its `chat_template.jinja` is 16,934 B with sha256 `94899c0f917d93f6fe81c95744d1e8ddab2d21d39228d2e4aec1fb2a25bff413`, **byte-identical to the chat template of the served competition checkpoint** - which matters more than the weights, because the template fixes the tokenization and where the loss mask falls, and `sft_train.jsonl` was rendered with exactly this one. The hub copy of that file is a different 18,924 B template, so the dataset is the more faithful choice here. Its `tokenizer_config.json` differs from the hub copy only inside the embedded `chat_template` string - `<pad>`, `<eos>`, `padding_side=left` and `response_schema` are identical - and `tokenizer.json` matches byte for byte. Cell F `[1/6]` prints each shard size and the template digest (`report_base_dir()`), so the run log proves which bytes were used; `SFT_MODEL_DIR` overrides the choice.

     **To stage your own copy instead** (rather than train on a stranger's mirror), download **outside** `/kaggle/working` and publish it as a **dataset** - a dataset is not subject to the 19.5 GB cap, and the publish happens server-side. In a session NOT attached to the competition, Internet ON, **no accelerator** (staging is pure network and disk, so it must not spend GPU hours):

     ```python
     !df -h /kaggle/temp                     # confirm more than 20 GB free
     !pip uninstall -y hf-xet                # the reliable way to turn Xet off

     import os
     os.environ['HF_HUB_DISABLE_XET'] = '1'  # some versions ignore the flag
     from huggingface_hub import snapshot_download
     snapshot_download('unsloth/gemma-4-31B-it-unsloth-bnb-4bit',
                       local_dir='/kaggle/temp/model', max_workers=1)
     ```

     Then publish it from that same session - Kaggle's own recipe for datasets over 20 GB is their notebook "How to create very large datasets from a notebook": save the Kaggle username and key as the secrets `KAGGLE_USERNAME` and `KAGGLE_KEY`, write a `dataset-metadata.json` into the directory, and run `!kaggle datasets create -p /kaggle/temp/model -r zip`. Two catches: a private dataset is capped at 20 GB and this one is 19.08 GB, and `/kaggle/temp` dies with the session, so the upload must succeed in that session.

     Build the **training wheelhouse** in an Internet-enabled CPU session with `!pip download -q peft bitsandbytes accelerate -d /kaggle/working/wheelhouse`, then save its output with **Save Version -> Save & Run All (Commit)**. Attach that version to the L4 training notebook; Cell F installs only those packages from the attached wheelhouse and fails before model loading if it is missing. No Unsloth package or fallback is used.
- **Checkpointing / resume:** checkpoints live under `/kaggle/working/lora_out/torch`. `/kaggle/working` lasts only for the session; if continuing in a later session, save the output and copy that `torch` checkpoint directory back under `/kaggle/working/lora_out/torch`. The 181-example run should be attempted once in one session; do not start a second run just to smoke-test it, because even a short run reloads the 31B model.
- **Where the adapter lands:** by default it writes a **copy** at `/kaggle/working/submission_with_adapter`, so the scored bundle is untouched. The cell prints the exact `AGENT_DIR = Path('...')` line to put before the **Cell - Package Submission Archive** cell. To edit `/kaggle/working/submission` itself instead, set `INSTALL_IN_PLACE = True` near the top of the cell.
- **Tuning knobs (top of the cell):** `RANK` (8, must stay <= the server's `max_lora_rank` of 128), `MAX_SEQ_LEN` (8192), `EPOCHS`, and `SAVE_STEPS`. There is intentionally no partial-run limit or selectable backend: avoid a second 31B load that would spend GPU quota without producing the intended adapter.
- **Needs:** a **bf16-capable** GPU with about 22 GiB - the competition's nvidiaL4 accelerator - and, because every L4 session is forced offline, an attached base model plus training wheelhouse (setup items 2 and 3). A T4 has no bf16; Cell F rejects it before loading the model. A 16 GiB local card does not fit either.

```python
# Cell F - Stage 1 SFT: train a LoRA adapter on the gold patches, then install
# it into the submission layout.
#
# Run this in a GPU session (Accelerator: nvidiaL4 for this competition). It
# loads the 4-bit Gemma 4 31B from the attached dataset, trains a rank-8 q/v LoRA
# of sft_train.jsonl, checkpoints to /kaggle/working so a later session can
# resume - but ONLY from a checkpoint this same recipe AND this same data wrote
# (see resumable_checkpoint: a leftover checkpoint from an earlier recipe used
# to take the run down inside peft's load_state_dict, after the ladder had
# already spent its probes; and a same-recipe checkpoint from an earlier dataset
# is worse - it resumes at zero steps left and re-saves the OLD weights as the
# new run's output, with a REAL verdict and no error anywhere) - and copies the
# finished adapter into
# <submission>/adapters/main_lora/ with the `adapter:` line enabled.
#
# RUN THIS IN ITS OWN SESSION, NOT THE SCORED ONE. Installing the training
# stack can change torch/transformers; the vLLM server needs the versions pinned
# by the competition wheelhouse. Train here, then use a fresh session for eval.
#
# Needs from the Kaggle side (one-time setup):
#   1. Upload `training/data/` as a Kaggle Dataset (it holds sft_train.jsonl,
#      sft_holdout.jsonl, manifest.json). This cell finds sft_train.jsonl under
#      /kaggle/input automatically.
#   2. Attach the public dataset `mitahi1810/gemma-4-31b-it-unsloth-bnb-4bit`
#      (Add Input -> Datasets). Do NOT download the base model: see below.
#   3. Attach a wheelhouse built in an Internet session - a `**/wheelhouse`
#      directory of `.whl` files, about 150 MB - because an L4 session has no
#      network and PyPI is unreachable there.
#
# Why not download the base model into the training session?
#
#   Because an offline L4 session cannot persist it. The 4-bit repo is
#   19,081,791,721 B = 19.08 GB (17.77 GiB) of shards, and Kaggle caps
#   /kaggle/working at 19.5 GB while measuring nearer 18 GB free. Two
#   attempts died on exactly that: first `os error 28` inside xet_get (Xet
#   keeps a second copy of the file under local_dir), then `os error 28`
#   inside http_get once Xet was off, with the 4,161 MB shard refused at
#   3,065 MB free. No setting makes 19.08 GB of payload fit a 19.5 GB cap.
#
#   The base is already on Kaggle as a dataset, so this cell never downloads
#   it. `mitahi1810/gemma-4-31b-it-unsloth-bnb-4bit` was checked file by file
#   against the hub on 2026-10-06 and every size matches:
#
#     model-00001-of-00004.safetensors    4,955,672,168   (same at the hub)
#     model-00002-of-00004.safetensors    4,968,118,751   (same at the hub)
#     model-00003-of-00004.safetensors    4,996,516,483   (same at the hub)
#     model-00004-of-00004.safetensors    4,161,484,319   (same at the hub)
#     model.safetensors.index.json              349,481
#     tokenizer.json                         32,169,626
#     config.json                                 5,586
#     processor_config.json                       1,688
#     generation_config.json                        208
#     README.md / .gitattributes         27,903 / 1,570
#
#   That is unsloth/gemma-4-31B-it-unsloth-bnb-4bit at revision
#   8e256fc6d63003fc0ca8c91b976e6dcc38433385. Its chat_template.jinja is
#   16,934 B, sha256
#   94899c0f917d93f6fe81c95744d1e8ddab2d21d39228d2e4aec1fb2a25bff413 - which
#   is byte-identical to the chat template of the SERVED competition
#   checkpoint (gemma-4-31b-it-qat-w4a16-ct). That matters more than the
#   weights: the template decides the tokenization and where the loss mask
#   falls, and sft_train.jsonl was rendered with exactly this template. The
#   hub copy of that file is a DIFFERENT, larger template, so the dataset is
#   the more faithful choice here, not a compromise. Its
#   tokenizer_config.json differs from the hub copy only inside the embedded
#   chat_template string - <pad>, <eos>, padding_side=left and
#   response_schema are identical - and tokenizer.json matches byte for byte.
#
#   `find_local_model()` finds the mount by itself (a Gemma config.json with
#   tokenizer_config.json and *.safetensors beside it) and report_base_dir()
#   prints the shard sizes and the template digest, so the log proves which
#   bytes this run trained on. SFT_MODEL_DIR overrides the choice.
#
# Why this model: the competition ships gemma-4-31b-it-qat-w4a16-ct, a
# compressed-tensors W4A16 file that no peft/QLoRA loader accepts, so the
# adapter is trained against the normal (non-quantized) sibling of the same
# model - identical layer names and dimensions, which is what makes vLLM able
# to load the adapter back onto the quantized base at serving time.
#
# One model load, one training path: transformers + peft + bitsandbytes.
# The retired DDP route repeatedly loaded the 31B model across four processes;
# the measured overhead cost about 3h20 for roughly 9 minutes of training. This
# cell loads one local base once and runs a forward/backward memory preflight
# before Trainer starts, avoiding a second full model load on failure.
#
# This cell mirrors `training/train_lora_sft.py`; keep the two in step.
# Kaggle L4 sessions expose four GPUs; this cell trains on one. The Trainer
# divided its step math by the visible devices: 181 rows over 1 x 8 x 4 is 6
# optimizer steps per epoch, and v36's four-epoch run stopped after 24 updates
# where the cell printed 92. Pin the device before torch initialises CUDA, so
# the step count and the cosine schedule are the ones the cell planned.
import os

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')

import array
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

# Fragmentation is memory this run cannot use: the 2026-11-06 OOM died asking
# for 336 MiB while 746 MiB sat reserved-but-unallocated on the card -- enough
# bytes in total, none of them in a block torch could reuse. expandable_segments
# lets a cached block grow into its neighbours instead. It only counts if it is
# set before the first CUDA allocation, which is why it lives here at module
# scope rather than next to the trainer; setdefault leaves an image that
# already exports its own value alone.
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

WORKING_DIR = Path('/kaggle/working')
# INPUT_DIR is overridable so the input finders can be exercised off-Kaggle.
INPUT_DIR = Path(os.environ.get('SFT_INPUT_DIR', '/kaggle/input'))
AGENT_DIR = Path(globals().get('AGENT_DIR', WORKING_DIR / 'submission'))

OUT_DIR = WORKING_DIR / 'lora_out'          # checkpoints + final adapter
MODEL_DATASET = 'mitahi1810/gemma-4-31b-it-unsloth-bnb-4bit'
# sha256 of chat_template.jinja in the served competition checkpoint
# (gemma-4-31b-it-qat-w4a16-ct) - and, byte for byte, in the Kaggle dataset this
# cell is meant to load. The template fixes the tokenization and the loss mask,
# so a mount carrying a different one deserves a warning.
SERVED_TEMPLATE_SHA256 = '94899c0f917d93f6fe81c95744d1e8ddab2d21d39228d2e4aec1fb2a25bff413'
# 2048, not 8192: the binding constraint is CLOCK, not card memory.
# Measured 2026-10-27: 23 optimizer steps at seq 8192 took 14,683 s = 638 s
# per step (8 accum micro-steps of ~78 s) on rows that run ~7-8k tokens. Four
# epochs of that is ~16 h, past Kaggle's 12 h session wall - which the
# 2026-11-06 run proved by passing 32,000 s at roughly step 50 of 92. The cap
# is the lever that makes a real schedule fit: 181 rows x 4 epochs at 2048 is
# ~4 h. build_sequence cuts the PROMPT at the front and keeps the assistant
# turn whole, so a 2048 cap drops the oldest prompt text, never the loss
# target.
# The same 2026-11-06 session then OOM'd inside a decoder MLP at seq 8192,
# "Tried to allocate 336.00 MiB" -- exactly 8192 x 21504 x 2 bytes, the
# down_proj input -- with 97 MiB free and 746 MiB reserved-but-unallocated on
# the card. At 2048 that tensor is 84 MiB, so the cap is the OOM fix as much as
# the clock fix: the ladder's probe measures ONE step and cannot see the steady
# state or the fragments later steps leave behind, so its margin has to be wide.
# 1536, because 1792 is where v30 measured the Trainer's own step cost and
# found the reserve short: the ladder must not spend a probe on that rung.
MAX_SEQ_LEN = 1536
# Rungs the preflight descends when a full-length forward does not fit. The
# cross-entropy loss is the memory wall at this vocab size: stock transformers
# (4.x through 5.19) never chunks it -- ForCausalLMLoss does logits.float()
# on the whole [B, S, V] tensor, a ~V*seq*4*3-byte transient that OOMs a 22 GiB
# L4 at EVERY rung once the loaded baseline is ~21.6 GiB (log 2026-10-11:
# even seq 512 died trying to allocate 22 MiB). So neither preflight nor
# training uses the stock loss: chunked_causal_loss forwards without labels
# (bf16 logits, no float upcast) and runs float cross-entropy 256 rows at a
# time. The remaining wall is the bf16 logits themselves (~V*seq*2 bytes:
# 4.3 GiB at 8192), which is what the ladder now probes. Each OOM rung aborts
# seconds in, so the ladder costs seconds per rung -- not a 15-minute session
# per guess.
# Rungs, walked SMALLEST FIRST and never probed above what the budget can hold
# (see rung_order). The spacing is the point: the v18 log measured the cost
# directly, and it is per TOKEN in the step, ~2.09 MB, at batch 1:
#
#   seq 512 -> 1024 meant 1.21 GiB -> 2.28 GiB of peak above the 16.77 GiB base
#
# That is three bf16 [seq, 5376] tensors per position -- the checkpointed block
# inputs, the embedding output and the text backbone's last hidden state, each
# 63 x 5376 x 2 = 661 KiB -- plus the fp32 [seq, 5376] every RMSNorm builds
# inside each recomputed block (transformers' GemmaRMSNorm upcasts, and that
# cast is kept for backward). ~2.05 MB/token predicted, 2.09 measured.
#
# The budget is one number: 22.03 GiB card, 16.75 model, ~0.43 CUDA context,
# leaving 4.85 GiB -- about 2 200 tokens per step, however they are
# split: batch 2 at 1024 costs what batch 1 at 2048 does.
#
#   rung   need (batch 1)   verdict
#   512    1.2G             fits
#   1024   2.3G             fits
#   1280   2.8G             fits
#   1536   3.3G             fits
#   1792   3.9G             fits   <- the largest rung inside 90% of the budget
#   2048   4.4G             the guard refuses it: 0.4 GiB left is not a margin
#   4096   8.7G             no
#   8192  17.1G             no
#
# The v16 log's numbers (0.94 / 2.21 / 4.85 GiB at 1024 / 2048 / 4096, read as
# "1.29 MB per token") were an artifact of the descending ladder: every one of
# those rungs started on a card the previous failure had already poisoned, so
# the deltas were the leak, not the rung's peak. The clean measurement is 60%
# higher, which is why 2048 has to be refused too -- and why no memory trick
# reaches 8192 on this card at 2 MB per token.
LADDER = [512, 1024, 1280, 1536, 1792, 2048, 2560, 3072, 3584, 4096, 6144, 8192]

# Fraction of the free budget a rung's predicted peak may use. The prediction is
# a two-point line through rungs this session measured itself, so it carries the
# batch size, the loss path and the dtype of what is really being run; 10%
# covers the line's error (2%) plus what a probe cannot see -- the optimizer's
# persistent state and Trainer overhead, ~0.16 GiB. Being wrong is asymmetric: a
# probe that fails holds its graph and shrinks the budget every later rung is
# measured against.
RUNG_SAFETY = 0.90

# The probe measures a forward+backward. Trainer's step allocates more than that,
# and the 2026-11-06 v30 run measured both at the same rung: probe 4.09 GiB above
# baseline at seq 1792, then the first real step holding 21.36 GiB with a 448 MiB
# request failing -- 5.06 GiB, 0.97 more than the probe ever touched. Optimizer
# state, the accumulation window and the backward's recompute buffers are inside
# Trainer and cannot exist before Trainer does, so no probe can see them. The gap
# is therefore carried as a reserve: a rung is affordable only if its MEASURED
# peak plus this fits the budget. 1.5 GiB is the measured 0.97 with margin.
TRAINER_STEP_RESERVE = int(1.5 * 1024 ** 3)

# What the Trainer's own step costs ABOVE this ladder's probe, measured once:
# v31 probed 1280 at 2.91 GiB and its first real step reached 4.85 before
# dying on a 64 MiB request with the card full. The probe cannot see the
# accumulation window, the optimizer or the Trainer's input staging, so the
# gap is a constant here and a measurement in the rehearsal below. It decides
# one thing only: whether a rehearsal is worth spending a step on.
# v34 measured the real cost instead of trusting a constant: the rehearsal at
# seq 1024 reached 4.92 GiB above its baseline before a 64 MiB request failed,
# against a probe that cleared 2.35 GiB - so the step's overhead there is at
# least 2.57 GiB, not the 1.94 GiB v31 measured at 1280. Budgeting the larger
# figure is what lets a fresh session skip 1024 by arithmetic instead of
# discovering it with an OOM, and rehearse the rung whose step really fits.
TRAINER_STEP_OVERHEAD = int(2.60 * 1024 ** 3)

# Room a predicted step must leave before the rehearsal is attempted. The
# 1280 attempt predicted 4.85 GiB against 4.88 GiB free and died, which is
# what a knife edge looks like from the inside.
REHEARSAL_MARGIN = int(0.5 * 1024 ** 3)
# Logits rows per cross-entropy chunk. The v15 ladder failed by 10 MiB at 8192
# and 60 MiB at 4096, and the allocations it died on were 256 and 512 MiB --
# this chunk's float32 form plus the log_softmax cross_entropy builds from it.
# 64 rows makes that transient ~64 MiB instead of ~256 MiB, which is the whole
# miss plus margin; the cost is 4x more head calls against the 2.6 GiB tied
# embedding, a few minutes over a 100-sequence run. Memory is the binding
# constraint here, so it wins over time.
LOSS_CHUNK = 64

# Bumped on every behavior change and printed at startup: the Kaggle log is
# the only window into which script revision a session actually ran (dataset
# attachments pin a version, so a re-run can silently execute stale code -
# exactly what happened when a v9 session re-ran after v10 was published).
SCRIPT_REVISION = 'v37-one-device'
RANK = 8                                    # must be <= the server's max_lora_rank (128)
# 181 rows / (1 x 8) = 23 optimizer steps per epoch. EPOCHS = 1.0 therefore ran
# one pass of 23 steps, and the five adapters that shipped took exactly that
# many steps on different data - which is why they sat in one 0.03 hidden band.
# A rank-8 q/v adapter trained for 23 steps at lr 2e-4 has barely left the base
# weights, so those five scores measured the base model, not the data. 4 epochs
# is ~92 steps: enough for the adapter to move, ~4 h at the 2048 cap above, and it
# keeps every other knob (rank, targets, lr, batch) exactly where the memory
# ladder proved them.
EPOCHS = 1.0
BATCH_SIZE = 1
GRAD_ACCUM = 8
LR = 8e-5
SAVE_STEPS = 25


# True edits /kaggle/working/submission in place (the bundle the eval cell
# uses). False writes a separate copy so the scored bundle stays untouched -
# flip this to True once you have decided the adapter should ship.
INSTALL_IN_PLACE = False
ADAPTER_DIR_NAME = 'main_lora'

# The only two files the harness looks for in adapters/<slot>/. peft also writes
# tokenizer files next to them; they are skipped (they would ship as dead weight).
ADAPTER_FILES = ('adapter_model.safetensors', 'adapter_config.json')
# Must match scripts/package_submission.py ALLOWED_EXTENSIONS.
ALLOWED_ADAPTER_EXTENSIONS = {'.json', '.safetensors'}
# q_proj+v_proj only (the original LoRA recipe): the v11 ladder died inside
# the FORWARD at every rung with the full 7-projection rank-16 adapter
# (122M fp32 params+grads ~= 1 GiB on a ~21.6 GiB baseline), so the static
# footprint itself must shrink. q/v at rank 8 is ~17M params; every name is
# still inside the served base, so the adapter loads at inference unchanged.
TARGET_MODULES = ['q_proj', 'v_proj']
# TARGET_MODULES as bare suffixes also match the vision tower's attention/MLP
# projections (1152x1152, wrapped in Gemma4ClippableLinear around a Linear4bit).
# Stock peft dispatches on the wrapper instance and raises ValueError:
# "Target module Gemma4ClippableLinear(...) is not supported" (DDP attempt 2,
# log 2026-10-10 22:38). The SFT data is text-only, so the vision tower has no
# gradients to train anyway - exclude it at injection time instead of pruning
# its zeroed tensors out of the adapter afterwards (vLLM 0.19.1 rejects every
# one of those keys). peft >= 0.14 checks exclude_modules BEFORE target matching
# (tuners/tuners_utils.py check_target_module_exists), and a string is a regex
# matched with re.fullmatch against the full module name. The transformers + peft
# loader passes this regex through TARGETS_PEFT below.

EXCLUDE_MODULES = r'.*\b(vision_tower|multi_modal_projector)\b.*'
TARGETS_PEFT = {'target_modules': TARGET_MODULES, 'exclude_modules': EXCLUDE_MODULES}


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

def find_sft_data() -> Path:
    """Locate sft_train.jsonl anywhere under /kaggle/input."""
    override = os.environ.get('SFT_TRAIN_JSONL')
    if override and Path(override).exists():
        return Path(override)
    direct = INPUT_DIR / 'sft_train.jsonl'
    if direct.exists():
        return direct
    hits = sorted(INPUT_DIR.rglob('sft_train.jsonl'))
    if not hits:
        sys.exit(
            'ERROR: sft_train.jsonl not found under /kaggle/input.\n'
            '  Fix: upload training/data/ from the repo as a Kaggle Dataset and\n'
            '  attach it to this notebook, then re-run this cell.'
        )
    if len(hits) > 1:
        print(f'  note: {len(hits)} copies found, using {hits[0]}')
    return hits[0]


def find_local_model() -> Path | None:
    """Find the attached base; never silently download an 18 GB fallback.

    L4 sessions have Internet disabled, so the supported base must be mounted
    in INPUT_DIR.
    """
    override = os.environ.get('SFT_MODEL_DIR')
    if override and (Path(override) / 'config.json').exists():
        return Path(override)
    for config in sorted(INPUT_DIR.glob('**/config.json')):
        parent = config.parent
        if not (parent / 'tokenizer_config.json').exists():
            continue
        if not any(parent.glob('*.safetensors')):
            continue
        try:
            meta = json.loads(config.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        if 'Gemma' in ' '.join(meta.get('architectures') or []):
            return parent
    return None


def report_base_dir(model_dir: Path) -> None:
    """Print the staged shards and the chat template digest for the run log.

    Cheap stdlib check, no torch. A truncated mount and a template that is not
    the one the SFT data was rendered with are the two ways an attached base
    silently trains the wrong thing, so say what was mounted out loud.
    """
    index = model_dir / 'model.safetensors.index.json'
    if index.exists():
        try:
            weight_map = json.loads(index.read_text(encoding='utf-8'))['weight_map']
        except (OSError, ValueError, KeyError):
            weight_map = {}
        for name in sorted(set(weight_map.values())):
            shard = model_dir / name
            size = f'{shard.stat().st_size / 2**30:.2f} GiB' if shard.exists() else 'MISSING'
            print(f'    shard {name}: {size}')
    template = model_dir / 'chat_template.jinja'
    if not template.exists():
        print('    note: no chat_template.jinja here; the tokenizer supplies the template')
        return
    digest = hashlib.sha256(template.read_bytes()).hexdigest()
    print(f'    chat_template.jinja: {template.stat().st_size} B sha256 {digest}')
    if digest == SERVED_TEMPLATE_SHA256:
        print('    template matches the served competition checkpoint')
    else:
        print('    WARNING: template differs from the served competition checkpoint;')
        print('             tokenization and loss mask may not match what gets scored')

def find_wheelhouse() -> Path | None:
    """A directory of `.whl` files under INPUT_DIR."""
    override = os.environ.get('SFT_WHEELHOUSE')
    if override and Path(override).is_dir():
        return Path(override)
    for path in sorted(INPUT_DIR.glob('**/wheelhouse')):
        if path.is_dir() and any(path.glob('*.whl')):
            return path
    return None


def install_training_stack(wheelhouse: Path | None) -> None:
    """Install the working transformers training stack from the wheelhouse."""
    if wheelhouse is None:
        sys.exit('ERROR: no wheelhouse under /kaggle/input. Attach the training '
                 'wheelhouse and re-run before using a GPU session.')
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index',
                    '--find-links', str(wheelhouse), 'peft', 'bitsandbytes', 'accelerate'],
                   check=True)


def load_examples(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


# safetensors dtype -> bytes per value / (array code for the raw words, mask
# that clears the sign bit). `array` and `struct` are stdlib, so this runs with
# no torch and no numpy.
_LORA_B_WIDTH = {'F32': 4, 'F16': 2, 'BF16': 2}
_LORA_B_WORDS = {'F32': ('I', 0x7FFFFFFF), 'F16': ('H', 0x7FFF), 'BF16': ('H', 0x7FFF)}


def _peak_abs(raw: bytes, dtype: str) -> tuple[int, float]:
    """(element count, max |value|) of one lora_B tensor, in pure stdlib.

    Zeroed bytes are the no-op signature - peft initialises lora_B to zeros, so
    a lora_B that never received a gradient is still zero to the last bit - and
    the byte scan that condemns one runs at C speed. Otherwise the maximum is
    taken over the *bit patterns* rather than over floats: IEEE-754
    non-negatives are monotonic in their unsigned encoding, so clearing the sign
    bit and keeping the largest word is exactly max |value|, without ever
    materialising a million Python floats.
    """
    width = _LORA_B_WIDTH[dtype]
    if len(raw) % width:
        raise ValueError(f'{len(raw)} bytes is not a whole number of {dtype} values')
    count = len(raw) // width
    if not any(raw):
        return count, 0.0
    code, mask = _LORA_B_WORDS[dtype]
    words = array.array(code)
    words.frombytes(raw)
    if sys.byteorder == 'big':      # a safetensors payload is little-endian
        words.byteswap()
    peak = max(word & mask for word in words)
    if dtype == 'BF16':             # bfloat16 is the top half of a float32
        peak <<= 16
        code, fmt = 'I', '<f'
    elif dtype == 'F32':
        code, fmt = 'I', '<f'
    else:
        code, fmt = 'H', '<e'
    return count, struct.unpack(fmt, struct.pack('<' + code, peak))[0]


def safetensors_lora_b_report(path: Path) -> dict:
    """Peak |value| of every `lora_B` in an adapter shard, with no torch.

    A dtype cannot tell a trained adapter from an untrained one - both store
    F32 - which is why the first run's check printed "(not checked)" for all of
    them and proved nothing. The values can, so they are what gets read.

    Returns {'path', 'bytes', 'sha256', 'tensors': {name: (count, peak)},
    'unknown': {name: dtype}, 'error'}. A safetensors file is a JSON header
    plus a raw little-endian blob, so stdlib is enough. The sha256 is what
    tells two same-shaped builds apart: counts and sizes match across runs
    of one recipe, only the fingerprint differs.
    """
    report = {'path': str(path), 'bytes': 0, 'sha256': None, 'tensors': {}, 'unknown': {}, 'error': None}
    try:
        data = path.read_bytes()
        report['sha256'] = hashlib.sha256(data).hexdigest()
        header_len = struct.unpack('<Q', data[:8])[0]
        header = json.loads(data[8:8 + header_len])
        blob = data[8 + header_len:]
        report['bytes'] = len(data)
        for name, info in header.items():
            if 'lora_B' not in name:
                continue            # lora_A is random at init, so it proves nothing
            start, end = info['data_offsets']
            if info['dtype'] in _LORA_B_WIDTH:
                report['tensors'][name] = _peak_abs(blob[start:end], info['dtype'])
            else:
                report['unknown'][name] = info['dtype']
    except Exception as exc:        # noqa: BLE001 - this is a diagnostic
        report['error'] = repr(exc)
    return report


def _plural(count: int, noun: str) -> str:
    return f'{count:,} {noun}' + ('' if count == 1 else 's')


def _short(name: str) -> str:
    """`base_model.model.model.language_model.layers.7.x.lora_B.weight` -> `layers.7.x`."""
    return name.split('language_model.', 1)[-1].replace('.lora_B.weight', '')


def print_adapter_report(path: Path, indent: str = '  ') -> str:
    """Print whether one adapter shard changes the model. Returns the verdict.

    Only the language tower decides. sft_train.jsonl is text-only, so the
    vision tower's LoRA never receives a gradient and its lora_B stays at its
    zero initialisation - in a perfectly good run. Judging the file as a whole
    would call every real adapter a no-op; judging the dtype calls everything
    unproven, which is what the first run printed.
    """
    report = safetensors_lora_b_report(path)
    if report['error']:
        print(f'{indent}{path}: UNREADABLE - {report["error"]}')
        return 'UNREADABLE'
    tensors = report['tensors']
    lm = {n: v for n, v in tensors.items() if 'language_model.' in n}
    other = {n: v for n, v in tensors.items() if 'language_model.' not in n}
    values = sum(count for count, _ in tensors.values())
    print(f'{indent}{path}: {_plural(len(tensors), "lora_B tensor")},'
          f' {_plural(values, "value")}, {report["bytes"] / 1024 ** 2:.1f} MiB')
    print(f'{indent}  sha256: {report["sha256"]} (equal hashes are the same file,'
          ' so a fresh train must print a new fingerprint)')
    if not lm:
        print(f'{indent}  VERDICT: SUSPECT - no language_model lora_B at all,'
              ' so this adapter cannot change the served model')
        return 'SUSPECT'
    dead = sorted(n for n, (_, peak) in lm.items() if peak == 0.0)
    alive = {n: peak for n, (_, peak) in lm.items() if peak != 0.0}
    if alive:
        best = max(alive, key=lambda n: alive[n])
        worst = min(alive, key=lambda n: alive[n])
        span = (f'{alive[worst]:.4g} .. {alive[best]:.4g}' if worst != best
                else f'{alive[best]:.4g}')
        where = _short(best) if worst == best else f'{_short(worst)} .. {_short(best)}'
        print(f'{indent}  language_model: {len(alive)}/{len(lm)} non-zero,'
              f' |value| {span} ({where})')
    if dead:
        print(f'{indent}  language_model all-zero: {len(dead)} of {len(lm)}')
        for name in dead[:5]:
            print(f'{indent}    {_short(name)}')
        if len(dead) > 5:
            print(f'{indent}    ... and {len(dead) - 5} more')
    if other:
        live = sum(1 for _, peak in other.values() if peak)
        print(f'{indent}  other towers: {_plural(len(other), "lora_B tensor")}, {live} non-zero'
              ' (zeros are expected here: the SFT data is text-only)')
    if report['unknown']:
        print(f'{indent}  skipped unknown dtypes: {sorted(set(report["unknown"].values()))}')
    if [n for n, peak in alive.items() if not math.isfinite(peak)]:
        print(f'{indent}  VERDICT: DIVERGED - a lora_B holds inf/nan, so retrain at a'
              ' lower LR rather than shipping this')
        return 'DIVERGED'
    if dead:
        verdict = 'NO-OP' if len(dead) == len(lm) else 'PARTIAL'
        print(f'{indent}  VERDICT: {verdict} - the zeroed tensors above would not move,'
              ' so this adapter is not a usable update')
        return verdict
    print(f'{indent}  VERDICT: REAL - every language_model lora_B is non-zero,'
          ' so the adapter does change the model')
    return 'REAL'


# ---------------------------------------------------------------------------
# sequences
# ---------------------------------------------------------------------------

def _ids(result) -> list[int]:
    """apply_chat_template returns a list, or a BatchEncoding on some versions.

    Note the danger this guards: BatchEncoding IS a dict, and bare `list(x)`
    then yields the KEYs ('input_ids', 'attention_mask'). The standalone
    training script (v5) still had that bare list() and every DDP rank
    skipped the entire dataset with 'empty assistant continuation' because both
    renders became the 2-element key list (log 2026-10-10 23:19)."""
    if isinstance(result, dict):
        return list(result['input_ids'])
    if hasattr(result, 'input_ids'):
        return list(result.input_ids)
    return list(result)


def _as_parts(value):
    """Wrap a plain-string message body as a single text content part.

    FastModel.from_pretrained hands back Gemma 4's *processor*, and its
    apply_chat_template pre-scans every message for visual content:

        visuals = [c for c in message["content"] if c["type"] in ("image", "video")]

    A string body makes that loop walk the characters and index each one with
    "type", which is the `TypeError: string indices must be integers` this cell
    used to die on. The Gemma 4 chat template takes both shapes (it branches on
    `content is string` and `content is sequence`), so one text part renders the
    same prompt.

    Measured against the real chat_template.jinja over all training examples: the
    parts form is identical except for ONE extra space after the system turn,
    because the template's sequence branch does `item['text'] | trim + ' '`.
    That space sits in the masked prompt, so it never touches the loss.
    """
    return [{'type': 'text', 'text': value}] if isinstance(value, str) else value


def _chat_messages(messages: list[dict]) -> list[dict]:
    """Copy `messages`, rewriting every string body as a text part."""
    out = []
    for message in messages:
        message = dict(message)
        if 'content' in message:
            message['content'] = _as_parts(message['content'])
        out.append(message)
    return out


def _render(tokenizer, messages: list[dict], add_generation_prompt: bool) -> list[int]:
    """apply_chat_template that works for a processor and for a bare tokenizer."""
    kwargs = {'tokenize': True, 'add_generation_prompt': add_generation_prompt}
    try:
        return _ids(tokenizer.apply_chat_template(_chat_messages(messages), **kwargs))
    except (TypeError, KeyError):
        # No parts-based renderer: retry on the text tokenizer behind the
        # processor, which renders the same template without the visual pass.
        engine = getattr(tokenizer, 'tokenizer', None)
        if engine is None or engine is tokenizer:
            raise
        return _ids(engine.apply_chat_template(messages, **kwargs))


def build_sequence(example: dict, tokenizer, max_len: int):
    """Tokenise one example; only the assistant turn contributes to the loss.

    The system and user turns are context (labels -100). Rendering the
    conversation with and without the final assistant turn must agree on the
    prompt prefix, because apply_chat_template is deterministic.

    When the rendered sequence exceeds max_len the PROMPT is cut at the front,
    not the assistant turn at the tail. The right-truncation this cell used
    before heroically ate exactly the tokens the loss falls on: measured over
    the exported set the prompt alone runs p50 ~5.4k / max ~10.3k tokens, so at
    MAX_SEQ_LEN=8192 the tail cut (or fully skipped) the long examples - the
    same ones, the big gold patches, that carry most of the signal, and it is
    why the previous torch loader skipped examples. With
    left-truncation the loss target survives every example (BOS is kept at
    index 0), and `prompt_truncated` in the row lets the run log count how
    often the cut fired instead of hiding it in a skip.
    """
    messages = example['messages']
    if not messages or messages[-1].get('role') != 'assistant':
        raise ValueError(f"{example.get('id')}: last message is not the assistant turn")

    prompt_ids = _render(tokenizer, messages[:-1], add_generation_prompt=True)
    full_ids = _render(tokenizer, messages, add_generation_prompt=False)

    start = 0
    for a, b in zip(prompt_ids, full_ids):
        if a != b:
            break
        start += 1
    if start >= len(full_ids):
        raise ValueError(f"{example.get('id')}: empty assistant continuation")

    n = len(full_ids)
    if n <= max_len:
        input_ids, assistant_start, truncated = full_ids, start, False
    else:
        # Drop the head of the prompt: keep index 0 (BOS) and the entire tail.
        # full_ids[drop+1:] shifts down by `drop`, so the assistant turn that
        # started at `start` now starts at max(start - drop, 1) - index 0 is
        # BOS and stays masked whatever happened to the prompt.
        drop = n - max_len
        input_ids = [full_ids[0]] + full_ids[drop + 1:]
        assistant_start = max(start - drop, 1)
        truncated = True

    labels = list(input_ids)
    for i in range(min(assistant_start, len(labels))):
        labels[i] = -100
    if all(l == -100 for l in labels):
        raise ValueError(f"{example.get('id')}: no assistant tokens fit max_seq_len={max_len}")
    return {'input_ids': input_ids, 'labels': labels, 'id': example.get('id'),
            'prompt_truncated': truncated}


def make_collator(pad_token_id: int):
    import torch

    def collate(batch: list[dict]) -> dict:
        width = max(len(r['input_ids']) for r in batch)
        ids, labels, attn = [], [], []
        for r in batch:
            pad = width - len(r['input_ids'])
            ids.append(r['input_ids'] + [pad_token_id] * pad)
            labels.append(r['labels'] + [-100] * pad)
            attn.append([1] * len(r['input_ids']) + [0] * pad)
        return {
            'input_ids': torch.tensor(ids, dtype=torch.long),
            'labels': torch.tensor(labels, dtype=torch.long),
            'attention_mask': torch.tensor(attn, dtype=torch.long),
        }

    return collate


def build_rows(examples: list[dict], tokenizer, max_len: int):
    """Build rows at this exact rung; probe and Trainer use the same rows."""
    rows, skipped, truncated = [], [], 0
    for example in examples:
        try:
            row = build_sequence(example, tokenizer, max_len)
            truncated += bool(row.pop('prompt_truncated', False))
            rows.append(row)
        except ValueError as exc:
            skipped.append(str(exc))
    return rows, skipped, truncated


def preflight_batch(rows: list[dict], pad_token_id: int, batch_size: int = 1) -> dict:
    """The longest `batch_size` rows, so the probe IS the shape training runs.

    Every row is built at exactly this rung's length, so the batch's sequence
    length is the rung either way; the row COUNT is the part that has to match,
    because the cost is per token in the step. BATCH_SIZE is a documented knob,
    and a probe that kept measuring one row would under-report a step that wide
    by exactly the amount that fills the card.
    """
    ordered = sorted(rows, key=lambda row: len(row['input_ids']), reverse=True)
    return make_collator(pad_token_id)(ordered[:max(1, int(batch_size))])


# Paths chunked_causal_loss has announced in this process, so each one is
# printed once -- including the one the Trainer's wrapped model turns out to
# take, which is the line the v18 log was missing.
_LOSS_PATHS_REPORTED: set[str] = set()


# Set only around the rehearsal's single step: the per-phase numbers in the
# Trainer's own step are what separate "the prepare ate the card" from "the
# backbone did" from "the head chunks did", and 92 steps of tracing would bury
# the log instead.
_STEP_TRACE = {'on': False}


def _step_trace(tag: str) -> None:
    if not _STEP_TRACE['on']:
        return
    import torch
    gib = 1024 ** 3
    print(f'  step memory [{tag}]: allocated '
          f'{torch.cuda.memory_allocated() / gib:.2f} GiB, peak '
          f'{torch.cuda.max_memory_allocated() / gib:.2f} GiB')



def chunked_causal_loss(model, batch: dict):
    """Causal-LM loss that never materializes full-sequence fp32 logits.

    The stock loss upcasts the whole [B, S, V] logits to float at once; at
    V=262144 that transient alone exceeds a loaded L4's headroom at every
    rung. This forwards WITHOUT labels -- the model returns bf16 logits with
    no loss attached -- shifts, then runs float cross-entropy LOSS_CHUNK rows
    at a time and returns the masked mean over exactly the tokens the stock
    loss would average over (sum reduction per chunk is order-independent, so
    chunking changes nothing but the peak). Both preflight and
    ChunkedCausalTrainer call this, so a rung the ladder accepts is a rung
    training fits -- not a rung whose probe passed on a cheaper code path.

    That last sentence was false until v19, and it cost a session: the probe
    runs before the Trainer exists, so it sees the bare peft model and takes
    Path A, while training's `model` is DDP-wrapped and _logit_head could not
    find the backbone through it -- Path B, ~1 GiB more at S=1024. The wrapper
    is now unwrapped in _logit_head, and this function prints which path it
    actually used so the log states it instead of implying it.
    """
    import torch
    import torch.nn.functional as F

    labels = batch['labels']
    _step_trace('loss entry')
    inputs = {k: v for k, v in batch.items() if k != 'labels'}
    rows = labels.shape[0]
    cols = labels.shape[1] - 1
    total = None
    denom = 0
    unwrapped = _unwrap_wrappers(model)
    backbone, head = _logit_head(unwrapped)
    # Which path ran is not a detail: Path B materializes the whole [B, S, V]
    # logits, ~1 GiB at S=1024, and the v18 run OOMed in training on a rung the
    # probe had cleared because the Trainer's DDP wrapper hid the backbone --
    # from this call, not from the probe's. So the report is keyed by the path
    # AND whether a wrapper was in the way, which is what makes the log prove
    # the two runs agree instead of implying it.
    path = ('chunked head (no [B, S, V] logits)' if backbone is not None else
            'FULL FORWARD - the text backbone was not reachable, so every logit '
            'materializes here')
    key = f'{path}|wrapped={unwrapped is not model}'
    if key not in _LOSS_PATHS_REPORTED:
        _LOSS_PATHS_REPORTED.add(key)
        suffix = ' (through the Trainer wrapper)' if unwrapped is not model else ''
        print(f'loss path: {path}{suffix}')
    if backbone is not None:
        # Path A: no [B, S, V] tensor is ever built. The full-model forward
        # allocates ALL logits before any loss code runs -- 2.15 GiB at
        # S=4096, 4.29 GiB at 8192 -- which is precisely the 2.00 GiB alloc
        # the v12 ladder died on at 4096 (log 2026-10-11 02:19). Projecting
        # LOSS_CHUNK positions at a time through the (tied) output embedding
        # holds the peak at ~268 MB whatever the sequence length.
        hidden = _backbone_hidden(backbone, inputs)
        _step_trace('after backbone hidden')
        softcap = _final_logit_softcap(model)
        for b in range(rows):
            targets = labels[b, 1:]
            for start in range(0, cols, LOSS_CHUNK):
                stop = min(start + LOSS_CHUNK, cols)
                piece = head(hidden[b, start:stop, :])
                if softcap:
                    # Gemma 4 caps logits at 30.0; dropping this would change
                    # the loss and so the adapter that gets trained.
                    piece = torch.tanh(piece / softcap) * softcap
                piece = piece.float()
                part = targets[start:stop]
                term = F.cross_entropy(piece.view(-1, piece.shape[-1]), part,
                                       reduction='sum', ignore_index=-100)
                total = term if total is None else total + term
                if b == 0 and start == 0:
                    _step_trace('after chunk 0 loss')
                denom += int((part != -100).sum())
                del piece
    else:
        # Path B: this wrapper does not expose a separable text backbone and
        # output head, so fall back to the full forward. Correct, just bigger
        # -- and the log says which path ran, so a passing rung is never
        # mistaken for one that took the cheap route.
        outputs = model(**inputs)
        logits = getattr(outputs, 'logits', None)
        if logits is None:
            raise RuntimeError('the forward returned no logits, so no loss can be built')
        vocab = logits.shape[-1]
        shifted = logits[:, :-1, :]  # view, no copy; the per-chunk copy is below
        for b in range(rows):
            targets = labels[b, 1:]
            for start in range(0, cols, LOSS_CHUNK):
                stop = min(start + LOSS_CHUNK, cols)
                piece = shifted[b, start:stop, :].contiguous().float()
                part = targets[start:stop]
                term = F.cross_entropy(piece.view(-1, vocab), part,
                                       reduction='sum', ignore_index=-100)
                total = term if total is None else total + term
                denom += int((part != -100).sum())
                del piece
    if denom == 0 or total is None:
        raise RuntimeError('no unmasked label tokens in this batch')
    return total / denom


def _unwrap_wrappers(node):
    """Peel a training wrapper off the model tree.

    The v18 log proved this matters: the probe measured a 2.28 GiB peak at seq
    1024, and training then OOMed on the same rung, the same batch size and the
    same script with 4.63 GiB live -- because the Trainer wraps the model in
    DDP before any forward, and _logit_head searched `base_model`/`model`, found
    neither on the wrapper, and gave up. The training loss silently took the
    full-logits path the probe had avoided, so the ladder's verdict was about a
    code path training never runs. Unwrapping first keeps them identical.
    """
    seen: set[int] = set()
    while id(node) not in seen:
        seen.add(id(node))
        child = None
        for name in ('module', '_orig_mod'):
            candidate = getattr(node, name, None)
            if candidate is not None and candidate is not node:
                child = candidate
                break
        if child is None:
            return node
        node = child
    return node


def _logit_head(model):
    """(text backbone, output embedding) when they can be driven separately.

    Returning them lets the loss project a chunk of positions at a time
    instead of accepting a fully materialized [B, S, V] logits tensor from the
    wrapper's own head. (None, None) means this wrapper does not expose both;
    the caller then uses the plain forward.

    Wrappers come off FIRST (see _unwrap_wrappers): under DDP the model the
    Trainer hands to the loss is not the model the probe saw, and the first live
    DDP run paid for that difference -- 4.63 GiB in training against the 2.28
    GiB the ladder had just measured at the same rung.
    """
    model = _unwrap_wrappers(model)
    head = None
    getter = getattr(model, 'get_output_embeddings', None)
    if callable(getter):
        try:
            head = getter()
        except Exception:  # noqa: BLE001 - an exotic wrapper: use the fallback
            head = None
    if head is None:
        return None, None
    # The text stack sits at a different depth on each wrapper: a plain
    # CausalLM exposes it at `.model`, while a multimodal
    # Gemma4ForConditionalGeneration hides it at `.model.language_model`
    # (the checkpoint's own keys read model.language_model.layers.*). A
    # one-level lookup would miss that and silently fall back to the
    # memory-hungry full forward, so descend a few levels and take the
    # first module that really has a `layers` stack.
    base = getattr(model, 'base_model', model)
    found = []

    def collect(node, depth):
        if node is None or depth > 3:
            return
        found.append(node)
        for name in ('language_model', 'text_model', 'model'):
            collect(getattr(node, name, None), depth + 1)

    collect(getattr(base, 'model', base), 0)
    for node in found:
        if hasattr(node, 'layers') and callable(getattr(node, 'forward', None)):
            return node, head
    return None, None


def _backbone_hidden(backbone, inputs: dict):
    """Last hidden state from the text stack, ignoring vision-only inputs."""
    taken = {k: v for k, v in inputs.items()
             if k in ('input_ids', 'attention_mask', 'position_ids')}
    out = backbone(**taken, use_cache=False, return_dict=True)
    hidden = getattr(out, 'last_hidden_state', None)
    if hidden is None:
        states = getattr(out, 'hidden_states', None)
        hidden = states[-1] if states else None
    if hidden is None:
        raise RuntimeError('the text backbone returned no hidden states')
    return hidden


def _final_logit_softcap(model) -> float:
    """The checkpoint's final logit softcap (Gemma 4: 30.0), else 0.0.

    Bypassing the ForCausalLM head would silently drop this, and softcapping
    changes the loss -- so it has to be reapplied by hand. The config is the
    source of truth; it may be an attribute or a nested mapping.

    Unwrapped first for the same reason _logit_head is: a DDP wrapper has no
    `.config`, so under training this returned 0.0 while the probe applied the
    real 30.0 -- two different losses, and the adapter would have been trained
    against the wrong one.
    """
    config = getattr(_unwrap_wrappers(model), 'config', None)
    inner = (config.get('text_config') if isinstance(config, dict)
             else getattr(config, 'text_config', None))
    for holder in (config, inner):
        if holder is None:
            continue
        if isinstance(holder, dict):
            value = holder.get('final_logit_softcapping')
        else:
            value = getattr(holder, 'final_logit_softcapping', None)
        if value:
            return float(value)
    return 0.0


def report_memory(tag: str) -> None:
    """Print the resident GPU bytes so a log can be read without guessing."""
    import torch

    if not torch.cuda.is_available():
        return
    gib = 1024 ** 3
    print(f"memory [{tag}]: allocated {torch.cuda.memory_allocated() / gib:.2f} GiB, "
          f"reserved {torch.cuda.memory_reserved() / gib:.2f} GiB")


def report_params(model, tag: str) -> None:
    """Parameter bytes by module area and dtype, largest first."""
    import collections

    gib = 1024 ** 3
    totals = collections.Counter()
    areas = ('vision_tower', 'audio_tower', 'embed_tokens', 'lm_head',
             'multi_modal_projector', 'per_layer', 'layers')
    for name, param in model.named_parameters():
        low = name.lower()
        area = next((a for a in areas if a in low), name.split('.')[0] if '.' in name else name)
        dtype = str(param.dtype).replace('torch.', '')
        totals[(area, dtype)] += param.numel() * param.element_size()
    print(f"parameters [{tag}] by area/dtype:")
    for (area, dtype), size in totals.most_common(8):
        print(f"    {area:22} {dtype:8} {size / gib:7.3f} GiB")
    print(f"    {'TOTAL':22} {'':8} {sum(totals.values()) / gib:7.3f} GiB")


def park_vision_tower(model) -> None:
    """Move the image tower to CPU: the SFT data is text-only, so it is dead weight.

    Measured from the staged checkpoint's own safetensors headers (read with
    HTTP range requests, 2026-10-11): 355 bf16 tensors = 1.06 GiB, sitting
    resident on a 22.03 GiB L4 that is already ~96% full. Moving rather than
    deleting keeps the module callable, so no wrapper can trip over a None.
    """
    import gc

    import torch

    # Walk by dotted name: the tower sits at different depths per wrapper
    # (the v13 run printed "none found" for a lookup that only checked one),
    # and the checkpoint's own keys read model.vision_tower.encoder.*.
    tower = None
    for name, module in model.named_modules():
        if name.endswith('vision_tower'):
            tower = module
            break
    if tower is None:
        print('vision tower: none found; nothing parked')
        return
    gib = 1024 ** 3
    before = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
    try:
        tower.to('cpu')
    except Exception as exc:  # noqa: BLE001 - parking is an optimization, never fatal
        print(f'vision tower: could not park ({type(exc).__name__}: {exc}); left in place')
        return
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        after = torch.cuda.memory_allocated()
        print(f'vision tower parked on CPU: {before / gib:.2f} -> {after / gib:.2f} GiB allocated')


def optimizer_headroom_bytes(model) -> int:
    """What the first optimizer step really needs, in bytes.

    paged_adamw_8bit keeps two 8-bit moment states (2 bytes/param), and the
    Trainer holds fp32 master weights plus the fp32 grads already counted
    (8 bytes/param). For this adapter (11.0M trainable) that is ~110 MB. The
    old flat 1 GiB probe was ~10x too large and rejected rungs that would
    have trained fine, so it is now derived from the adapter itself with a
    safety factor.
    """
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return max(256 * 1024 ** 2, trainable * 10)


def _prove_optimizer_headroom(device, nbytes: int) -> None:
    """Allocate the optimizer's real footprint so a rung that fits backward
    also fits the first training step -- and no more than that."""
    import torch

    probe = torch.empty(int(nbytes), dtype=torch.uint8, device=device)
    probe.zero_()
    del probe


def make_chunked_trainer(base):
    """Trainer subclass whose loss is chunked_causal_loss (see above).

    A factory because Trainer is imported late in the cell (so the offline
    checks work without torch); the cell calls make_chunked_trainer(Trainer)
    at the single Trainer(...) call site.
    """

    class ChunkedCausalTrainer(base):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            loss = chunked_causal_loss(model, dict(inputs))
            if return_outputs:
                return loss, {}
            return loss

    return ChunkedCausalTrainer




# ---------------------------------------------------------------------------
# environment
# ---------------------------------------------------------------------------

def training_arguments(TrainingArguments, checkpoint_dir: Path, *,
                       learning_rate: float, max_steps: int = -1,
                       save: bool = True):
    """The one TrainingArguments the rehearsal and the real run both use.

    Identical except for three fields, and the identity is the point: a rehearsal
    that differed in batch shape, accumulation, optimizer or scheduler would
    measure a different step than the one that runs out of memory. `max_steps=1`
    with `learning_rate=0.0` makes it one real step that leaves the weights
    untouched; `save=False` keeps it from spending a checkpoint slot.
    """
    return TrainingArguments(
        output_dir=str(checkpoint_dir),
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        num_train_epochs=EPOCHS,
        max_steps=max_steps,
        learning_rate=learning_rate,
        lr_scheduler_type='cosine',
        # Transformers v5 removed `warmup_ratio`; `warmup_steps` absorbed it,
        # and a float there now means that fraction of the total steps.
        warmup_steps=0.03,
        logging_steps=1,
        save_strategy='steps' if save else 'no',
        save_steps=SAVE_STEPS,
        save_total_limit=2,
        optim='paged_adamw_8bit',
        # The probe and the step must checkpoint identically. _ensure_checkpointing
        # turns it on at load, but the Trainer is what runs the step, and v35's log
        # shows a step that cost 3.7 GiB more than the probe on the same rung - so
        # the Trainer owns this setting now instead of inheriting it.
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False},
        bf16=True,
        report_to='none',
        seed=3407,
    )


def ensure_gpu() -> None:
    import torch
    if not torch.cuda.is_available():
        sys.exit('ERROR: no GPU. Set Settings -> Accelerator to nvidiaL4 and restart the session.')
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        gib = props.total_memory / 1024 ** 3
        print(f'  GPU {i}: {props.name} ({gib:.1f} GiB)')
        if gib < 22:
            print(f'    WARNING: 31B QLoRA wants about 22 GiB; {gib:.1f} GiB may OOM. '
                  'Lower MAX_SEQ_LEN or use a bigger accelerator.')
    if not torch.cuda.is_bf16_supported():
        sys.exit(
            f'ERROR: {torch.cuda.get_device_name(0)} has no bf16 (compute capability 7.5).\n'
            '  Gemma 4 QLoRA needs bf16; float32 does not fit this model.\n'
            '  Fix: Settings -> Accelerator -> GPU nvidiaL4, then restart the session.'
        )




def newest_checkpoint(out_dir: Path) -> str | None:
    best, best_step = None, -1
    for path in out_dir.glob('checkpoint-*'):
        m = re.search(r'checkpoint-(\d+)$', path.name)
        if m and path.is_dir() and int(m.group(1)) > best_step:
            best, best_step = str(path), int(m.group(1))
    return best


def parse_target_modules(spec: str) -> list[str]:
    """Comma-separated projection names -> sorted unique list (validated)."""
    names = sorted({p.strip() for p in spec.split(',') if p.strip()})
    allowed = {'q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'}
    unknown = [n for n in names if n not in allowed]
    if not names:
        raise ValueError('--target-modules is empty')
    if unknown:
        raise ValueError(f'unknown target modules: {unknown} (allowed: {sorted(allowed)})')
    return names


def lora_recipe(rank: int, targets: list[str] | None = None) -> dict:
    """The adapter this run trains, as peft records it in adapter_config.json."""
    return {'r': rank, 'lora_alpha': rank * 2,
            'target_modules': sorted(targets if targets is not None else TARGET_MODULES)}


def lora_config_mismatch(checkpoint, recipe: dict) -> str | None:
    """Why this checkpoint cannot be resumed into this run, or None when it can.

    /kaggle/working survives a restart, so a checkpoint an earlier revision left
    in OUT_DIR is whatever newest_checkpoint() finds - and the 2026-10-11 run
    died exactly there, inside peft's load_state_dict, with ~400 lines of
    "size mismatch for ... lora_A.default.weight", AFTER the ladder had spent its
    probes and a model load. It had resumed checkpoint-13, which holds the
    pre-diet rank-16, 7-projection adapter, into the rank-8 q/v model. peft
    writes its own config next to every checkpoint, so the verdict is readable
    before Trainer is constructed instead of after it dies.

    Only the shape-defining keys are compared. r and target_modules decide which
    tensors have to match; lora_alpha decides the scale they were trained with,
    and silently resuming across a changed alpha would keep the optimizer state
    that belongs to the other one.
    """
    try:
        saved = json.loads((Path(checkpoint) / 'adapter_config.json')
                           .read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        return f'{type(exc).__name__} reading adapter_config.json'
    for key, want in recipe.items():
        got = saved.get(key)
        if key == 'target_modules' and got is not None:
            got = sorted(got)
        if got != want:
            return f'{key}={got!r} there, {want!r} here'
    return None


RESUME_META = 'resume_meta.json'


def data_id(examples: list[dict], sft_path: Path) -> dict:
    """What this run trains on, for the resume gate below.

    `/kaggle/working` survives a restart, so newest_checkpoint() can hand back
    a checkpoint from an earlier *dataset*: same recipe, fully trained, zero
    steps left to run. Resuming it re-saves its weights as this run's output -
    on 2026-10-17 final_adapter came back byte-identical to the v16 adapter it
    had resumed, with a REAL verdict and no error anywhere. The recipe check
    alone cannot catch that, so the gate also compares the training data
    itself: exact SFT bytes, example count, and template tag.
    """
    templates: dict = {}
    for ex in examples:
        tag = (ex.get('meta') or {}).get('template')
        templates[tag] = templates.get(tag, 0) + 1
    template = max(templates, key=templates.get) if templates else None
    return {'sft_bytes': sft_path.stat().st_size,
            'n_examples': len(examples),
            'template': template}


def _quarantine(out_dir: Path, names: list[str], reason: str, refused: list[str]) -> None:
    stale = out_dir / 'stale_checkpoints'
    for name in names:
        candidate = out_dir / name
        if not candidate.is_dir():
            continue
        stale.mkdir(parents=True, exist_ok=True)
        moved = stale / name
        counter = 2
        while moved.exists():
            moved = stale / f'{name}-{counter}'
            counter += 1
        candidate.rename(moved)
        refused.append(f'{name}: {reason}; moved to {moved}')


def resumable_checkpoint(out_dir: Path, recipe: dict, data: dict | None = None) -> tuple:
    """The newest checkpoint this run can load, plus the ones it cannot.

    The incompatible ones are MOVED into <out_dir>/stale_checkpoints/ rather
    than deleted: they are a trained adapter from an earlier recipe and this
    directory is often the only copy. Leaving them in place would also keep
    newest_checkpoint() - and Trainer's own save_total_limit rotation, which
    globs `checkpoint-*` in the same directory - reporting a checkpoint that no
    run can use.

    With `data` (see data_id), a checkpoint also has to come from this same
    training data: a same-recipe checkpoint from an earlier dataset resumes at
    zero steps left and silently re-saves the OLD weights. A missing or
    unreadable fingerprint counts as unknown lineage and is quarantined too -
    never resume what cannot be proven. Without `data` only the recipe is
    checked, which is how the standing tests exercise it.
    """
    refused: list[str] = []
    if data is not None:
        meta_path = out_dir / RESUME_META
        try:
            saved = (json.loads(meta_path.read_text(encoding='utf-8'))
                     if meta_path.exists() else None)
        except ValueError:
            saved = {'unreadable': True}
        if saved != data:
            if saved is None:
                reason = ('no data fingerprint on file (checkpoints predate it); '
                          f'this run trains {data!r}')
            else:
                reason = f'data {saved!r} there, {data!r} here'
            names = sorted(p.name for p in out_dir.glob('checkpoint-*')
                           if p.is_dir())
            _quarantine(out_dir, names, reason, refused)
            meta_path.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n',
                                 encoding='utf-8')
            return None, refused
    while True:
        candidate = newest_checkpoint(out_dir)
        if candidate is None:
            return None, refused
        reason = lora_config_mismatch(candidate, recipe)
        if reason is None:
            return candidate, refused
        _quarantine(out_dir, [Path(candidate).name], reason, refused)# ---------------------------------------------------------------------------
# model loading
# ---------------------------------------------------------------------------





def load_tokenizer(local_model: Path):
    """Load the attached tokenizer and apply its explicit chat template."""
    from transformers import AutoTokenizer  # noqa: E402

    tokenizer = AutoTokenizer.from_pretrained(str(local_model))
    template = local_model / 'chat_template.jinja'
    if template is not None and template.exists():
        raw = template.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        tokenizer.chat_template = raw.decode('utf-8')
        print(f'  chat template: {len(raw)} B sha256 {digest}')
        if digest == SERVED_TEMPLATE_SHA256:
            print('  template matches the served competition checkpoint')
        else:
            print('  WARNING: template differs from the served competition checkpoint;')
            print('           tokenization and loss mask may not match what gets scored')
    elif getattr(tokenizer, 'chat_template', None) is None:
        print('  WARNING: the tokenizer has no chat template and the mount has no')
        print('           chat_template.jinja, so the SFT data cannot be reproduced')
    return tokenizer


def prepare_light(model):
    """Freeze + gradient-checkpoint prep WITHOUT peft's blanket fp32 upcast.

    prepare_model_for_kbit_training() casts EVERY fp16/bf16 parameter to
    fp32 (peft/src/peft/utils/other.py; no argument skips it). On this base
    the unquantized embed_tokens + lm_head are 262144 x 2560 each (~1.3 GiB
    bf16 -> 2.6 GiB fp32, plus the bf16 original still live during the
    cast): the first live DDP attempt died exactly there on every rank -
    'OutOfMemoryError: Tried to allocate 5.25 GiB' on a 22 GiB L4 with
    17.5 GiB resident (log 2026-10-10 20:54). Nothing LoRA trains is among
    those weights, so the cast bought nothing but the OOM.

    What QLoRA actually needs for numerical stability - frozen base
    (requires_grad=False everywhere) and fp32 NORM weights - is done here,
    the way the peft authors patch it back by hand elsewhere:

        model.gradient_checkpointing_enable(...)
        model.enable_input_require_grads()
        get_peft_model(model, LoraConfig(...))          # freezes + adds adapters

    Norm weights are tiny (~100 MB all layers), so upcasting only those
    keeps the base within the single-L4 budget the header promises.
    """
    import torch

    for param in model.parameters():
        param.requires_grad = False
    norms = [n for n, p in model.named_parameters()
             if p.dtype in (torch.float16, torch.bfloat16) and 'norm' in n.lower()
             and p.__class__.__name__ != 'Params4bit']
    for name in norms:
        model.get_parameter(name).data = model.get_parameter(name).data.to(torch.float32)
    print(f'  prepare_light: upcast {len(norms)} norm weights to fp32; frozen everything '
          'else untouched (peft\'s blanket fp32 cast of the frozen embeddings is '
          'what OOMed the first DDP attempt)')
    return model


def _ensure_checkpointing(model):
    """Enable gradient checkpointing on the model and its text submodules.

    The v11 ladder died inside the FORWARD with the same allocs as the stock
    run, which should not happen with checkpointing active -- so either it
    never engaged on this multimodal model or the peak is elsewhere. Enabling
    is idempotent and every call below is a guarded, documented transformers
    API; the printed flag tells the log which case this session is in.
    """
    for candidate in (model, getattr(model, 'base_model', model)):
        enable = getattr(candidate, 'gradient_checkpointing_enable', None)
        if callable(enable):
            enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    holder = getattr(model, 'base_model', model)
    for name in ('language_model', 'model', 'text_model'):
        enable = getattr(getattr(holder, name, None), 'gradient_checkpointing_enable', None)
        if callable(enable):
            try:
                enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            except Exception:  # noqa: BLE001 - best effort; the print reports
                pass
    print(f"gradient checkpointing: {getattr(model, 'is_gradient_checkpointing', 'unknown')}")
    return model


def load_torch_model(local_model: Path) -> tuple:
    """Load the attached 4-bit base once through transformers + peft + bitsandbytes."""

    from peft import LoraConfig, get_peft_model  # noqa: E402
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig  # noqa: E402

    source = str(local_model)
    meta = json.loads((local_model / 'config.json').read_text(encoding='utf-8'))
    quant = dict(meta.get('quantization_config') or {})
    if quant.get('load_in_4bit') is not True:
        raise RuntimeError(
            f'the attached base has no 4-bit quantization_config (keys: {sorted(quant)}); '
            'refusing to download or load a different model')
    # fp16 compute overflows on Gemma 4 activations, so force bf16. Everything
    # else comes from this attached checkpoint's quantisation config.
    quant['bnb_4bit_compute_dtype'] = 'bfloat16'
    quant.pop('quant_method', None)
    print(f'  quantisation from the mount: {quant}')
    quant = BitsAndBytesConfig(**quant)

    # One GPU, not four. The 4-bit model is ~16.9 GiB and fits a single 22 GiB
    # L4, so device_map='auto' spread it "across 4 device(s)" (the 2026-10-27
    # log) for no capacity gain and paid a shard hand-off on every layer of
    # every forward and backward. Quota is session TIME, so the saving is a
    # faster step, not more cards.
    device_map = {'': 0}
    model = AutoModelForCausalLM.from_pretrained(
        source,
        quantization_config=quant,
        device_map=device_map,
    )
    devices = {str(p.device) for p in model.parameters()}
    print(f'  loaded as {type(model).__name__} across {len(devices)} device(s)')
    model = prepare_light(model)
    # Non-reentrant checkpointing keeps the recomputed region's graph correct;
    # be explicit instead of version-dependent.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=RANK,
        lora_alpha=RANK * 2,
        lora_dropout=0.0,
        bias='none',
        **TARGETS_PEFT,
        task_type='CAUSAL_LM',
    ))
    model = _ensure_checkpointing(model)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'  trainable parameters: {trainable:,}')
    print(f'  lora recipe: r={RANK} alpha={RANK * 2} targets={sorted(TARGET_MODULES)}'
          '  -> a checkpoint-* is only resumable by this same recipe')
    # Table first (everything the loader installed), then the park (what is
    # actually left on the GPU), so the two lines cannot be read as agreeing.
    report_params(model, 'after load')
    park_vision_tower(model)
    report_memory('after load')
    print(f'batch staging device: {staging_device(model)}')
    backbone, _ = _logit_head(model)
    print('chunked-head loss path (load-time check): '
          + ('available' if backbone is not None else
             'UNAVAILABLE - the full forward will materialize all logits'))
    return model, load_tokenizer(local_model)


def rung_order(max_len: int) -> list[int]:
    """The rungs to try, smallest first, ending at max_len.

    Ascending, because a rung that fails AFTER its forward completes keeps that
    forward's checkpointed saved inputs and nothing frees them. v13 cleared
    frames with traceback.clear_frames() -- which skips a frame that is still
    executing -- and v16 cleared every frame in the chain directly, walked
    __cause__/__context__, zeroed grads and collected. The v16 log's memory
    lines came back bit-identical to v15 (16.75 / 16.76 / 19.34 / 20.63 / 21.27),
    so the holder is not a Python frame at all: it is the autograd graph of a
    partially executed backward, which lives below Python. Cleanup is therefore
    not a fix, it is a hope.

    Order is the fix. Descending pays that cost before every lower rung, which
    is exactly how three ladders "failed" all the way down to 512 on a 22 MiB
    allocation while the card had 4.9 GiB free. Ascending pays it at most once,
    on the LARGEST rung, and a failure there happens inside the forward -- at
    8192 the v16 log leaked ~10 MiB, versus 2.58 GiB when the forward had
    completed -- so every rung that could actually be used is measured against a
    large rung it probes -- and the guard (affordable/pick_rung) is what decides
    whether it probes at all. v17 walked into the 4096 rung to discover it did
    not fit, held 2.58 GiB for it, and then re-probed the winner into a budget
    that could no longer hold it, so a ladder that had already measured 3584
    ended at 'no rung passed'. A failure is only cheap inside the forward (~10
    MiB at 8192, versus the rung's whole saved set when the forward completed),
    so the ladder must not spend one to find its ceiling.
    """
    return sorted({rung for rung in LADDER if rung <= max_len} | {max_len})


def step_down_rung(measured: list[tuple[int, int]], current: int,
                   tried: list[str]) -> int | None:
    """The next rung worth trying, or None when the ladder is exhausted.

    None is also the answer after three attempts: each one costs a
    forward+backward on a card that is already ~96% full, and a fourth would
    only spend the session proving the same thing.
    """
    lower = [rung for rung, _ in measured if rung < current]
    if not lower or len(tried) >= 3:
        return None
    return max(lower)


def rehearsal_cap_path(out_dir: Path) -> Path:
    return Path(out_dir) / 'rehearsal_cap.txt'


def read_rehearsal_cap(out_dir: Path, fingerprint: str) -> int | None:
    """The rung a previous failed rehearsal capped this run to, when it applies.

    A rehearsal that dies mid-step can leave memory Python cannot return: v16
    cleared every frame in the exception chain and the allocator's numbers came
    back bit-identical, so the holder is the autograd graph of a partially
    executed backward, below Python. That is why a failure cannot step down in
    the same process - the next rung would be measured on a card that is already
    full, which is exactly how v32 blamed 1024 and 512 for one failure at 1280.
    A cap makes the retry a fresh process: re-running the cell costs one model
    load, a new session costs the session. The fingerprint keeps a cap written
    for another dataset from quietly shrinking a later run.
    """
    try:
        key, _, rung = rehearsal_cap_path(out_dir).read_text(
            encoding='utf-8').strip().partition(' ')
        return int(rung) if key == fingerprint else None
    except (OSError, ValueError):
        return None


def write_rehearsal_cap(out_dir: Path, fingerprint: str, rung: int) -> None:
    path = rehearsal_cap_path(out_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'{fingerprint} {rung}\n', encoding='utf-8')


def clear_rehearsal_cap(out_dir: Path) -> None:
    """A rehearsal that worked must not leave a cap behind for the next run."""
    try:
        rehearsal_cap_path(out_dir).unlink()
    except OSError:
        pass


def budget_bytes() -> int:
    """Bytes this rank can still allocate on its GPU.

    `mem_get_info` reports what the driver has free, which already excludes the
    blocks torch is caching, so those are added back: they are reusable without
    asking the driver for anything.
    """
    import torch

    free, _ = torch.cuda.mem_get_info()
    cached = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    return int(free) + int(max(0, cached))


def predicted_need(measured: list[tuple[int, int]], seq: int) -> int | None:
    """Extrapolate a rung's peak from the two largest rungs already measured.

    The cost is a line, not a step. The 2026-10-11 log's clean runs measured
    0.94 GiB at 1024, 2.21 at 2048 and 4.85 at 4096 -- ~1.29 MB per token -- so
    `saved + constant` over-reports 2048 by 1.3 GiB and calls 4096 a dead heat
    when it is 19 MiB short. The line predicts 4096 to within 2%, which is what
    the guard needs. None until two rungs are in: below that there is nothing to
    fit the line to.
    """
    if len(measured) < 2 or seq <= measured[-1][0]:
        return None
    (seq_a, need_a), (seq_b, need_b) = measured[-2], measured[-1]
    slope = (need_b - need_a) / (seq_b - seq_a)
    return int(need_b + slope * (seq - seq_b))


def affordable(measured: list[tuple[int, int]], seq: int, budget: int) -> bool:
    """Whether a forward+backward at `seq` can be attempted with `budget` bytes.

    A probe that fails holds its graph, so the ladder pays for the mistake in
    the memory it was trying to measure; RUNG_SAFETY is what keeps the decision
    off the knife edge (4096 misses by 19 MiB, which no margin can distinguish
    from fitting).
    """
    need = predicted_need(measured, seq)
    if need is None:
        return True  # nothing measured yet: the first rung is always worth probing
    return need + TRAINER_STEP_RESERVE <= RUNG_SAFETY * budget


def pick_rung(measured: list[tuple[int, int]], budget: int) -> int | None:
    """The largest rung a real forward+backward fit AND the budget still covers.

    No re-probing: every entry is a measurement already paid for, and a probe
    run now would change the memory it is being measured against.
    """
    for seq, need in reversed(measured):
        if need + TRAINER_STEP_RESERVE <= RUNG_SAFETY * budget:
            return seq
    return None


def staging_device(model):
    """Where this batch must live: the text embedding's device, never model.device.

    The v14 ladder died on EVERY rung with "Expected all tensors to be on the
    same device, but got index is on cpu, different from other tensors on
    cuda:N". park_vision_tower had just moved the tower to CPU, and peft's
    `device` property reports a parameter's device -- the tower's, because it
    is first in parameter order. So the batch was staged on CPU while
    embed_tokens sat on cuda, and the embedding's index_select rejected it.
    Ask the embedding instead: it is the module the failing op belongs to, and
    it cannot be reordered out from under us. The old `or cuda:0` fallback was
    wrong too -- it pinned every rank but the first to GPU 0.
    """
    import torch

    getter = getattr(model, 'get_input_embeddings', None)
    if callable(getter):
        try:
            weight = getattr(getter(), 'weight', None)
        except Exception:  # noqa: BLE001 - an exotic wrapper: fall through
            weight = None
        if weight is not None and weight.device.type != 'cpu':
            return weight.device
    for param in model.parameters():
        if param.device.type == 'cuda':
            return param.device
    if torch.cuda.is_available():
        return torch.device('cuda', torch.cuda.current_device())
    return torch.device('cpu')


def reclaim_exception(exc) -> None:
    """Drop every frame an exception chain keeps alive, so the graph dies with it.

    v14 called traceback.clear_frames() here and it could not work: clear_frames
    skips a frame that is still executing (it raises RuntimeError and swallows
    it), and the frame that held the autograd graph was the one calling it.
    preflight had `loss` among its locals, `loss.grad_fn` reached every
    checkpointed block, and each of those holds its block's saved input --
    measured, exactly one [seq, hidden] bf16 tensor per layer: +2.58 GiB after
    the 4096 rung (4096 x 5376 x 2 x 61 layers), +1.29 after 2048, +0.64 after
    1024. So a failed rung permanently ate the memory every later rung needed,
    and the ladder failed all the way down to 512 on a 22 MiB allocation.

    v14's log looked clean only because every rung died at batch.to(device)
    with a device error, before `loss` existed to pin anything.

    The frames are clearable now that the tensors live in _probe_rung(), which
    has returned by the time we get here. __cause__/__context__ frames are
    walked too: they are not reachable through tb_next.
    """
    seen: set[int] = set()
    pending = [exc]
    while pending:
        node = pending.pop()
        tb = getattr(node, '__traceback__', None)
        while tb is not None:
            frame = tb.tb_frame
            if id(frame) not in seen:
                seen.add(id(frame))
                try:
                    frame.clear()
                except (RuntimeError, ValueError):
                    pass  # still executing: only its caller can drop those refs
            tb = tb.tb_next
        for link in ('__cause__', '__context__'):
            nxt = getattr(node, link, None)
            if nxt is not None and nxt is not node:
                pending.append(nxt)


def _probe_rung(model, batch: dict) -> float:
    """One real training forward+backward, returning the loss.

    A separate function on purpose: its frame holds `loss`, the hidden states
    and the chunked loss's temporaries, so after it returns (or raises) those
    locals are no longer in a frame that reclaim_exception() has to skip.
    """
    import torch  # noqa: E402

    device = staging_device(model)
    batch = {k: v.to(device) for k, v in batch.items()}
    model.train()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        loss = chunked_causal_loss(model, batch)
    value = float(loss.detach())
    if not torch.isfinite(loss.detach()):
        raise RuntimeError(f'the first-batch loss is {value}')
    loss.backward()
    torch.cuda.synchronize()
    if not any(p.grad is not None for p in model.parameters() if p.requires_grad):
        raise RuntimeError('backward produced no trainable gradients')
    _prove_optimizer_headroom(device, optimizer_headroom_bytes(model))
    return value


def preflight(model, batch: dict | None) -> str | None:
    """Run the actual training forward and backward before Trainer exists."""
    import gc  # noqa: E402
    import torch  # noqa: E402

    problem = None
    if batch is not None:
        report_memory('before forward')
        try:
            value = _probe_rung(model, batch)
            print(f'  pre-flight: forward+backward loss {value:.4f}')
            report_memory('after backward + optimizer headroom')
        except Exception as exc:  # OOM and model-specific failures both reject this rung
            problem = f'{type(exc).__name__}: {exc}'
            reclaim_exception(exc)
    if model is not None:
        model.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()
    return problem


def probe_and_measure(model, batch: dict) -> tuple[str | None, int]:
    """preflight(), plus the peak this rung really needed, in bytes.

    That peak is what the guard predicts for every rung above this one, so it is
    measured around the real forward+backward, including optimizer headroom.

    RESERVED, not allocated. The 2026-11-06 OOM is why: training died asking for
    336 MiB with 746 MiB reserved-but-unallocated, and a peak read from
    memory_allocated() scores those fragments as free budget. Cached bytes are
    only free if a later allocation happens to fit one of the holes, which is
    exactly what that allocation just failed to do -- so peak reserved is the
    honest "what this rung costs". The allocated figure stays as a floor because
    preflight()'s empty_cache() is allowed to touch the accumulated stats.
    """
    import torch

    torch.cuda.reset_peak_memory_stats()
    allocated_baseline = int(torch.cuda.memory_allocated())
    reserved_baseline = int(torch.cuda.memory_reserved())
    problem = preflight(model, batch)
    allocated_need = int(torch.cuda.max_memory_allocated()) - allocated_baseline
    reserved_need = int(torch.cuda.max_memory_reserved()) - reserved_baseline
    return problem, max(0, allocated_need, reserved_need)


def step_memory_callback(TrainerCallback, steps: int = 2):
    """A Trainer callback that prints the allocator peak of its first steps.

    The ladder's number is a probe; this one is the Trainer's, and the difference
    between them is what TRAINER_STEP_RESERVE pays for. Printing it on every run
    makes the reserve checkable against a log instead of a remembered figure: the
    v30 run could only measure its gap because it died, and a run that survives
    should still say what it cost.
    """
    class _StepMemory(TrainerCallback):
        def __init__(self):
            self.baseline = None
            self.seen = 0

        def on_train_begin(self, args, state, control, **kwargs):
            import torch
            model = kwargs.get('model')
            if model is not None:
                # The Trainer's own .to(device) brings the parked image tower
                # back; the SFT data is text-only, so park it again before the
                # first step and let the log show the drop.
                park_vision_tower(model)
            self.baseline = int(torch.cuda.memory_reserved())
            torch.cuda.reset_peak_memory_stats()
            print(f'  trainer begins: checkpointing '
                  f'{getattr(model, "is_gradient_checkpointing", "unknown")}, '
                  f'training {getattr(model, "training", "unknown")}')
            report_memory('trainer begins')
            return control

        def on_step_end(self, args, state, control, **kwargs):
            import torch
            self.seen += 1
            if self.baseline is not None and self.seen <= steps:
                peak = int(torch.cuda.max_memory_reserved()) - self.baseline
                print(f'  trainer step {state.global_step}: peak {peak / 1024 ** 3:.2f} GiB '
                      f'above baseline (the ladder reserved '
                      f'{TRAINER_STEP_RESERVE / 1024 ** 3:.2f} GiB for it)')
            return control

    return _StepMemory()


# ---------------------------------------------------------------------------
# install the adapter into the submission layout
# ---------------------------------------------------------------------------

def install_adapter(final_adapter: Path) -> Path:
    """Copy the adapter into <submission>/adapters/<slot>/ and enable the line.

    Returns (submission_root, adapter_dir, [(filename, bytes)], agent_yaml_line).
    """
    if INSTALL_IN_PLACE:
        target_root = AGENT_DIR
    else:
        target_root = WORKING_DIR / 'submission_with_adapter'
        if target_root.exists():
            shutil.rmtree(target_root)
        shutil.copytree(AGENT_DIR, target_root)

    dest = target_root / 'adapters' / ADAPTER_DIR_NAME
    dest.mkdir(parents=True, exist_ok=True)
    written, skipped = [], []
    for f in sorted(final_adapter.glob('*')):
        if f.name not in ADAPTER_FILES or f.suffix.lower() not in ALLOWED_ADAPTER_EXTENSIONS:
            skipped.append(f.name)  # the zip validator would reject other extensions
            continue
        shutil.copy2(f, dest / f.name)
        written.append((f.name, f.stat().st_size))
    if len(written) != len(ADAPTER_FILES):
        sys.exit(f'ERROR: expected {list(ADAPTER_FILES)} in {final_adapter}, found {[n for n, _ in written]};'
                 f' skipped {skipped}')
    if skipped:
        print(f'  skipped non-adapter files: {sorted(skipped)}')

    yml = target_root / 'agent.yaml'
    text = yml.read_text(encoding='utf-8')
    if re.search(r'(?m)^\s*adapter:\s*' + ADAPTER_DIR_NAME, text):
        line = f'adapter: {ADAPTER_DIR_NAME}'
    else:
        text, n = re.subn(r'(?m)^\s*#\s*adapter:\s*' + ADAPTER_DIR_NAME + r'.*$',
                          f'adapter: {ADAPTER_DIR_NAME}', text, count=1)
        if n:
            line = f'adapter: {ADAPTER_DIR_NAME} (uncommented)'
        else:
            # The mounted Dataset ships the six scored files, and its agent.yaml
            # has no `adapter:` line at all - commented or not. This branch used
            # to sys.exit here, which would throw away a finished multi-hour run
            # at [6/6]; the v31 log printed that warning before training even
            # started. Append the key instead: it is a top-level field of the
            # same mapping, so the file stays valid YAML for the harness.
            text = text.rstrip('\r\n') + f'\nadapter: {ADAPTER_DIR_NAME}\n'
            line = f'adapter: {ADAPTER_DIR_NAME} (appended)'
        yml.write_text(text, encoding='utf-8')
    return target_root, dest, written, line


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------
if __name__ == '__main__':  # True in a Kaggle cell, False when imported for testing

    print('== Cell F: LoRA SFT (stage 1) ==')
    print('\n[1/6] environment')
    # [6/6] copies the adapter into this tree and uncomments its `adapter:` line.
    # Its absence must not cost the run - the adapter is written to OUT_DIR either
    # way - so warn here and skip [6/6] rather than failing at the end of a long
    # session. Failing early would undo the copy cell's documented behaviour of
    # letting this train and leave the adapter behind.
    INSTALLABLE = (AGENT_DIR / 'agent.yaml').exists()
    if not INSTALLABLE:
        print(f'  WARNING: no submission bundle at {AGENT_DIR}')
        print('           [6/6] will be SKIPPED. The adapter is still written to')
        print(f'           {OUT_DIR / "final_adapter"}, so the run is not wasted.')
        print('           For a shippable tree, attach the submission Dataset and run the')
        print('           copy cell before this one; after training, copy these two adapter')
        print('           files into adapters/main_lora/ and enable the adapter in agent.yaml.')
    ensure_gpu()
    LOCAL_MODEL = find_local_model()
    WHEELHOUSE = find_wheelhouse()
    print('  base model:', f'attached at {LOCAL_MODEL}' if LOCAL_MODEL
          else 'MISSING - attach the Gemma 4 31B base dataset')
    if LOCAL_MODEL:
        report_base_dir(LOCAL_MODEL)
    print('  packages:  ', f'offline wheelhouse at {WHEELHOUSE}' if WHEELHOUSE
          else 'MISSING - attach the training wheelhouse')
    print('  cell revision:', SCRIPT_REVISION, '(must match the trainer log line)')
    print('  allocator:  ', os.environ.get('PYTORCH_CUDA_ALLOC_CONF', '(default)'))
    if LOCAL_MODEL is None:
        sys.exit(f'ERROR: base dataset {MODEL_DATASET} is not attached. Attach it before using GPU quota.')
    if WHEELHOUSE is None:
        sys.exit('ERROR: training wheelhouse is not attached. Attach it before '
                 'using GPU quota; no online fallback is attempted.')

    print('\n[2/6] install the training stack')
    install_training_stack(WHEELHOUSE)

    print('\n[3/6] data')
    sft_path = find_sft_data()
    examples = load_examples(sft_path)
    print(f'  {sft_path} -> {len(examples)} examples')

    print('\n[4/6] model + LoRA')
    # A kernel that still holds a failed rehearsal's graph cannot load the model
    # again: v34's teardown left 3.11 GiB live, and re-running the cell spends
    # four minutes loading before it dies. Say it in two seconds instead.
    import torch as _torch
    held_now = int(_torch.cuda.memory_allocated())
    if held_now > 1024 ** 3:
        sys.exit(f'ERROR: this kernel already holds {held_now / 1024 ** 3:.2f} GiB '
                 'of CUDA memory, so the model cannot load into what is left. '
                 'Restart the kernel (Kernel -> Restart) and Run All; the rehearsal '
                 'cap file survives a restart and starts the ladder at the rung the '
                 'failed rehearsal measured.')

    from transformers import Trainer, TrainerCallback, TrainingArguments  # noqa: E402

    try:
        model, tokenizer = load_torch_model(LOCAL_MODEL)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model.config.use_cache = False  # required for gradient checkpointing training

        measured: list[tuple[int, int]] = []  # rung -> real peak above the baseline
        rows_rung = None
        for rung in rung_order(MAX_SEQ_LEN):
            # A failed rung keeps checkpointed inputs; stop before an
            # unaffordable probe instead of spending GPU memory to rediscover it.
            budget = budget_bytes()
            if not affordable(measured, rung, budget):
                print(f'    rung {rung} needs ~{predicted_need(measured, rung) / 1024 ** 3:.2f} GiB '
                      f'+ {TRAINER_STEP_RESERVE / 1024 ** 3:.2f} GiB trainer reserve '
                      f'of the {budget / 1024 ** 3:.2f} GiB left; not probing it')
                break
            rows, skipped, truncated = build_rows(examples, tokenizer, rung)
            batch = preflight_batch(rows, tokenizer.pad_token_id, BATCH_SIZE)
            print(f'    {len(rows)} sequences at {rung}, {len(skipped)} skipped, '
                  f'{truncated} prompt-left-truncated')
            for reason in skipped[:5]:
                print(f'      SKIP {reason}')
            problem, need = probe_and_measure(model, batch)
            if problem is not None:
                sys.exit(f'ERROR: preflight failed at seq {rung}: {problem}; stopping before training')
            print(f'    rung {rung} peak {need / 1024 ** 3:.2f} GiB above baseline')
            measured.append((rung, need))
            rows_rung = rung

        chosen_rung = pick_rung(measured, budget_bytes())
        if chosen_rung is None:
            sys.exit('ERROR: no sequence length passed the training forward+backward preflight')
        if rows_rung != chosen_rung:
            rows, skipped, truncated = build_rows(examples, tokenizer, chosen_rung)
            print(f'    {len(rows)} sequences at {chosen_rung}, {len(skipped)} skipped, '
                  f'{truncated} prompt-left-truncated')
        MAX_SEQ_LEN = chosen_rung
        print(f'    pre-flight PASSED at seq {chosen_rung}; training {len(rows)} sequences')
        report_memory(f'chosen rung {chosen_rung}')
    except Exception as exc:
        sys.exit(f'ERROR: training setup/preflight failed before Trainer: {type(exc).__name__}: {exc}')

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = OUT_DIR / 'torch'
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    # Never resume a checkpoint another recipe wrote: the weights do not have
    # the shapes this model does, and peft raises inside Trainer.train() once
    # the ladder has already paid for the model load (2026-10-11).
    fingerprint = data_id(examples, sft_path)
    print(f'  data fingerprint: {fingerprint}')
    cap = read_rehearsal_cap(OUT_DIR, fingerprint)
    if cap is not None and cap < MAX_SEQ_LEN:
        print(f'  the previous failed rehearsal capped this run at seq {cap} '
              f'(was {MAX_SEQ_LEN}): one rung per process, so the card starts clean')
        MAX_SEQ_LEN = cap
        rows, skipped, truncated = build_rows(examples, tokenizer, MAX_SEQ_LEN)
        print(f'    {len(rows)} sequences at {MAX_SEQ_LEN}, {len(skipped)} skipped, '
              f'{truncated} prompt-left-truncated')
        report_memory(f'capped to seq {MAX_SEQ_LEN}')
    checkpoint, refused = resumable_checkpoint(checkpoint_dir, lora_recipe(RANK), fingerprint)
    for line in refused:
        print(f'  NOT resuming -- {line}')
    print(f'  checkpoints: {checkpoint_dir}')
    print(f'  resume point: {checkpoint or "none (fresh run)"}')

    print('\n[5/6] train')
    # The step count is the thing the previous four runs got wrong without
    # saying so: 23 steps is one pass and reads like a real schedule in a log.
    import gc  # noqa: E402 - the rehearsal loop needs it
    import torch  # noqa: E402 - installed in [2/6]

    # A probe measures a forward+backward on this model; a training step also
    # builds the optimizer, runs the whole accumulation window and takes the
    # step. v31 measured the difference: the probe cleared 1280 at 2.91 GiB
    # above baseline and the first real step reached 21.62 GiB -- 4.85 above it
    # -- and died on a 64 MiB allocation with the card full. The 1.50 GiB
    # reserve was 0.45 GiB short, and no constant can be trusted to close a gap
    # that is measured only after it has already cost a session. So the number
    # that decides the rung is the Trainer's own: rehearse ONE real step at
    # learning_rate=0.0, and step down a rung if that step OOMs. The rehearsal
    # reads the same rows in the same order (same seed, same collator), so it
    # replays the step that would have died.
    rehearsal_failures: list[str] = []
    # The baseline a clean rung has to start from, and not an assumption: v32's
    # rehearsal at 1280 OOMed from 16.77 GiB, the caught exception kept the
    # half-built step's graph alive, and the rung below started at 20.53 GiB.
    # 1024 and 512 were then measured against a card that was already full, so
    # the log blamed rungs that were never given a fair attempt.
    clean_baseline = int(torch.cuda.memory_allocated())
    while True:
        steps_per_epoch = max(1, -(-len(rows) // (BATCH_SIZE * GRAD_ACCUM)))
        print(f'  optimizer steps: {steps_per_epoch}/epoch x {EPOCHS:g} epochs = '
              f'{int(steps_per_epoch * EPOCHS)} total (was 23 at EPOCHS=1.0)')
        probe_need = dict(measured).get(MAX_SEQ_LEN, 0)
        predicted = probe_need + TRAINER_STEP_OVERHEAD
        available = budget_bytes()
        if predicted + REHEARSAL_MARGIN > available:
            # v31 and v32 both died at 1280 for the same measured reason. A rung
            # the arithmetic rules out is cheaper to skip than to OOM through.
            print(f'  not rehearsing seq {MAX_SEQ_LEN}: probe '
                  f'{probe_need / 1024 ** 3:.2f} + Trainer '
                  f'~{TRAINER_STEP_OVERHEAD / 1024 ** 3:.2f} GiB = '
                  f'{predicted / 1024 ** 3:.2f} GiB, and '
                  f'{REHEARSAL_MARGIN / 1024 ** 3:.2f} GiB spare is required of the '
                  f'{available / 1024 ** 3:.2f} GiB free')
            rehearsal_failures.append(
                f'seq {MAX_SEQ_LEN} (predicted {predicted / 1024 ** 3:.2f} GiB vs '
                f'{available / 1024 ** 3:.2f} GiB free: not attempted)')
            nxt = step_down_rung(measured, MAX_SEQ_LEN, rehearsal_failures)
            if nxt is None:
                sys.exit('ERROR: no rung the ladder measured can hold a real Trainer '
                         'step (' + '; '.join(rehearsal_failures) + '); nothing trained')
            MAX_SEQ_LEN = nxt
            rows, skipped, truncated = build_rows(examples, tokenizer, MAX_SEQ_LEN)
            print(f'  stepping down to seq {MAX_SEQ_LEN}: {len(rows)} sequences, '
                  f'{len(skipped)} skipped')
            report_memory(f'stepped down to seq {MAX_SEQ_LEN}')
            continue
        print(f'  rehearsing one real step at seq {MAX_SEQ_LEN} '
              f'(learning_rate=0.0, max_steps=1, save=False)')
        rehearsal = make_chunked_trainer(Trainer)(
            model=model,
            train_dataset=rows,
            data_collator=make_collator(tokenizer.pad_token_id),
            callbacks=[step_memory_callback(TrainerCallback)],
            args=training_arguments(TrainingArguments, checkpoint_dir,
                                    learning_rate=0.0, max_steps=1, save=False),
        )
        park_vision_tower(model)
        report_memory(f'rehearsal at seq {MAX_SEQ_LEN}')
        baseline = int(torch.cuda.memory_allocated())
        torch.cuda.reset_peak_memory_stats()
        worked = True
        _LOSS_PATHS_REPORTED.clear()  # the Trainer's own path must print
        _STEP_TRACE['on'] = True  # the next step's numbers are the ones nobody could see
        try:
            rehearsal.train()
        except Exception as exc:  # only an OOM is a rung problem, never a bug
            if 'out of memory' not in str(exc).lower():
                raise
            worked = False
            reached = int(torch.cuda.max_memory_allocated()) - baseline
            rehearsal_failures.append(
                f'seq {MAX_SEQ_LEN} (probe {probe_need / 1024 ** 3:.2f} GiB)')
            print(f'  REHEARSAL OOM at seq {MAX_SEQ_LEN}: {str(exc).splitlines()[0][:200]}')
            print(f'    the step reached {reached / 1024 ** 3:.2f} GiB above its '
                  f'{baseline / 1024 ** 3:.2f} GiB baseline before it died - a floor, '
                  f'the request that failed is not in it; the probe cleared '
                  f'{probe_need / 1024 ** 3:.2f} GiB')
            print(f'    Trainer overhead measured: {max(0, reached) / 1024 ** 3:.2f} GiB '
                  f'above the probe (TRAINER_STEP_OVERHEAD is '
                  f'{TRAINER_STEP_OVERHEAD / 1024 ** 3:.2f} GiB)')
            # A caught OOM keeps every Trainer frame, and with them the autograd
            # graph of the half-finished step -- the 3.76 GiB v32 never got back.
            # Same fix preflight needed in v14, for the same reason.
            import traceback
            for line in traceback.format_exc().splitlines()[-6:]:
                print(f'    {line}')
            reclaim_exception(exc)
        _STEP_TRACE['on'] = False
        del rehearsal
        model.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        if worked:
            clear_rehearsal_cap(OUT_DIR)
            break
        held = int(torch.cuda.memory_allocated()) - clean_baseline
        print(f'  teardown: {torch.cuda.memory_allocated() / 1024 ** 3:.2f} GiB allocated '
              f'({held / 1024 ** 3:+.2f} GiB against the '
              f'{clean_baseline / 1024 ** 3:.2f} GiB clean baseline)')
        if held > int(0.25 * 1024 ** 3):
            cap = step_down_rung(measured, MAX_SEQ_LEN, rehearsal_failures)
            where = (f'Restart the kernel (Kernel -> Restart), then Run All: this '
                     f'process still holds the failed step and cannot reload. The '
                     f'restart starts at seq {cap} on a clean card.' if cap is not None
                     else 'Restart the kernel: no rung below this one is measured.')
            if cap is not None:
                write_rehearsal_cap(OUT_DIR, fingerprint, cap)
            sys.exit(f'ERROR: the failed rehearsal at seq {MAX_SEQ_LEN} left '
                     f'{held / 1024 ** 3:.2f} GiB allocated after teardown, so every '
                     'lower rung would be measured against a card that is already full. '
                     + where)
        nxt = step_down_rung(measured, MAX_SEQ_LEN, rehearsal_failures)
        if nxt is None:
            sys.exit('ERROR: the Trainer OOMed in rehearsal at every rung the ladder '
                     'measured (' + '; '.join(rehearsal_failures) + '); nothing trained')
        MAX_SEQ_LEN = nxt
        rows, skipped, truncated = build_rows(examples, tokenizer, MAX_SEQ_LEN)
        print(f'  stepping down to seq {MAX_SEQ_LEN}: {len(rows)} sequences, '
              f'{len(skipped)} skipped')
        report_memory(f'stepped down to seq {MAX_SEQ_LEN}')

    started = time.time()
    trainer = make_chunked_trainer(Trainer)(
        model=model,
        train_dataset=rows,
        data_collator=make_collator(tokenizer.pad_token_id),
        callbacks=[step_memory_callback(TrainerCallback)],
        args=training_arguments(TrainingArguments, checkpoint_dir, learning_rate=LR),
    )
    # The ladder parked the tower before Trainer existed, and a wrapper is free
    # to have moved it back. Re-parking here is a no-op when it is still on CPU
    # and reclaims it when it is not (both cases are printed), so the footprint
    # the ladder approved is the footprint training starts with.
    park_vision_tower(model)
    report_memory('before trainer.train')
    _batches = len(trainer.get_train_dataloader())
    _spe = _batches // trainer.args.gradient_accumulation_steps
    _planned = int(_spe * EPOCHS)
    _want_per_epoch = -(-len(rows) // (BATCH_SIZE * GRAD_ACCUM))
    _want = int(_want_per_epoch * EPOCHS)
    print(f'  trainer step math: {_batches} batches, batch '
          f'{trainer.args.per_device_train_batch_size}, accum '
          f'{trainer.args.gradient_accumulation_steps}, world '
          f'{trainer.args.world_size}, {_spe}/epoch x {EPOCHS:g} = {_planned} '
          f'steps (the cell planned {_want})')
    if _planned != _want:
        print(f'  WARNING: the Trainer will run {_planned} steps, not {_want}: its '
              'dataloader was divided by devices this run does not use. The adapter '
              'will be undertrained - the numbers above name which divisor moved.')
    trainer.train(resume_from_checkpoint=checkpoint)
    print(f'  trained in {time.time() - started:.0f}s ({trainer.state.global_step} steps)')

    final_adapter = OUT_DIR / 'final_adapter'
    if final_adapter.exists():
        shutil.rmtree(final_adapter)
    model.save_pretrained(str(final_adapter))
    tokenizer.save_pretrained(str(final_adapter))
    print(f'  saved {final_adapter}')

    print('\n[6/6] install into the submission layout')
    if INSTALLABLE:
        root, dest, written, line = install_adapter(final_adapter)
        print(f'  {root}')
        for name, size in written:
            print(f'    adapters/{ADAPTER_DIR_NAME}/{name}  ({size / 1024 ** 2:.1f} MiB)')
        print(f'  agent.yaml: {line}')

        print('\n== adapter check: does the installed LoRA change the model? ==')
        verdicts = [print_adapter_report(f) for f in sorted(dest.glob('*.safetensors'))]
        if not verdicts:
            print('  no .safetensors in the installed slot, so nothing was checked')
        elif 'REAL' in verdicts:
            print('  adapter above is a real update - it does change the model')
        elif all(v == 'UNREADABLE' for v in verdicts):
            print('  the file above could not be read as an adapter, so nothing was proven')
        else:
            print('  adapter above is NOT a usable update - do not ship it')

    else:
        root, dest = None, final_adapter
        print(f'  SKIPPED: {AGENT_DIR} has no agent.yaml (see the warning at [1/6])')
        print('  the trained adapter is still here and still shippable')
        shard = dest / ADAPTER_FILES[0]
        if shard.exists():
            print('\n== adapter check: does the trained LoRA change the model? ==')
            print_adapter_report(shard)

    print('\n== done ==')
    print(f'  adapter at:      {dest}')
    if root is None:
        print('  submission root: none. Attach the submission Dataset, run the copy cell,')
        print(f'                   then copy {ADAPTER_FILES[0]} and {ADAPTER_FILES[1]}')
        print(f'                   from the path above into adapters/{ADAPTER_DIR_NAME}/')
    else:
        print(f'  submission root: {root}' + ('' if INSTALL_IN_PLACE else '  (a COPY; set INSTALL_IN_PLACE=True to edit the real bundle)'))
        if not INSTALL_IN_PLACE:
            print('  to test or ship this bundle, put this line BEFORE the packaging cell')
            print(f"  (it reads AGENT_DIR):  AGENT_DIR = Path('{root}')")
            print('  the packaging cell then writes /kaggle/working/submission.zip from it.')
    print('  next: in a fresh session, start vLLM with this bundle and A/B it')
    print('        against the base on the hold-out tasks.')
    print('  resume: re-run this cell; it picks up the newest checkpoint under')
    print(f'          {checkpoint_dir} that this same recipe wrote (anything else is')
    print('           moved to stale_checkpoints/ and the run starts fresh)')
```


## Cell P - Retired Unsloth attention probe

This diagnostic is retired with the Unsloth backend. It was executable in the returned training notebook and could spend quota on extra model forwards; `sync_cells.py --write` replaces it with a non-executable note while preserving its saved output.

<!--
- **What it did:** `repeat_kv()` in `transformers/integrations/sdpa_attention.py` unpacks
  `(batch, num_kv_heads, seq, head_dim)`, so that error means the **key** arrived with more than 4
  dims. Every Unsloth router in the chain passes query/key/value through untouched, and
  `UNSLOTH_GEMMA4_FLASH_SLIDING=0` changes nothing, so the extra dim is created earlier. Upstream
  builds the key as `self.k_proj(hidden_states).view((*hidden_states.shape[:-1], -1, head_dim))
  .transpose(1, 2)`, which leaves exactly two possibilities: the `hidden_states` reaching the
  attention was already 4-dim, or the attention copy Unsloth generated into
  `unsloth_compiled_cache/unsloth_compiled_module_gemma4.py` differs from the transformers source it
  was generated from. This cell prints both sources, prints the shape of `hidden_states` as it
  reaches each attention and the shape that reaches `repeat_kv`, then retries one short forward with
  `attn_implementation="eager"` - a separate `ALL_ATTENTION_FUNCTIONS` entry, so it skips every
  Unsloth sdpa router while still calling `repeat_kv`. It also reports the transformers / peft /
  bitsandbytes / unsloth versions and which wheels our own wheelhouse pinned, because that decides
  whether a stock transformers path is available offline.
- **What to do with it:** The saved output remains in the notebook for historical reference.
-->


## Cell Q - Check an adapter you already trained

- **Where it goes:** It is already the **last cell of the training notebook** (`notebooks/gemma-4-developer-agent-lora-sft.ipynb`, cell id `lora-sft-cell-q`), so a session that ran Cell F can just run it. The copy below is for any other session; it needs nothing from any other cell and never imports torch.
- **New or replaces:** New cell. It is a check, not part of the pipeline.
- **When to run:** Whenever you want to know whether an adapter file actually changes the model: right after Cell F's `[6/6]` prints its verdict, or in a later session once the adapter is an attached input. It costs seconds and no GPU, so it is free to run as often as you like.
- **Why it exists:** Cell F's first run ended with a check that printed `(not checked)` for all 616 `lora_B` tensors, because it only looked at their dtype - and a dtype cannot tell a trained adapter from an untrained one. peft initialises every `lora_B` to zeros, so an untouched one is still zero to the last bit, and both are stored as F32. This reads the values, so it can tell them apart.
- **What it does:** finds every `adapter_model.safetensors` under `/kaggle/input` and `/kaggle/working` (or under the `PATHS` you set at the top of the cell) and prints one verdict per file, with the range of `|value|` across the language tower's `lora_B` weights. If it finds no adapter at all, it prints the `.safetensors` files that ARE there (usually the base model's shards - which shows the mount is fine and the adapter is simply not attached), and it names any `PATHS` entry that does not exist instead of silently ignoring it.
  - `REAL` - every language-tower `lora_B` is non-zero, so the adapter moves the model. This is what a finished run looks like.
  - `NO-OP` - they are all still exactly zero; this adapter would change nothing. This is what the wheelhouse's sample adapters are.
  - `PARTIAL` - some modules never got a gradient. The zeroed names are listed; a target-modules typo looks like this.
  - `DIVERGED` - a `lora_B` holds inf/nan. Retrain at a lower learning rate.
  - `SUSPECT` - no language-tower `lora_B` at all, so it cannot affect the served model.
  It also prints `adapter_config.json` (`r`, `lora_alpha`, `lora_dropout`, `target_modules` and the base), because the rank vLLM serves the adapter with has to match (`r=16`). A trained `target_modules` can be a regex rather than a list - this adapter's is an 842 character pattern - so the cell prints a pattern's head instead of `sorted()`, which would list its characters one by one.
- **What it does NOT prove:** that the adapter helps. A non-zero adapter can still score worse than the base - only the A/B on the hold-out tasks in a fresh vLLM session shows that. Cell Q answers the narrower question "did training change anything at all?", which is worth asking because this competition's sample adapters are all-zero no-ops.
- **Where the adapter is:** `/kaggle/working/lora_out/final_adapter` in the session that trained it (it dies with the session - keep it with **Save Version -> Quick Save** plus the advanced "save output files" option, or download the two files), `/kaggle/input/<your-dataset>/...` after that, and `adapters/main_lora/` inside a packaged submission.
```python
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

# safetensors dtype -> bytes per value / (array code for the raw words, mask
# that clears the sign bit). `array` and `struct` are stdlib, so this runs with
# no torch and no numpy.
_LORA_B_WIDTH = {'F32': 4, 'F16': 2, 'BF16': 2}
_LORA_B_WORDS = {'F32': ('I', 0x7FFFFFFF), 'F16': ('H', 0x7FFF), 'BF16': ('H', 0x7FFF)}


def _peak_abs(raw: bytes, dtype: str) -> tuple[int, float]:
    """(element count, max |value|) of one lora_B tensor, in pure stdlib.

    Zeroed bytes are the no-op signature - peft initialises lora_B to zeros, so
    a lora_B that never received a gradient is still zero to the last bit - and
    the byte scan that condemns one runs at C speed. Otherwise the maximum is
    taken over the *bit patterns* rather than over floats: IEEE-754
    non-negatives are monotonic in their unsigned encoding, so clearing the sign
    bit and keeping the largest word is exactly max |value|, without ever
    materialising a million Python floats.
    """
    width = _LORA_B_WIDTH[dtype]
    if len(raw) % width:
        raise ValueError(f'{len(raw)} bytes is not a whole number of {dtype} values')
    count = len(raw) // width
    if not any(raw):
        return count, 0.0
    code, mask = _LORA_B_WORDS[dtype]
    words = array.array(code)
    words.frombytes(raw)
    if sys.byteorder == 'big':      # a safetensors payload is little-endian
        words.byteswap()
    peak = max(word & mask for word in words)
    if dtype == 'BF16':             # bfloat16 is the top half of a float32
        peak <<= 16
        code, fmt = 'I', '<f'
    elif dtype == 'F32':
        code, fmt = 'I', '<f'
    else:
        code, fmt = 'H', '<e'
    return count, struct.unpack(fmt, struct.pack('<' + code, peak))[0]


def safetensors_lora_b_report(path: Path) -> dict:
    """Peak |value| of every `lora_B` in an adapter shard, with no torch.

    A dtype cannot tell a trained adapter from an untrained one - both store
    F32 - which is why the first run's check printed "(not checked)" for all of
    them and proved nothing. The values can, so they are what gets read.

    Returns {'path', 'bytes', 'sha256', 'tensors': {name: (count, peak)},
    'unknown': {name: dtype}, 'error'}. A safetensors file is a JSON header
    plus a raw little-endian blob, so stdlib is enough. The sha256 is what
    tells two same-shaped builds apart: counts and sizes match across runs
    of one recipe, only the fingerprint differs.
    """
    report = {'path': str(path), 'bytes': 0, 'sha256': None, 'tensors': {}, 'unknown': {}, 'error': None}
    try:
        data = path.read_bytes()
        report['sha256'] = hashlib.sha256(data).hexdigest()
        header_len = struct.unpack('<Q', data[:8])[0]
        header = json.loads(data[8:8 + header_len])
        blob = data[8 + header_len:]
        report['bytes'] = len(data)
        for name, info in header.items():
            if 'lora_B' not in name:
                continue            # lora_A is random at init, so it proves nothing
            start, end = info['data_offsets']
            if info['dtype'] in _LORA_B_WIDTH:
                report['tensors'][name] = _peak_abs(blob[start:end], info['dtype'])
            else:
                report['unknown'][name] = info['dtype']
    except Exception as exc:        # noqa: BLE001 - this is a diagnostic
        report['error'] = repr(exc)
    return report


def _plural(count: int, noun: str) -> str:
    return f'{count:,} {noun}' + ('' if count == 1 else 's')


def _short(name: str) -> str:
    """`base_model.model.model.language_model.layers.7.x.lora_B.weight` -> `layers.7.x`."""
    return name.split('language_model.', 1)[-1].replace('.lora_B.weight', '')


def print_adapter_report(path: Path, indent: str = '  ') -> str:
    """Print whether one adapter shard changes the model. Returns the verdict.

    Only the language tower decides. sft_train.jsonl is text-only, so the
    vision tower's LoRA never receives a gradient and its lora_B stays at its
    zero initialisation - in a perfectly good run. Judging the file as a whole
    would call every real adapter a no-op; judging the dtype calls everything
    unproven, which is what the first run printed.
    """
    report = safetensors_lora_b_report(path)
    if report['error']:
        print(f'{indent}{path}: UNREADABLE - {report["error"]}')
        return 'UNREADABLE'
    tensors = report['tensors']
    lm = {n: v for n, v in tensors.items() if 'language_model.' in n}
    other = {n: v for n, v in tensors.items() if 'language_model.' not in n}
    values = sum(count for count, _ in tensors.values())
    print(f'{indent}{path}: {_plural(len(tensors), "lora_B tensor")},'
          f' {_plural(values, "value")}, {report["bytes"] / 1024 ** 2:.1f} MiB')
    print(f'{indent}  sha256: {report["sha256"]} (equal hashes are the same file,'
          ' so a fresh train must print a new fingerprint)')
    if not lm:
        print(f'{indent}  VERDICT: SUSPECT - no language_model lora_B at all,'
              ' so this adapter cannot change the served model')
        return 'SUSPECT'
    dead = sorted(n for n, (_, peak) in lm.items() if peak == 0.0)
    alive = {n: peak for n, (_, peak) in lm.items() if peak != 0.0}
    if alive:
        best = max(alive, key=lambda n: alive[n])
        worst = min(alive, key=lambda n: alive[n])
        span = (f'{alive[worst]:.4g} .. {alive[best]:.4g}' if worst != best
                else f'{alive[best]:.4g}')
        where = _short(best) if worst == best else f'{_short(worst)} .. {_short(best)}'
        print(f'{indent}  language_model: {len(alive)}/{len(lm)} non-zero,'
              f' |value| {span} ({where})')
    if dead:
        print(f'{indent}  language_model all-zero: {len(dead)} of {len(lm)}')
        for name in dead[:5]:
            print(f'{indent}    {_short(name)}')
        if len(dead) > 5:
            print(f'{indent}    ... and {len(dead) - 5} more')
    if other:
        live = sum(1 for _, peak in other.values() if peak)
        print(f'{indent}  other towers: {_plural(len(other), "lora_B tensor")}, {live} non-zero'
              ' (zeros are expected here: the SFT data is text-only)')
    if report['unknown']:
        print(f'{indent}  skipped unknown dtypes: {sorted(set(report["unknown"].values()))}')
    if [n for n, peak in alive.items() if not math.isfinite(peak)]:
        print(f'{indent}  VERDICT: DIVERGED - a lora_B holds inf/nan, so retrain at a'
              ' lower LR rather than shipping this')
        return 'DIVERGED'
    if dead:
        verdict = 'NO-OP' if len(dead) == len(lm) else 'PARTIAL'
        print(f'{indent}  VERDICT: {verdict} - the zeroed tensors above would not move,'
              ' so this adapter is not a usable update')
        return verdict
    print(f'{indent}  VERDICT: REAL - every language_model lora_B is non-zero,'
          ' so the adapter does change the model')
    return 'REAL'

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
```

## Cell R - Set up the working bundle, then set the arm

- **Where it goes:** In the serving notebook, right AFTER the cell that copies the Dataset into `/kaggle/working/submission`, and before Cell A. If you run it, that copy cell is redundant - Cell R rebuilds the same folder.
- **New or replaces:** New cell. It replaces the manual copy step, the separate prune cell that used to be pasted by hand for arm A, and the separate strip cell that used to be pasted by hand for arm B. Delete the prune cell when you paste this one: two cells that both touch `adapters/` is the bug this section is about.
- **When to run:** First thing in every session, before Cell A. Nothing else in the notebook can start until `/kaggle/working/submission` exists, and this is the cell that creates it.
- **Why it exists:** On 2026-10-07 the prune cell was run, three times, in a session where the working folder had never been rebuilt, and each time it died on `FileNotFoundError: /kaggle/working/submission/adapters/main_lora/adapter_model.safetensors` - a message about the adapter that hid the real cause, an empty folder. This cell looks for the bundle first and prints what it found, so that failure now names itself.
- **Delete the old prune cell.** It is not a fallback for this one. Its only job was to prune a file that this cell now rebuilds, prunes and verifies in a single run, and it copies nothing - so in a session where this cell has not run (or has run as arm B, which removes the adapter on purpose) it can only die with that `FileNotFoundError`, pointing at the adapter while the truth is a folder that does not exist. Keep exactly one bundle-setup cell in the notebook: this one.
- **What it does:** finds every `agent.yaml` under `/kaggle/input` (and every `.zip` big enough to be the bundle, because `kaggle datasets version -r zip` uploads a folder as one archive and whether the mount shows the folder or the file depends on how it got there), rebuilds `/kaggle/working/submission` from the newest one, then does the one thing that differs between the arms: arm A drops the adapter tensors vLLM refuses, arm B removes the adapter entirely.
- **Which folder it picks:** the competition mount carries a second complete-looking
  bundle at `/kaggle/input/competitions/gemma-4-developer-agent/sample_submission`,
  and its adapter is the all-zero no-op. Choosing between the two by timestamp alone
  is a coin flip, so a folder under a `sample_submission` path is ranked last: it is
  used only when nothing else is mounted, and then the cell prints a `WARNING` saying
  it would score the base model. If you ever see that warning, the Dataset is not
  attached to the session. The run for the Day 1 submission attached both and chose
  the Dataset.
- **The one knob:** the first line after the comments is `ARM = 'adapter'`. Leave it alone for arm A (the LoRA - this is the arm that gets scored). Change it to `ARM = 'base'` for arm B, the base model with no LoRA: section 3 then deletes `adapters/` and comments out the `adapter:` line in the working copy's `agent.yaml`, and section 4 confirms the working copy is ready. You do not need a separate strip cell for arm B any more. Everything above section 3 - finding the bundle and rebuilding the working copy - is identical for both arms.
- **Why the adapter has to be pruned:** the Dataset version uploaded on 2026-10-07 still holds the un-pruned adapter (its 470,580,044 byte archive matches the pre-prune build, not the 452,696,050 byte pruned one). vLLM derives each LoRA module's base name from the last dotted component of its key, the vision tower wraps its projections in `.linear`, so those 378 tensors are named `linear` and the server dies inside `check_unexpected_modules` about six minutes into startup, before it serves a single task. No server flag can skip them - the skip list is passed by the model class, not the CLI.
- **What it proves before dropping anything:** every vision `lora_B` is all zero, so `B@A` is zero for every input and the dropped pair changes no output; then that the rewritten file holds the same keys with every kept tensor bit-identical to the one that was read; then that the kept payload is exactly 489,717,760 bytes (820 tensors). The payload total is the check to trust - it counts tensor data only, so it survives a different container layout. A sha256 taken in the notebook will NOT match the locally built file (`96f8001c...`), because `save_file` lays the header out differently; that is expected and harmless.
- **What it does NOT do:** update the Kaggle Dataset. The pruned file is written into the session's working copy only, which is why this cell has to run again next session. Uploading a pruned Dataset version is still the cleaner fix, and the local `kaggle` CLI currently answers 403 on every dataset endpoint except `list`, so that upload has to happen from the Kaggle web UI.

```python
# Cell R - rebuild the working bundle, then make the adapter loadable.
#
# Run this FIRST in a session, before Cell A (`Verify the submission bundle`).
#
# It finds the attached submission Dataset and rebuilds /kaggle/working/submission.
# Cell R then verifies the adapter's SHA-256, recipe and tensor layout before any
# later cell can start vLLM. A stale dataset version is rejected with the expected
# digest and instructions, preventing an accidental score of older weights.
#
# Set ARM below:
#   ARM = 'base'     serve the base model with no LoRA. This is the v30 arm and
#                    the shipped default: v30 packs a prompt-only bundle
#                    (agent.yaml carries no adapter line), because the hidden
#                    score did not move with the LoRA (0.13 / 0.12 / 0.08 across
#                    three adapter bundles) and every adapter costs KV cache.
#   ARM = 'adapter'  keep the trained rank-8 q/v LoRA. The exact expected hash is
#                    pinned below and is the 2026-11-17 loop-v2 run (220
#                    tensors, r=8 q/v, no vision keys); adapter A/B only.
import hashlib
import json
import os
import re
import shutil
import zipfile
from pathlib import Path

# ---------------------------------------------------------------------------
# 0. which arm is this session?
# ---------------------------------------------------------------------------
# 'adapter' = arm A (keep the LoRA)   'base' = arm B (serve the base model)
ARM = 'base'
assert ARM in ('adapter', 'base'), f"ARM must be 'adapter' or 'base', not {ARM!r}"

DEST = Path('/kaggle/working/submission')
ADAPTER = DEST / 'adapters' / 'main_lora' / 'adapter_model.safetensors'
CONFIG = ADAPTER.with_name('adapter_config.json')
INPUT = Path('/kaggle/input')
EXPECTED_ADAPTER_SHA256 = '118c931ca9a2331665ee6941c933618c3acc39f9c8eafbf3fd5888e045a503a9'
EXPECTED_RECIPE = {
    'r': 8,
    'lora_alpha': 16,
    'target_modules': ['q_proj', 'v_proj'],
    'base_model_name_or_path': (
        '/kaggle/input/datasets/mitahi1810/gemma-4-31b-it-unsloth-bnb-4bit/'
        'gemma-4-31B-it-unsloth-bnb-4bit'
    ),
}


def payload_bytes(tensors):
    """Tensor data in `tensors`, excluding the safetensors header."""
    return sum(t.numel() * t.element_size() for t in tensors.values())


def lora_half(name):
    """(module name, 'lora_A' or 'lora_B') for a peft weight, else None."""
    for kind in ('lora_A', 'lora_B'):
        if name.endswith(f'.{kind}.weight'):
            return name[: -len(f'.{kind}.weight')], kind
    return None


def recipe_problems(tensors, config):
    """Why `tensors` is not the adapter `config` describes - [] when it is."""
    problems = []
    if not config:
        problems.append('there is no readable adapter_config.json beside the '
                        'adapter, so nothing can load it')
    vision = sorted(k for k in tensors if 'vision_tower' in k)
    if vision:
        problems.append(f'{len(vision)} vision_tower tensors are still here, e.g. '
                        f'{vision[0]}')
    halves = {'lora_A': {}, 'lora_B': {}}
    for name, tensor in tensors.items():
        split = lora_half(name)
        if split:
            halves[split[1]][split[0]] = tuple(tensor.shape)
    if not halves['lora_B']:
        problems.append('no lora_A/lora_B pair in the file at all - this is not a '
                        'LoRA adapter')
    else:
        ranks = ({shape[0] for shape in halves['lora_A'].values()}
                 | {shape[-1] for shape in halves['lora_B'].values()})
        rank = config.get('r')
        if rank and ranks != {rank}:
            problems.append(f'adapter_config.json says r={rank}, but the tensors were '
                            f'built with r={sorted(ranks)}')
        if set(halves['lora_A']) != set(halves['lora_B']):
            odd = sorted(set(halves['lora_A']) ^ set(halves['lora_B']))
            problems.append(f'{len(odd)} modules carry only one half of their pair, '
                            f'e.g. {odd[0]}')
        names = {name.rsplit('.', 1)[-1] for name in halves['lora_B']}
        targets = config.get('target_modules')
        if isinstance(targets, list) and set(targets) != names:
            problems.append(f'adapter_config.json targets {sorted(targets)} while the '
                            f'tensors carry {sorted(names)}')
        elif isinstance(targets, str):
            allowed = set(re.findall(r'\.([A-Za-z_][A-Za-z0-9_]*)', targets))
            if not names <= allowed:
                problems.append('the target_modules pattern does not cover '
                                f'{sorted(names - allowed)}')
    return problems


print(f'== Cell R: arm {ARM!r} ==')


# ---------------------------------------------------------------------------
# 1. find the bundle: a folder holding agent.yaml, or an archive holding one
# ---------------------------------------------------------------------------
# The competition mount also has a sample_submission folder containing a
# no-op adapter. Prefer any user Dataset bundle over that sample.
def rank(folder):
    """Higher is better: a real bundle beats the competition sample, then newest."""
    return ('sample_submission' not in folder.parts,
            (folder / 'agent.yaml').stat().st_mtime)


print('== 1. looking for the bundle under', INPUT, '==')
folders, archives = [], []
for dirpath, _, filenames in os.walk(INPUT):
    if 'agent.yaml' in filenames:
        folders.append(Path(dirpath))
    archives += [Path(dirpath) / name for name in filenames if name.endswith('.zip')]
archives = [archive for archive in archives if archive.stat().st_size > 1024]
folders.sort(key=rank)

for folder in folders:
    sample = 'sample_submission' in folder.parts
    print('   folder :', folder, '->', sorted(p.name for p in folder.iterdir()),
          '   <- competition sample, not your bundle' if sample else '')
for archive in archives:
    print('   archive:', archive, f'({archive.stat().st_size:,} bytes)')

if not folders and not archives:
    print('   nothing with agent.yaml is mounted, so this session cannot rebuild')
    print('   what IS under', INPUT, ':')
    for dirpath, _, filenames in os.walk(INPUT):
        print('     ', dirpath, sorted(filenames)[:8], f'({len(filenames)} files)')
    print('   /kaggle/working holds:',
          sorted(path.name for path in Path('/kaggle/working').iterdir()))
    raise SystemExit('attach gemma4-devagent-submission and rerun Cell R')


# ---------------------------------------------------------------------------
# 2. rebuild /kaggle/working/submission from the attached Dataset
# ---------------------------------------------------------------------------
if DEST.exists():
    shutil.rmtree(DEST)
    print('== 2. removed the previous working copy ==')

if folders:
    source = folders[-1]
    if 'sample_submission' in source.parts:
        print("   WARNING: only the competition sample submission is mounted.")
        print('   Its adapter is an all-zero no-op; attach your own Dataset.')
    print('== 2. copying', source, '==')
    shutil.copytree(source, DEST)
else:
    archive = max(archives, key=lambda path: path.stat().st_mtime)
    print('== 2. extracting', archive, '==')
    staging = Path('/tmp/_bundle_setup')
    if staging.exists():
        shutil.rmtree(staging)
    with zipfile.ZipFile(archive) as handle:
        handle.extractall(staging)
    roots = sorted({path.parent for path in staging.rglob('agent.yaml')})
    if len(roots) != 1:
        raise SystemExit(f'{archive} holds agent.yaml in {len(roots)} places: {roots}')
    shutil.copytree(roots[0], DEST)
    shutil.rmtree(staging)

print('   working copy holds:', sorted(path.name for path in DEST.iterdir()))


# ---------------------------------------------------------------------------
# 3. arm B: drop the adapter, and stop agent.yaml pointing at it
# ---------------------------------------------------------------------------
if ARM == 'base':
    print('== 3. adapter (base arm: the LoRA is not used) ==')
    adapters = DEST / 'adapters'
    had = adapters.is_dir()
    shutil.rmtree(adapters, ignore_errors=True)
    print('   adapters/ was present:', had, '| now removed:', not adapters.exists())

    agent = DEST / 'agent.yaml'
    text = agent.read_text(encoding='utf-8')
    stripped = re.sub(r'(?m)^adapter:.*$', '# adapter: none (base arm)', text)
    if stripped != text:
        agent.write_text(stripped, encoding='utf-8')
    named = [line for line in stripped.splitlines() if 'adapter:' in line]
    print('   agent.yaml adapter line:', named[:1] or '(no adapter line - already gone)')
    print('== 4. end state ==')
    print('   base arm: the working copy is ready and serves the base model.')
    print('   Do not run the cell that copies the Dataset again: that copy brings '
          'adapters/ back, and the base arm is only a base arm while it is gone.')
    print('   Next: Cell A (verify the bundle), then the cell that starts vLLM.')


# ---------------------------------------------------------------------------
# 3b. arm A: verify the trained adapter against the expected artifact
# ---------------------------------------------------------------------------
else:
    print('== 3. adapter ==')
    if not ADAPTER.is_file():
        adapters = DEST / 'adapters'
        print('   missing:', ADAPTER)
        print('   adapters/ holds:',
              sorted(path.name for path in adapters.iterdir()) if adapters.is_dir() else 'nothing')
        raise SystemExit('the adapter is missing; check the attached Dataset version')

    from safetensors.torch import load_file, save_file
    import torch

    tensors = load_file(str(ADAPTER))
    vision = sorted(name for name in tensors if 'vision_tower' in name)
    print(f'   {len(tensors)} tensors, payload {payload_bytes(tensors):,} bytes, '
          f'vision_tower keys: {len(vision)}')

    if not vision:
        print('   already pruned - nothing to do')
    else:
        moving = sorted(name for name in vision
                        if name.endswith('lora_B.weight') and int(torch.count_nonzero(tensors[name])))
        if moving:
            raise SystemExit(f'{len(moving)} vision lora_B tensors are not zero, e.g. '
                             f'{moving[:3]} - do not prune this adapter')
        keep = {name: tensor for name, tensor in tensors.items()
                if 'vision_tower' not in name}
        pruned_path = ADAPTER.with_name('adapter_model.pruned.safetensors')
        save_file(keep, str(pruned_path), metadata={'format': 'pt'})
        back = load_file(str(pruned_path))
        if set(back) != set(keep):
            raise SystemExit('the rewritten file does not hold the same key set')
        changed = [name for name in back if not torch.equal(back[name], keep[name])]
        if changed:
            raise SystemExit(f'the rewrite changed {len(changed)} tensors, e.g. {changed[:3]}')
        os.replace(pruned_path, ADAPTER)
        tensors = back
        print(f'   dropped {len(vision)} vision tensors (all lora_B zero, all lora_A '
              f'irrelevant once B is zero); kept {len(back)} tensors, every one identical')

    digest = hashlib.sha256()
    with ADAPTER.open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    actual_sha256 = digest.hexdigest()
    print('   file   :', ADAPTER)
    print('   size   :', f'{ADAPTER.stat().st_size:,} bytes')
    print('   tensors:', len(tensors), '| payload', f'{payload_bytes(tensors):,}', 'bytes | vision keys 0')
    print('   sha256 :', actual_sha256)
    if actual_sha256 != EXPECTED_ADAPTER_SHA256:
        raise SystemExit(
            'Wrong submission Dataset version: expected the 2026-11-17 loop-v2 '
            f'trained adapter sha256 {EXPECTED_ADAPTER_SHA256}, got {actual_sha256}. '
            'Select the newest gemma4-devagent-submission version in Kaggle Data, then rerun '
            'Cell R before starting vLLM.'
        )

    if not CONFIG.is_file():
        raise SystemExit(f'missing adapter config: {CONFIG}')
    config = json.loads(CONFIG.read_text(encoding='utf-8'))
    problems = recipe_problems(tensors, config)
    for field, expected in EXPECTED_RECIPE.items():
        actual = config.get(field)
        # peft records target_modules in its own order (it writes
        # ['q_proj', 'v_proj']); which modules are adapted is the recipe,
        # the order is not, so that one field is compared as a set.
        same = (set(actual) == set(expected)
                if field == 'target_modules' and isinstance(actual, list)
                else actual == expected)
        if not same:
            problems.append(f'adapter_config.json {field} is {actual!r}, '
                            f'expected {expected!r}')
    if problems:
        print('   WARNING: this adapter does not match its adapter_config.json:')
        for problem in problems:
            print('     -', problem)
        raise SystemExit('adapter recipe check failed; stop before starting vLLM')

    # The served bundle has to name the adapter: the harness reads this line to
    # attach the LoRA, and v30 shipped none (base-only by design). The base arm
    # above comments any adapter: line out, so the two arms differ by exactly one
    # line plus the weights - without this, arm 'adapter' mounts the file and
    # still serves the base model.
    agent = DEST / 'agent.yaml'
    agent_text = agent.read_text(encoding='utf-8')
    declared = re.search(r'(?m)^adapter:\s*(\S+)', agent_text)
    if declared:
        print('   agent.yaml adapter line:', declared.group(0))
    else:
        note = ('\n# ARM="adapter" (Cell R): the line below is the difference from the base\n'
                '# bundle - it is what makes the harness serve the LoRA, and Cell A checks\n'
                '# it against adapters/ before vLLM starts.\n'
                f'adapter: {ADAPTER.parent.name}\n')
        agent.write_text(agent_text.rstrip('\n') + note, encoding='utf-8')
        print(f'   agent.yaml adapter line: adapter: {ADAPTER.parent.name} (added)')

    print(f"   OK: r={config.get('r')} on {config.get('target_modules')} - exact trained adapter verified.")
    print('   Cell R verified the trained adapter fingerprint and recipe.')
    print('   Next: Cell A (verify the bundle), then the cell that starts vLLM.')
```
