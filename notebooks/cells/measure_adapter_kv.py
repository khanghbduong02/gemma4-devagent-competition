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
