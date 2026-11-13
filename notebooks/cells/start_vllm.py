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
