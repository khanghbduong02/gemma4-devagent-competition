# Cell P - probe: where does the >4-dim key come from? Run AFTER Cell F, in the
# same session (it reuses the loaded `model`; nothing is retrained or written).
#
# Cell F dies inside trainer.train() with
#
#   ValueError: too many values to unpack (expected 4)
#
# raised by repeat_kv() in transformers/integrations/sdpa_attention.py, because
# the key handed to SDPA has more than 4 dimensions. Every function in the
# Unsloth router chain passes query/key/value through untouched, and
# UNSLOTH_GEMMA4_FLASH_SLIDING=0 changes nothing, so the extra dimension is
# created before the attention interface is reached.
#
# transformers builds the key as
#
#   hidden_shape = (*hidden_states.shape[:-1], -1, self.head_dim)
#   key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
#
# so a 5-D key means exactly one of:
#
#   (a) hidden_states arriving at the attention was already 4-D, or
#   (b) the copy of the attention Unsloth generated into
#       unsloth_compiled_cache builds key/value differently from the
#       transformers source it was generated from.
#
# The probe decides between them, then tries attn_implementation='eager' (which
# skips every Unsloth sdpa router) as a possible way around it. All of it is
# read-only: the hooks are removed and the monkeypatches undone in finally
# blocks, and nothing is written to /kaggle/working.
import inspect
import sys
import traceback
from pathlib import Path

import torch

if globals().get('model') is None:
    raise SystemExit('ERROR: run this AFTER Cell F in the same session - it needs the loaded `model`.')

print('== Cell P: attention-shape probe ==')
print('  python', sys.version.split()[0], '| torch', torch.__version__)

for name in ('transformers', 'accelerate', 'peft', 'bitsandbytes', 'unsloth', 'unsloth_zoo'):
    try:
        module = __import__(name)
        print(f'  {name:14s} {getattr(module, "__version__", "version unknown")}')
    except Exception as exc:  # noqa: BLE001 - reporting it is the whole point
        print(f'  {name:14s} MISSING  ({exc!r})')

# ---------------------------------------------------------------------------
# what our own wheelhouse pinned (decides whether a stock path needs staging)
# ---------------------------------------------------------------------------
for wh in sorted(Path('/kaggle/input').glob('**/wheelhouse')):
    if not wh.is_dir():
        continue
    names = sorted(p.name for p in wh.glob('*.whl'))
    print(f'  wheelhouse {wh}: {len(names)} wheels')
    for name in names:
        if any(k in name.lower() for k in
               ('transformers', 'peft', 'bitsandbytes', 'accelerate', 'unsloth', 'torch')):
            print('    ', name)

# ---------------------------------------------------------------------------
# (b) the compiled copy Unsloth generated, against the transformers original
# ---------------------------------------------------------------------------
compiled = Path('/kaggle/working/unsloth_compiled_cache/unsloth_compiled_module_gemma4.py')
if compiled.exists():
    lines = compiled.read_text(encoding='utf-8').splitlines()
    hits = [i for i, line in enumerate(lines) if 'attention_interface(' in line]
    print(f'  compiled module: {len(lines)} lines, {len(hits)} attention_interface call(s)')
    for hit in hits[:2]:
        starts = [i for i, line in enumerate(lines[:hit + 1])
                  if line.startswith('def Gemma4TextAttention_forward')]
        lo = starts[0] if starts else max(0, hit - 34)
        hi = min(len(lines), hit + 3)
        print(f'  --- compiled lines {lo + 1}-{hi} ---')
        for i in range(lo, hi):
            print(f'  {i + 1:5d}  {lines[i]}')
else:
    print('  compiled module not found:', compiled)

try:
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextAttention
    print('  --- transformers Gemma4TextAttention.forward (the source it copies) ---')
    for line in inspect.getsource(Gemma4TextAttention.forward).splitlines():
        print('  ', line)
except Exception:  # noqa: BLE001 - diagnostic
    traceback.print_exc(limit=1)

# ---------------------------------------------------------------------------
# (a) what actually reaches the attention, and what reaches repeat_kv
# ---------------------------------------------------------------------------
import transformers.integrations.sdpa_attention as sdpa_attention  # noqa: E402
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS  # noqa: E402

attentions = [m for m in model.modules()
              if type(m).__name__.startswith('Gemma4Text') and type(m).__name__.endswith('Attention')]
if attentions:
    print(f'  {len(attentions)} text attention modules; first is {type(attentions[0]).__name__}'
          f' from {type(attentions[0]).__module__}')
else:
    print('  NO Gemma4Text*Attention modules found')


hidden_seen = []


def show_hidden(module, args, kwargs):
    if len(hidden_seen) >= 4:
        return
    states = kwargs.get('hidden_states', args[0] if args else None)
    shape = tuple(states.shape) if torch.is_tensor(states) else None
    hidden_seen.append(shape)
    print(f'  hidden_states -> layer {getattr(module, "layer_idx", None)}'
          f' sliding={getattr(module, "is_sliding", None)}'
          f' head_dim={getattr(module, "head_dim", None)}: {shape}')


hooks = [m.register_forward_pre_hook(show_hidden, with_kwargs=True) for m in attentions]

entry = ALL_ATTENTION_FUNCTIONS['sdpa']
print(f'  sdpa entry now: {getattr(entry, "__module__", "?")}.{getattr(entry, "__name__", "?")}')
calls = []


def watch_sdpa(module, query, key, value, attention_mask, *args, **kwargs):
    if len(calls) < 4:
        calls.append((type(module).__name__, getattr(module, 'layer_idx', None),
                      getattr(module, 'is_sliding', None),
                      tuple(query.shape), tuple(key.shape), tuple(value.shape)))
    return entry(module, query, key, value, attention_mask, *args, **kwargs)


real_repeat_kv = sdpa_attention.repeat_kv
repeat_kv_saw = []


def watch_repeat_kv(hidden_states, n_rep):
    if not repeat_kv_saw:
        repeat_kv_saw.append(tuple(hidden_states.shape))
        print(f'  repeat_kv received {tuple(hidden_states.shape)} (n_rep={n_rep})')
    return real_repeat_kv(hidden_states, n_rep)


ALL_ATTENTION_FUNCTIONS['sdpa'] = watch_sdpa
sdpa_attention.repeat_kv = watch_repeat_kv

ids = torch.tensor([[2, 100, 200, 300, 400, 500, 600, 700]], device='cuda:0')
mask = torch.ones_like(ids)


def one_forward(note: str) -> bool:
    try:
        with torch.no_grad():
            out = model(input_ids=ids, attention_mask=mask, use_cache=False)
        print(f'  {note}: forward OK, logits {tuple(out.logits.shape)}')
        return True
    except Exception as exc:  # noqa: BLE001 - diagnostic
        print(f'  {note}: {type(exc).__name__}: {exc}')
        return False


def configs_with_attn_impl():
    """Every config object a Gemma4 attention can read _attn_implementation from."""
    base = getattr(model, 'base_model', model)
    base = getattr(base, 'model', base)
    found = []
    for cfg in (getattr(base, 'config', None),
                getattr(getattr(base, 'config', None), 'text_config', None)):
        if cfg is not None and hasattr(cfg, '_attn_implementation'):
            found.append(cfg)
    return found


try:
    if not one_forward('sdpa'):
        # 'eager' is a separate ALL_ATTENTION_FUNCTIONS entry, so this skips
        # every Unsloth sdpa router. It still calls repeat_kv, so it can only
        # pass if the shapes were fine all along and the routing was the fault.
        cfgs = configs_with_attn_impl()
        before = [(cfg, cfg._attn_implementation) for cfg in cfgs]
        for cfg in cfgs:
            cfg._attn_implementation = 'eager'
        print('  retrying with _attn_implementation="eager" on',
              ', '.join(type(c).__name__ for c in cfgs) or 'nothing (no config found)')
        eager_ok = one_forward('eager')
        for cfg, old in before:
            cfg._attn_implementation = old
        print('  eager verdict:',
              'WORKS - the Unsloth sdpa routers are the fault'
              if eager_ok else
              'ALSO FAILS - the attention body itself produces the bad shape')
finally:
    for hook in hooks:
        hook.remove()
    ALL_ATTENTION_FUNCTIONS['sdpa'] = entry
    sdpa_attention.repeat_kv = real_repeat_kv

print('  --- shapes the attention produced ---')
for call in calls:
    print('   ', call)
if not calls:
    print('    (none - the attention holds a cached reference to the sdpa entry, so the')
    print('     repeat_kv line above is the authoritative reading)')

print('  == read it like this ==')
print('    hidden_states 3-D + repeat_kv input 5-D  -> the compiled attention body is the fault')
print('    hidden_states 4-D at layer 0             -> the caller is the fault, not the attention')
print('    eager works                              -> set attn_implementation="eager" and retrain')
