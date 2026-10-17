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
