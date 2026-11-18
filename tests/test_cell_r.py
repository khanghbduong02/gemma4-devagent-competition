"""Exercise notebooks/cells/bundle_setup.py (Cell R) in a sandbox.

The cell's job is filesystem work plus one rewrite through safetensors. The
sandbox gives it a fake /kaggle/input and /kaggle/working and stubs torch and
safetensors.torch with numpy-backed equivalents that read and write the real
safetensors container, so the locate -> rebuild -> prune -> verify path runs for
real. Only the tensor library is faked, which is the one thing this machine does
not have.

    python tests/test_cell_r.py <case>

cases: real | pruned | zip | zip-nested | empty | no-adapter | base | base-zip |
       two-folders | only-sample | wrong-hash | wrong-recipe

`real`, `pruned`, `zip` and `zip-nested` run the adapter arm (ARM = 'adapter');
`base` and `base-zip` run the base arm (ARM = 'base'), which must leave no
`adapters/` folder and must comment out the adapter line in `agent.yaml`.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import struct
import sys
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CELL = ROOT / 'notebooks' / 'cells' / 'bundle_setup.py'
SHIPPED = ROOT / 'submission' / 'adapters' / 'main_lora' / 'adapter_model.safetensors'
SANDBOX = ROOT / '.freebuff' / 'sandbox'
WORK = SANDBOX / 'working' / 'submission'
INPUT = SANDBOX / 'input'
U8 = np.uint8
EXPECTED_ADAPTER_SHA256 = '118c931ca9a2331665ee6941c933618c3acc39f9c8eafbf3fd5888e045a503a9'
EXPECTED_BASE = (
    '/kaggle/input/datasets/mitahi1810/gemma-4-31b-it-unsloth-bnb-4bit/'
    'gemma-4-31B-it-unsloth-bnb-4bit'
)
EXPECTED_RECIPE = {
    'r': 8,
    'lora_alpha': 16,
    'target_modules': ['q_proj', 'v_proj'],
    'base_model_name_or_path': EXPECTED_BASE,
}


# --- a numpy-backed stand-in for the tensors torch would hand back -----------
class Tensor:
    def __init__(self, array: np.ndarray):
        self.array = array

    def numel(self) -> int:
        return int(self.array.size)

    def element_size(self) -> int:
        return int(self.array.itemsize)

    @property
    def shape(self) -> tuple:
        return tuple(self.array.shape)


def load_file(path: str) -> dict[str, Tensor]:
    with open(path, 'rb') as handle:
        header_len = struct.unpack('<Q', handle.read(8))[0]
        header = json.loads(handle.read(header_len).decode('utf-8'))
        blob = np.frombuffer(handle.read(), dtype=U8)
    out = {}
    for name, spec in header.items():
        if name == '__metadata__':
            continue
        if spec['dtype'] != 'F32':
            raise AssertionError(f"the stub only reads F32, not {spec['dtype']}")
        start, stop = spec['data_offsets']
        out[name] = Tensor(np.frombuffer(blob[start:stop].tobytes(),
                                         dtype=np.float32).reshape(spec['shape']))
    return out


def save_file(tensors: dict[str, Tensor], path: str, metadata=None) -> None:
    header, offset = {}, 0
    for name, tensor in tensors.items():
        size = tensor.numel() * tensor.element_size()
        header[name] = {'dtype': 'F32', 'shape': list(tensor.array.shape),
                        'data_offsets': [offset, offset + size]}
        offset += size
    raw = json.dumps(header, separators=(',', ':')).encode('utf-8')
    padded = len(raw) + (-len(raw) % 8)
    body = raw + b' ' * (padded - len(raw))
    with open(path, 'wb') as handle:
        handle.write(struct.pack('<Q', padded))
        handle.write(body)
        for tensor in tensors.values():
            handle.write(np.ascontiguousarray(tensor.array, dtype=np.float32).tobytes())


def install_stubs() -> None:
    torch = types.ModuleType('torch')
    torch.count_nonzero = lambda t: int(np.count_nonzero(t.array))
    torch.equal = lambda a, b: bool(np.array_equal(a.array, b.array))
    safetensors = types.ModuleType('safetensors')
    inner = types.ModuleType('safetensors.torch')
    inner.load_file, inner.save_file = load_file, save_file
    safetensors.torch = inner
    sys.modules.update({'torch': torch, 'safetensors': safetensors,
                        'safetensors.torch': inner})


# --- fixtures ---------------------------------------------------------------
def small_adapter() -> dict[str, Tensor]:
    lang = 'base_model.model.model.language_model.layers.0.self_attn.q_proj'
    vis = 'base_model.model.model.vision_tower.encoder.layers.0.mlp.down_proj'
    rng = np.random.default_rng(0)
    return {
        f'{lang}.lora_A.weight': Tensor(rng.standard_normal((64, 64), dtype=np.float32)),
        f'{lang}.lora_B.weight': Tensor(rng.standard_normal((64, 64), dtype=np.float32) * 0.01),
        f'{vis}.linear.lora_A.weight': Tensor(rng.standard_normal((64, 64), dtype=np.float32)),
        f'{vis}.linear.lora_B.weight': Tensor(np.zeros((64, 64), dtype=np.float32)),
    }


def small_config() -> dict:
    """The config that goes with small_adapter(): rank 64, q_proj only."""
    return {'peft_type': 'LORA', 'r': 64, 'lora_alpha': 128, 'lora_dropout': 0.0,
            'target_modules': ['q_proj'],
            'base_model_name_or_path': 'google/gemma-4-31b-it-qat-w4a16-ct'}


# --- fixture trees ----------------------------------------------------------
def build(case: str) -> None:
    if case.startswith('base-'):
        case = case[len('base-'):]
    elif case == 'base':
        case = 'real'
    if SANDBOX.exists():
        shutil.rmtree(SANDBOX)
    WORK.parent.mkdir(parents=True)
    INPUT.mkdir(parents=True)
    tree = INPUT / 'bundle'

    if case == 'empty':
        return

    if case in ('two-folders', 'only-sample'):
        sample = INPUT / 'competitions' / 'gemma-4-developer-agent' / 'sample_submission'
        sample_adapter = sample / 'adapters' / 'main_lora'
        sample_adapter.mkdir(parents=True)
        (sample / 'agent.yaml').write_text('name: sample\nadapter: main_lora\n',
                                           encoding='utf-8')
        shutil.copyfile(SHIPPED, sample_adapter / 'adapter_model.safetensors')
        shutil.copyfile(SHIPPED.with_name('adapter_config.json'),
                        sample_adapter / 'adapter_config.json')
        if case == 'only-sample':
            return
        stamp = (sample / 'agent.yaml').stat().st_mtime + 3600
        os.utime(sample / 'agent.yaml', (stamp, stamp))

    tree.mkdir()
    (tree / 'agent.yaml').write_text(
        'name: coder_agent\nmodel: gemma-4-31b-it-qat-w4a16-ct\n'
        'adapter: main_lora     # the rank-8 LoRA\ninstruction: test\n',
        encoding='utf-8')

    if case == 'no-adapter':
        (tree / 'adapters' / 'main_lora').mkdir(parents=True)
        return

    if case in ('zip', 'zip-nested'):
        staged = tree / 'adapters' / 'main_lora'
        staged.mkdir(parents=True)
        if case == 'zip-nested':
            outer = tree.parent / 'outer'
            nested = outer / 'submission'
            (nested / 'adapters' / 'main_lora').mkdir(parents=True)
            shutil.move(str(tree / 'agent.yaml'), str(nested / 'agent.yaml'))
            staged = nested / 'adapters' / 'main_lora'
        shutil.copyfile(SHIPPED, staged / 'adapter_model.safetensors')
        shutil.copyfile(SHIPPED.with_name('adapter_config.json'),
                        staged / 'adapter_config.json')
        archive_root = tree if case == 'zip' else outer
        shutil.make_archive(str(INPUT / 'submission'), 'zip', archive_root)
        shutil.rmtree(tree)
        if case == 'zip-nested':
            shutil.rmtree(outer)
        return

    staged = tree / 'adapters' / 'main_lora'
    staged.mkdir(parents=True)
    if case == 'wrong-hash':
        save_file(small_adapter(), str(staged / 'adapter_model.safetensors'))
        (staged / 'adapter_config.json').write_text(json.dumps(small_config()),
                                                    encoding='utf-8')
    else:
        shutil.copyfile(SHIPPED, staged / 'adapter_model.safetensors')
        shutil.copyfile(SHIPPED.with_name('adapter_config.json'),
                        staged / 'adapter_config.json')
        if case == 'wrong-recipe':
            config_path = staged / 'adapter_config.json'
            config = json.loads(config_path.read_text(encoding='utf-8'))
            config['base_model_name_or_path'] = 'wrong/base-model'
            config_path.write_text(json.dumps(config), encoding='utf-8')


def patched_source(arm: str = 'adapter') -> str:
    src = CELL.read_text(encoding='utf-8', newline='')
    workdir, tmpdir = str(SANDBOX / 'working'), str(SANDBOX / 'tmp' / '_bundle_setup')
    for old, new in [
        ("DEST = Path('/kaggle/working/submission')", f"DEST = Path(r'{WORK}')"),
        ("INPUT = Path('/kaggle/input')", f"INPUT = Path(r'{INPUT}')"),
        ("Path('/kaggle/working')", f"Path(r'{workdir}')"),
        ("Path('/tmp/_bundle_setup')", f"Path(r'{tmpdir}')"),
    ]:
        assert src.count(old) == 1, f'{old!r} appears {src.count(old)} times'
        src = src.replace(old, new)
    src, swapped = re.subn(r"(?m)^ARM = '(?:base|adapter)'", f"ARM = {arm!r}", src, count=1)
    assert swapped == 1, 'ARM assignment not found in bundle_setup.py'
    return src


ADAPTER_FILE = WORK / 'adapters' / 'main_lora' / 'adapter_model.safetensors'


def check_end_state(case: str, cell_error: str = '') -> bool:
    if case.startswith('base'):
        text = (WORK / 'agent.yaml').read_text(encoding='utf-8')
        ok = (not (WORK / 'adapters').exists()
              and 'adapter: none (base arm)' in text
              and '\nadapter:' not in text)
        print(f'---- assert base arm (no adapters/, adapter line commented): {ok} ----')
        return ok
    if case == 'wrong-hash':
        digest = hashlib.sha256(ADAPTER_FILE.read_bytes()).hexdigest()
        ok = ('Wrong submission Dataset version' in cell_error
              and digest != EXPECTED_ADAPTER_SHA256
              and not any('vision_tower' in k for k in load_file(str(ADAPTER_FILE))))
        print(f'---- assert wrong-hash: stale adapter rejected after prune -> {ok} ----')
        return ok
    if case == 'wrong-recipe':
        config = json.loads((ADAPTER_FILE.parent / 'adapter_config.json').read_text(
            encoding='utf-8'))
        ok = ('adapter recipe check failed' in cell_error
              and config['base_model_name_or_path'] == 'wrong/base-model')
        print(f'---- assert wrong-recipe: matching adapter with wrong config rejected -> {ok} ----')
        return ok
    if case == 'wrong-recipe':
        text = (WORK / 'agent.yaml').read_text(encoding='utf-8')
        config = json.loads((ADAPTER_FILE.parent / 'adapter_config.json').read_text(
            encoding='utf-8'))
        ok = ('adapter recipe check failed' in cell_error
              and config['base_model_name_or_path'] == 'wrong/base-model'
              and 'adapter: main_lora' in text)
        print(f'---- assert wrong-recipe: adapter config mismatch rejected -> {ok} ----')
        return ok
    if case in ('real', 'pruned', 'zip', 'zip-nested', 'two-folders'):
        chosen = (WORK / 'agent.yaml').read_text(encoding='utf-8')
        if case == 'two-folders':
            picked_right = 'gemma-4-31b-it-qat-w4a16-ct' in chosen
            print(f'---- assert two-folders: picked the real bundle, not '
                  f'competitions/.../sample_submission -> {picked_right} ----')
            if not picked_right:
                return False
        shipped = load_file(str(SHIPPED))
        tensors = load_file(str(ADAPTER_FILE))
        payload = sum(t.numel() * t.element_size() for t in tensors.values())
        want = sum(t.numel() * t.element_size() for t in shipped.values())
        vision = [k for k in tensors if 'vision_tower' in k]
        changed = [k for k in sorted(set(shipped) | set(tensors))
                   if k not in shipped or k not in tensors
                   or shipped[k].array.shape != tensors[k].array.shape
                   or not np.array_equal(shipped[k].array, tensors[k].array)]
        digest = hashlib.sha256(ADAPTER_FILE.read_bytes()).hexdigest()
        ok = (not changed and not vision and len(tensors) == len(shipped)
              and digest == EXPECTED_ADAPTER_SHA256
              and 'adapter: main_lora' in chosen
              and not cell_error)
        print(f'---- assert {case}: copied trained adapter ({len(shipped)} tensors, '
              f'{want:,} payload bytes, no vision keys, sha256 {digest}) -> {ok} '
              f'(got {len(tensors)}, {payload:,} bytes, {len(vision)} vision keys, '
              f'{len(changed)} changed tensors) ----')
        if cell_error:
            print('     the cell raised:', cell_error)
        if changed:
            print('     first differences:', changed[:3])
        return ok
    if case == 'only-sample':
        ok = 'name: sample' in (WORK / 'agent.yaml').read_text(encoding='utf-8')
        print(f'---- assert only-sample: fell back to the sample submission -> {ok} ----')
        return ok
    return True


def main() -> int:
    case = sys.argv[1]
    arm = 'base' if case.startswith('base') else 'adapter'
    build(case)
    install_stubs()
    print(f'---- case {case} (ARM={arm!r}) ----')
    cell_error = ''
    try:
        exec(compile(patched_source(arm), 'bundle_setup.py', 'exec'),
             {'__name__': '__main__'})
    except SystemExit as exc:
        cell_error = str(exc)
        print(f'---- SystemExit: {exc} ----')
    return 0 if check_end_state(case, cell_error) else 1


if __name__ == '__main__':
    sys.exit(main())
