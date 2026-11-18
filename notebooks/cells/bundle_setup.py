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
ARM = 'adapter'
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
