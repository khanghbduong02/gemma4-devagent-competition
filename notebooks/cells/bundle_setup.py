# Cell R - rebuild the working bundle, then make the adapter loadable.
#
# Run this FIRST in a session, before Cell A (`Verify the submission bundle`).
#
# Why it exists. Every session has to rebuild /kaggle/working/submission from
# the attached Dataset, and on 2026-10-07 the prune cell was run without that
# rebuild - three times - and died on
#     FileNotFoundError: /kaggle/working/submission/adapters/main_lora/
#                        adapter_model.safetensors
# a message that points at the adapter and says nothing about the real cause (an
# empty working folder). This cell finds the bundle first, prints what it found,
# and only then touches the adapter - so the same mistake now reports itself
# instead of looking like a missing file.
#
# That old cell is obsolete - delete it. It is not a fallback for this one: it
# copies nothing, so before this cell has rebuilt the working copy it can only
# die, and in the base arm it dies as well, because that arm removes the adapter
# on purpose. Nothing except this cell creates /kaggle/working/submission.
#
# It handles both arms, so there is no second cell to remember. Set ARM below:
#   ARM = 'adapter'  arm A - keep the LoRA. The adapter must be pruned, because
#                    the Dataset version uploaded on 2026-10-07 still holds the
#                    un-pruned one and an un-pruned adapter cannot be served:
#                    vLLM builds its LoRA target set from the last dotted
#                    component of each module name, the vision tower wraps its
#                    projections in `linear`, so those 378 tensors have the base
#                    name "linear" and the server dies inside
#                    check_unexpected_modules ~6 minutes into startup, before it
#                    serves one task:
#                        ValueError: expected target modules in {'gate_proj',
#                        'v_proj', ...} but received
#                        ['vision_tower.encoder.layers.0.mlp.down_proj.linear', ...]
#                    There is no server flag for this - the skip list is passed
#                    by the model class, not the CLI - so the tensors have to go.
#                    docs/training_plan.md has the full failure and the proof
#                    that dropping them changes no output.
#   ARM = 'base'     arm B - the base model with no LoRA at all. adapters/ is
#                    removed and agent.yaml stops naming it.
#
# End state asserted below for arm A: adapters/main_lora/adapter_model.safetensors
# holds no vision_tower key and one paired lora_A/lora_B per module (see 4).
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

# What counts as "the right adapter" is read off the file itself instead of being
# pinned to a byte count. The old check compared the payload with a hard-coded
# 489,717,760 - the rank-16, 7-projection adapter - so as soon as the recipe moved
# to rank 8 on q/v it printed a WARNING that read like a fault. What actually
# decides whether a server can load the file is checked below: no vision_tower
# key, one lora_A/lora_B pair per module, and the rank the config records. A hash
# taken here is still not comparable with a locally built file, because torch's
# save_file lays the header out differently.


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
# The competition mount carries a second folder with an agent.yaml in it,
# /kaggle/input/competitions/<slug>/sample_submission, whose adapter is the
# all-zero no-op. Picking it by mtime alone is a coin flip, so it is ranked
# last: it is only used when nothing else is mounted, and then it says so.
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
archives = [a for a in archives if a.stat().st_size > 1024]
folders.sort(key=rank)

for folder in folders:
    sample = 'sample_submission' in folder.parts
    print('   folder :', folder, '->', sorted(p.name for p in folder.iterdir()),
          "   <- the competition sample submission, not your bundle" if sample else '')
for archive in archives:
    print('   archive:', archive, f'({archive.stat().st_size:,} bytes)')

if not folders and not archives:
    print('   nothing with agent.yaml is mounted, so this session cannot rebuild')
    print('   what IS under', INPUT, ':')
    for dirpath, _, filenames in os.walk(INPUT):
        print('     ', dirpath, sorted(filenames)[:8], f'({len(filenames)} files)')
    print('   /kaggle/working holds:',
          sorted(p.name for p in Path('/kaggle/working').iterdir()))
    raise SystemExit('attach the Dataset (or add the missing files to /kaggle/input) '
                     'and run this cell again')

# ---------------------------------------------------------------------------
# 2. rebuild /kaggle/working/submission from it
# ---------------------------------------------------------------------------
# `kaggle datasets version -r zip` uploads a folder as one .zip, and whether the
# mount shows the folder or the archive depends on how it was uploaded, so both
# are handled. The working copy is never wiped unless a source was found.
if DEST.exists():
    shutil.rmtree(DEST)
    print('== 2. removed the previous working copy ==')

if folders:
    source = folders[-1]
    if 'sample_submission' in source.parts:
        print("   WARNING: nothing but the competition's sample submission is mounted.")
        print('   Its adapter is an all-zero no-op, so this would score the base model.')
        print('   Attach your own Dataset before running the scored session.')
    print('== 2. copying', source, '(the best candidate: a real bundle beats the sample '
          'submission, then newest agent.yaml) ==')
    shutil.copytree(source, DEST)
else:
    archive = max(archives, key=lambda p: p.stat().st_mtime)
    print('== 2. extracting', archive, '==')
    staging = Path('/tmp/_bundle_setup')
    if staging.exists():
        shutil.rmtree(staging)
    with zipfile.ZipFile(archive) as handle:
        handle.extractall(staging)
    roots = sorted({p.parent for p in staging.rglob('agent.yaml')})
    if len(roots) != 1:
        raise SystemExit(f'{archive} holds agent.yaml in {len(roots)} places: {roots}')
    shutil.copytree(roots[0], DEST)
    shutil.rmtree(staging)

print('   working copy holds:', sorted(p.name for p in DEST.iterdir()))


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
# 3b. arm A: does the adapter still carry the vision tower?
# ---------------------------------------------------------------------------
else:
    print('== 3. adapter ==')
    if not ADAPTER.is_file():
        adapters = DEST / 'adapters'
        print('   missing:', ADAPTER)
        print('   adapters/ holds:',
              sorted(p.name for p in adapters.iterdir()) if adapters.is_dir() else 'nothing')
        print('   an empty adapters/ means the mounted Dataset version is missing the '
              'file - or, if you meant arm B, set ARM = \'base\' at the top')
        print('   (if the last thing you ran was the old standalone prune cell, this '
              'is the same mistake: it copies nothing, so it cannot work before this '
              'cell has rebuilt the working copy)')
        raise SystemExit('the adapter is not in the working copy - see the listing above')

    from safetensors.torch import load_file, save_file
    import torch

    tensors = load_file(str(ADAPTER))
    vision = sorted(k for k in tensors if 'vision_tower' in k)
    print(f'   {len(tensors)} tensors, payload {payload_bytes(tensors):,} bytes, '
          f'vision_tower keys: {len(vision)}')

    if not vision:
        print('   already pruned - nothing to do')
    else:
        # vLLM refuses these tensors itself, but it refuses them by killing the
        # server, so check before spending the tensors: a vision lora_B that is
        # all zero makes B@A zero for every input, which is what makes dropping
        # the pair a no-op. If one is not zero, this adapter is not the one this
        # cell knows.
        moving = sorted(k for k in vision
                        if k.endswith('lora_B.weight') and int(torch.count_nonzero(tensors[k])))
        if moving:
            raise SystemExit(f'{len(moving)} vision lora_B tensors are not zero, e.g. '
                             f'{moving[:3]} - do not prune this adapter')
        keep = {k: v for k, v in tensors.items() if 'vision_tower' not in k}
        # Write beside the original and swap only after the rewrite is verified,
        # so a crash here cannot leave a half-written adapter behind.
        pruned_path = ADAPTER.with_name('adapter_model.pruned.safetensors')
        save_file(keep, str(pruned_path), metadata={'format': 'pt'})
        back = load_file(str(pruned_path))
        if set(back) != set(keep):
            raise SystemExit('the rewritten file does not hold the same key set')
        changed = [k for k in back if not torch.equal(back[k], keep[k])]
        if changed:
            raise SystemExit(f'the rewrite changed {len(changed)} tensors, e.g. {changed[:3]}')
        os.replace(pruned_path, ADAPTER)
        tensors = back
        print(f'   dropped {len(vision)} vision tensors (all lora_B zero, all lora_A '
              f'irrelevant once B is zero); kept {len(back)} tensors, every one identical')

    # -----------------------------------------------------------------------
    # 4. end state
    # -----------------------------------------------------------------------
    digest = hashlib.sha256()
    with ADAPTER.open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)

    payload = payload_bytes(tensors)
    print('== 4. end state ==')
    print('   file   :', ADAPTER)
    print('   size   :', f'{ADAPTER.stat().st_size:,} bytes')
    print('   tensors:', len(tensors), '| payload', f'{payload:,}', 'bytes | vision keys 0')
    print('   sha256 :', digest.hexdigest())

    config = json.loads(CONFIG.read_text(encoding='utf-8')) if CONFIG.is_file() else {}
    problems = recipe_problems(tensors, config)
    if problems:
        print('   WARNING: this is not the adapter agent.yaml names:')
        for problem in problems:
            print('     -', problem)
        print('   check which adapter this is before starting the server.')
    else:
        print(f"   OK: r={config.get('r')} on {config.get('target_modules')} - the "
              'recipe adapter_config.json records, and nothing above has to be undone.')
        print('   Do not run the cell that copies the Dataset again: that copy is the '
              'un-pruned adapter, and the server rejects it.')
        print('   Next: Cell A (verify the bundle), then the cell that starts vLLM.')
