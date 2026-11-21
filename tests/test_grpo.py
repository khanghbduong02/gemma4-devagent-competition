#!/usr/bin/env python3
"""Checks for training/mini_swe_env.py and training/grpo.py.

Run as a script, like the rest of tests/:

    python tests/test_grpo.py

Exits 0 only if every check passes. No torch, no GPU, about half a minute.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from training.grpo import (SoftmaxPolicy, behavior_clone, evaluate,  # noqa: E402
                           group_advantages, surrogate_coef, train_grpo)
from training.mini_swe_env import MiniSWE, env_factory  # noqa: E402

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


# 1. the environment is deterministic for a seed and an action sequence
seq = [0, 1, 2, 2, 3, 4, 4, 4]
def rollout(seed):
    env = MiniSWE(seed=seed)
    obs, rs = env.reset(), []
    for a in seq:
        obs, r, done, _ = env.step(a)
        rs.append(round(r, 6))
        if done:
            break
    return rs, env.test_pass

a, b = rollout(7), rollout(7)
check("env determinism: same seed + actions -> same rewards", a == b, f"{a[0]}..{a[-1]}")

# 2. group advantage is exactly zero when the group is constant
z1 = group_advantages([0.0, 0.0, 0.0, 0.0])
z2 = group_advantages([1.0, 1.0, 1.0])
mixed = group_advantages([1.0, 0.0, 0.0, 0.0])
check("all-zero group has zero advantage", np.allclose(z1, 0.0))
check("all-one group has zero advantage", np.allclose(z2, 0.0))
check("mixed group has zero mean and unit scale",
      abs(float(mixed.mean())) < 1e-9 and abs(float(mixed.std()) - 1.0) < 1e-6,
      f"mean={mixed.mean():.2e} std={mixed.std():.4f}")

# 3. clipping kills the gradient once the ratio leaves the trust region
check("clipped ratio (3.0) gives zero gradient for a positive advantage",
      surrogate_coef(1.0, 3.0, 0.2) == 0.0)
check("in-range ratio gives the REINFORCE gradient",
      abs(surrogate_coef(1.0, 1.0, 0.2) + 1.0) < 1e-12)

# 4. the SFT warm start reproduces the pacing policy
sparse = env_factory(shape=0.0)
full = SoftmaxPolicy(seed=1)
behavior_clone(full, sparse, epochs=150)
s_full = evaluate(sparse, full)
check("behaviour cloning reaches the demonstration policy", s_full >= 0.9, f"success={s_full:.2f}")

# 5. GRPO lifts a halfway-trained policy under the sparse reward
partial = SoftmaxPolicy(seed=1)
behavior_clone(partial, sparse, epochs=6)
s0 = evaluate(sparse, partial)
hist = train_grpo(partial, sparse, group=8, updates=60, seed=2)
s1 = hist["success"][-1]
check("GRPO improves a partial SFT policy (sparse reward, G=8)",
      s1 >= s0 + 0.3, f"{s0:.2f} -> {s1:.2f}")

# 6. a constant reward cannot move the weights
zv = SoftmaxPolicy(seed=1)
behavior_clone(zv, sparse, epochs=6)
before = zv.W.copy()
train_grpo(zv, sparse, group=8, updates=15, seed=2, zero_variance=True)
moved = float(np.abs(zv.W - before).sum())
check("zero-variance reward moves no weights", moved == 0.0, f"moved={moved:.2e}")

# 7. a cold policy under the sparse reward starts with dead groups
cold = SoftmaxPolicy(seed=1)
h_cold = train_grpo(cold, sparse, group=8, updates=11, seed=2)
check("cold + sparse: most groups carry no advantage at update 1",
      h_cold["zero_group_frac"][0] >= 0.8, f"all-zero={h_cold['zero_group_frac'][0]:.0%}")

failed = [r for r in RESULTS if not r[1]]
print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
if failed:
    for name, _, detail in failed:
        print(f"  failed: {name} {detail}")
    sys.exit(1)
