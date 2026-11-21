#!/usr/bin/env python3
"""Checks for the dense-reward parser in training/rl_reward_audit.py.

The audit's new table is only as good as its reading of `test_output`, and a
mis-parse would silently move every number in docs/rl_reward_audit.md. These
cases are the exact strings the returned batches carry.

Run: python tests/test_reward_fraction.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))

from rl_reward_audit import mixed_rates, test_fraction  # noqa: E402

CASES = [
    # (grader log, expected fraction) - None means "no summary line at all".
    ("", None),
    ("STDOUT:\n\nSTDERR:\n\n", None),
    ("4 passed in 0.05s", 1.0),
    ("1 failed, 10 passed in 2.31s", 10 / 11),
    ("1 error in 0.51s", 0.0),
    ("============ 2 failed, 3 passed, 1 warning in 1.2s ============", 3 / 5),
    # Two summaries: the one covering more tests is the grader's final tally.
    ("1 failed in 0.10s\n3 passed, 1 failed in 0.20s", 3 / 4),
    # A collection error still reaches the grader and scored no tests.
    ("ERROR collecting tests/test_x.py\n1 error in 0.51s", 0.0),
]


def main() -> int:
    failures = 0

    for text, want in CASES:
        got = test_fraction(text)
        ok = (got is None and want is None) or (
            got is not None and want is not None and abs(got - want) < 1e-9)
        failures += 0 if ok else 1
        print(f"{'ok  ' if ok else 'FAIL'} test_fraction({text[:40]!r}) -> {got}")

    constant = mixed_rates([0.75] * 10, 8)
    ok = constant == (0.0, 0.0)
    failures += 0 if ok else 1
    print(f"{'ok  ' if ok else 'FAIL'} ten identical attempts stay degenerate -> {constant}")

    split = mixed_rates([0.0, 1.0], 8)
    ok = split[0] > 0.98
    failures += 0 if ok else 1
    print(f"{'ok  ' if ok else 'FAIL'} a 0/1 split makes almost every group mixed -> {split[0]:.3f}")

    # Almost every group is mixed (a few draw 0.90 or 0.91 eight times), and
    # every mixed group is inside the deadband.
    thin = mixed_rates([0.90, 0.91], 8)
    ok = thin[0] > 0.98 and thin[1] == 1.0
    failures += 0 if ok else 1
    print(f"{'ok  ' if ok else 'FAIL'} a 0.01 spread is mixed but inside the deadband -> {thin}")

    ok = mixed_rates([0.0, 0.5, 1.0], 8) == mixed_rates([0.0, 0.5, 1.0], 8)
    failures += 0 if ok else 1
    print(f"{'ok  ' if ok else 'FAIL'} resampling is deterministic for a fixed seed")

    print(f"\n{len(CASES) + 4 - failures}/{len(CASES) + 4} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
