#!/usr/bin/env python3
"""A miniature software-engineering MDP distilled from the competition harness.

Why this exists
---------------
The real environment cannot be used to study the algorithm: one episode is a
5.5-minute Kaggle run, the policy weights are a 31B model, and the reward is
0/1 with four tasks stuck at zero. So the algorithm is studied here, on an
environment built from the failure modes the traces actually show:

  * the agent edits without reading the file (p(edit correct) jumps when it
    greps and reads first),
  * it submits without running the test (submit only pays if a test passed),
  * it runs out of the 8-step budget while re-editing (the clock, not the cap,
    is what kills the real runs).

State is what the harness exposes to the policy; the reward is binary at
`submit`, with an optional shaping term for the ablation that shows why a
sparse reward at p~0.1 gives no gradient.

Actions: grep, read, edit, test, submit.
"""
from __future__ import annotations

import numpy as np

ACTIONS = ("grep", "read", "edit", "test", "submit")
N_ACTIONS = len(ACTIONS)
STATE_DIM = 9


class MiniSWE:
    """One file-set, one bug, eight steps, binary reward at submit."""

    def __init__(self, seed: int = 0, budget: int = 8, shape: float = 0.0,
                 p_edit_base: float = 0.02, p_edit_read: float = 0.45,
                 p_edit_grep: float = 0.20, p_blind_read_hits: float = 0.5):
        self.seed = int(seed)
        self.budget = int(budget)
        self.shape = float(shape)
        self.p_edit_base = p_edit_base
        self.p_edit_read = p_edit_read
        self.p_edit_grep = p_edit_grep
        self.p_blind_read_hits = p_blind_read_hits
        self.reset()

    # -- lifecycle ---------------------------------------------------------
    def reset(self, seed: int | None = None):
        if seed is not None:
            self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.target = int(self.rng.integers(4))
        self.t = 0
        self.grepped = False
        self.read = False
        self.edited_since_test = False
        self.test_run = False
        self.test_pass = False
        self.wrong = False
        self.correct = False
        self._paid_read = False
        self._paid_edit = False
        self._paid_test = False
        self._paid_pass = False
        return self.features()

    def features(self) -> np.ndarray:
        return np.array([
            1.0,
            float(self.grepped),
            float(self.read),
            float(self.edited_since_test),
            float(self.test_run),
            float(self.test_pass),
            float(self.wrong),
            self.t / self.budget,
            (self.budget - self.t) / self.budget,
        ], dtype=np.float64)

    # -- dynamics ----------------------------------------------------------
    def step(self, action: int):
        reward = 0.0
        done = False
        name = ACTIONS[int(action)]
        self.t += 1

        if name == "grep":
            self.grepped = True
        elif name == "read":
            hit = self.grepped or (self.rng.random() < self.p_blind_read_hits)
            if hit and not self.read:
                self.read = True
                if self.shape and not self._paid_read:
                    self._paid_read = True
                    reward += self.shape * 0.05
        elif name == "edit":
            p = min(0.95, self.p_edit_base + self.p_edit_read * self.read
                    + self.p_edit_grep * self.grepped)
            if not self.correct:
                if self.rng.random() < p:
                    self.correct = True
                    if self.shape and not self._paid_edit:
                        self._paid_edit = True
                        reward += self.shape * 0.10
                else:
                    self.wrong = True
            self.edited_since_test = True
        elif name == "test":
            self.test_run = True
            self.test_pass = self.correct
            if self.shape and not self._paid_test:
                self._paid_test = True
                reward += self.shape * 0.05
            if self.test_pass and self.shape and not self._paid_pass:
                self._paid_pass = True
                reward += self.shape * 0.20
            self.edited_since_test = False
        elif name == "submit":
            done = True
            reward += 1.0 if self.test_pass else 0.0

        if self.t >= self.budget and not done:
            done = True
        return self.features(), reward, done, {"resolved": bool(self.test_pass)}


def heuristic_action(obs: np.ndarray) -> int:
    """The behaviour our prompt asks for: grep, read, edit, test, submit."""
    if not obs[1]:
        return ACTIONS.index("grep")
    if not obs[2]:
        return ACTIONS.index("read")
    if not obs[5]:
        return ACTIONS.index("edit") if not obs[3] else ACTIONS.index("test")
    return ACTIONS.index("submit")


def env_factory(shape: float = 0.0, budget: int = 8):
    """Return a callable seed -> MiniSWE, so trainers never share RNG state."""
    state = {"shape": shape, "budget": budget}
    return lambda seed: MiniSWE(seed=seed, budget=state["budget"], shape=state["shape"])
