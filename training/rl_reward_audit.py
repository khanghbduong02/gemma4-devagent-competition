#!/usr/bin/env python3
"""Reward and variance audit over every returned eval batch.

The question this answers: is the harness reward a trainable signal for a
group-relative method? It reads the per-task checkpoints the serving notebook
leaves behind (`eval_details_<tag>/<task>.json`: id, resolved, tool_calls,
patch) plus the ATIF traces, and reports:

  * pass@1 per configuration, with mean tool calls;
  * per-task success probability with a Wilson 95% interval;
  * for G = 2, 4, 8, 16, the probability that a rollout group is all-zero
    (advantage exactly zero), all-one (also zero) or mixed (the only case that
    carries a gradient);
  * the same numbers restricted to the variance-carrying tasks (0 < p < 1);
  * reward hygiene: resolved rows with an empty patch or zero tool calls;
  * trace behaviour: how often the policy runs any command at all, and whether
    it submits at the end;
  * the dense alternative: the grader's own pytest log is in `test_output`, so
    reward = passing tests / all tests can be priced without a new run. The
    section reports how much of the corpus carries such a log, what a near-miss
    would be paid, and - the question that decides a GRPO run - how many groups
    that reward makes non-degenerate, empirically resampled from the observed
    attempts.

Usage:
    python training/rl_reward_audit.py
    python training/rl_reward_audit.py --out docs/rl_reward_audit.md
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

DEFAULT_ROOTS = (".freebuff", "results")
GROUP_SIZES = (2, 4, 8, 16)
DENSE_DRAWS = 2000
DENSE_MIN_ATTEMPTS = 4

# "4 passed in 0.05s", "1 failed, 10 passed in 2.31s", "1 error in 0.51s".
_TEST_COUNT = re.compile(r"\b(\d+) (passed|failed|errors?)\b")


def test_fraction(text: str | None) -> float | None:
    """Share of the graded tests that passed, from the grader's pytest log.

    Reads the summary line of `eval_details_*.json`'s `test_output`. Returns
    None when there is no summary at all - a clock-out or an empty patch, which
    is not the same observation as a patch that failed every test (0.0).
    """
    best: Counter = Counter()
    for line in (text or "").splitlines():
        hits = _TEST_COUNT.findall(line)
        if not hits:
            continue
        line_counts: Counter = Counter()
        for number, kind in hits:
            line_counts["error" if kind.startswith("error") else kind] += int(number)
        if sum(line_counts.values()) >= sum(best.values()):
            best = line_counts
    total = sum(best.values())
    if total == 0:
        return None
    return best["passed"] / total


def mixed_rates(values: list[float], g: int, draws: int = DENSE_DRAWS,
                seed: int = 0) -> tuple[float, float]:
    """(P(a group of g is non-degenerate), P(its spread is <= 0.02)).

    Resamples g rewards with replacement from the attempts actually observed on
    one task. A task whose attempts all scored the same is degenerate however
    dense the reward is; that is the fact this function exists to expose.
    """
    if not values:
        return 0.0, 0.0
    rng = random.Random(seed)
    mixed = tiny = 0
    for _ in range(draws):
        sample = [rng.choice(values) for _ in range(g)]
        spread = max(sample) - min(sample)
        if spread > 0.0:
            mixed += 1
            if spread <= 0.02:
                tiny += 1
    return mixed / draws, (tiny / mixed if mixed else 0.0)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _digest(paths) -> str:
    """Content fingerprint of a file set, independent of where it is stored."""
    h = hashlib.sha256()
    for path in sorted(paths):
        h.update(Path(path).name.encode("utf-8"))
        h.update(Path(path).read_bytes())
    return h.hexdigest()


def load_episodes(roots):
    """([(batch_dir, task_id, resolved, calls, patch_len, test_fraction)], skipped).

    A returned run is often kept twice (`.freebuff/returns/iter11` and
    `.freebuff/backup/return-2026-10-19-iter11` hold byte-identical copies), so
    batches are deduplicated by content, not by path: counting a copy as a
    second configuration doubles its episodes and its traces.
    """
    episodes = []
    seen: dict[str, str] = {}
    skipped = 0
    for root in roots:
        for batch in sorted(glob.glob(os.path.join(root, "**", "eval_details_*"), recursive=True)):
            if "sandbox" in batch.split(os.sep):
                continue
            files = sorted(glob.glob(os.path.join(batch, "*.json")))
            if files:
                digest = _digest(files)
                if digest in seen:
                    skipped += 1
                    continue
                seen[digest] = batch
            for path in files:
                try:
                    detail = json.loads(Path(path).read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                task = detail.get("id") or Path(path).stem
                episodes.append((
                    batch,
                    task,
                    bool(detail.get("resolved")),
                    int(detail.get("tool_calls") or 0),
                    len(detail.get("patch") or ""),
                    test_fraction(detail.get("test_output")),
                ))
    return episodes, skipped


def load_traces(roots):
    """([(task_id, n_agent_steps, n_run_command, submitted_last)], skipped)."""
    out = []
    seen: set[str] = set()
    skipped = 0
    for root in roots:
        for path in sorted(glob.glob(os.path.join(root, "**", "trace_*.json"), recursive=True)):
            try:
                raw = Path(path).read_bytes()
                data = json.loads(raw.decode("utf-8"))
            except (OSError, ValueError):
                continue
            digest = hashlib.sha256(raw).hexdigest()
            if digest in seen:
                skipped += 1
                continue
            seen.add(digest)
            steps = [s for s in (data.get("steps") or []) if s.get("source") == "agent"]
            names = []
            for step in steps:
                for call in step.get("tool_calls") or []:
                    names.append(call.get("function_name") or "")
            task = Path(path).stem[len("trace_"):]
            out.append((task, len(steps), sum(1 for n in names if n == "run_command"),
                        bool(names) and names[-1] == "submit_patch"))
    return out, skipped


def load_holdout(path: Path) -> set[str]:
    """Task ids frozen in training/holdout_tasks.json (never trained on)."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    ids: set[str] = set()

    def walk(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key in ("id", "task_id", "instance_id") and isinstance(value, str):
                    ids.add(value)
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(data)
    return ids


def practice_set(by_batch) -> tuple[frozenset, int]:
    """The task list most returned batches share - the set an online method samples."""
    sets = Counter(frozenset(r[0] for r in rows) for rows in by_batch.values())
    return sets.most_common(1)[0]


def add_dense_section(add, episodes, practice: frozenset, rewards) -> None:
    """Price reward = passing tests / all tests against the binary reward."""
    n = len(episodes)
    scored = [e for e in episodes if e[5] is not None]
    unresolved = [e for e in episodes if not e[2]]
    scored_fail = [e for e in unresolved if e[5] is not None]
    near = [e for e in scored_fail if e[5] >= 0.5]
    eligible = sorted(t for t, v in rewards.items()
                      if len(v["binary"]) >= DENSE_MIN_ATTEMPTS)

    add("## Dense reward: fraction of graded tests")
    add("")
    add("`eval_details_*.json` carries the grader's own pytest log in `test_output`.")
    add("No code in this repo reads it: the reward used everywhere is `resolved`.")
    add("The alternative is `passed / (passed + failed + errors)` from that log -")
    add("grader-side, so the policy cannot write it. An episode with no summary")
    add("line scores 0.0: it never reached the grader.")
    add("")
    add(f"- episodes with a pytest summary: {len(scored)}/{n} ({len(scored) / n:.0%})")
    add(f"- unresolved episodes the grader scored: {len(scored_fail)}/{len(unresolved)}")
    add(f"- of those, near-misses (>= 50% of the graded tests passing): {len(near)}")
    add(f"- unresolved episodes with no test output at all: {len(unresolved) - len(scored_fail)}")
    add("")

    cache: dict[tuple[str, int, str], tuple[float, float]] = {}

    def rate(task: str, g: int, kind: str) -> tuple[float, float]:
        key = (task, g, kind)
        if key not in cache:
            cache[key] = mixed_rates(rewards[task][kind], g, seed=len(cache))
        return cache[key]

    add(f"### Per task (tasks with >= {DENSE_MIN_ATTEMPTS} attempts)")
    add("")
    add("`mixed` is the share of G=8 groups resampled from the observed attempts")
    add("whose rewards are not all equal - the only groups GRPO can learn from.")
    add("`*` marks the practice set.")
    add("")
    add("| task | n | p | mean fraction | range | mixed: binary | mixed: fraction |")
    add("|---|---|---|---|---|---|---|")
    for task in sorted(eligible, key=lambda t: (-sum(rewards[t]["fraction"]) / len(rewards[t]["fraction"]), t)):
        values = rewards[task]
        count = len(values["binary"])
        p = sum(values["binary"]) / count
        mean_f = sum(values["fraction"]) / count
        lo, hi = min(values["fraction"]), max(values["fraction"])
        mark = "*" if task in practice else ""
        add(f"| `{task}`{mark} | {count} | {p:.2f} | {mean_f:.2f} | "
            f"[{lo:.2f}, {hi:.2f}] | {rate(task, 8, 'binary')[0]:.0%} | "
            f"{rate(task, 8, 'fraction')[0]:.0%} |")
    add("")

    add("### Group variance under each reward (resampled from observed attempts)")
    add("")
    add("| task set | G | binary: mixed | fraction: mixed |")
    add("|---|---|---|---|")
    for label, tasks in (("practice set", sorted(practice)),
                         (f"all tasks with >= {DENSE_MIN_ATTEMPTS} attempts", eligible)):
        for g in GROUP_SIZES:
            binary = sum(rate(t, g, "binary")[0] for t in tasks) / len(tasks)
            dense = sum(rate(t, g, "fraction")[0] for t in tasks) / len(tasks)
            add(f"| {label} | {g} | {binary:.1%} | {dense:.1%} |")
    add("")

    weight = sum(rate(t, 8, "fraction")[0] for t in sorted(practice))
    wide = sum(rate(t, 8, "fraction")[0] * rate(t, 8, "fraction")[1]
               for t in sorted(practice)) / weight if weight else 0.0
    frozen = [t for t in sorted(practice) if max(rewards[t]["fraction"]) == min(rewards[t]["fraction"])]
    add(f"Of the practice-set groups the fraction makes non-degenerate, {wide:.1%}")
    add("differ by 0.02 or less. Standardised by the group's own std such a group")
    add("yields full +/-1 advantages on a rounding difference - noise at unit scale,")
    add("which is worse than a dead group - so a dense reward needs a deadband or a")
    add("threshold before it is used for training.")
    add("")
    if frozen:
        add(f"{len(frozen)} practice task(s) stay degenerate even under the fraction,")
        add("because every attempt landed on the same score: "
            + ", ".join(f"`{t}` ({rewards[t]['fraction'][0]:.2f})" for t in frozen)
            + ". A consistent near-miss is still a zero-variance task.")
        add("")


def group_table(ps: dict[str, float]) -> list[tuple[int, float, float, float]]:
    rows = []
    for g in GROUP_SIZES:
        zero = sum((1 - p) ** g for p in ps.values()) / len(ps)
        one = sum(p ** g for p in ps.values()) / len(ps)
        rows.append((g, zero, 1.0 - zero - one, one))
    return rows


def render(episodes, traces, holdout: set[str] | None = None) -> str:
    lines: list[str] = []
    add = lines.append

    by_batch = defaultdict(list)
    for batch, task, resolved, calls, patch, frac in episodes:
        by_batch[batch].append((task, resolved, calls, patch))

    # The dense reward wants every attempt, including the ones that never
    # reached the grader: a clock-out scores 0.0, not "unknown".
    rewards = defaultdict(lambda: {"binary": [], "fraction": []})
    for _, task, resolved, _, _, frac in episodes:
        rewards[task]["binary"].append(1.0 if resolved else 0.0)
        rewards[task]["fraction"].append(
            1.0 if resolved else (frac if frac is not None else 0.0))

    add("# Reward and variance audit")
    add("")
    add("Generated by `training/rl_reward_audit.py` from every `eval_details_*`")
    add("batch and ATIF trace in the returned runs. Numbers are regenerated, never")
    add("typed by hand.")
    add("")

    n = len(episodes)
    resolved = sum(1 for e in episodes if e[2])
    tasks = {e[1] for e in episodes}
    add("## Summary")
    add("")
    add(f"- configurations (returned batches): {len(by_batch)}")
    add(f"- episodes: {n}")
    add(f"- resolved: {resolved} ({resolved / n:.1%})" if n else "- resolved: 0")
    add(f"- distinct tasks: {len(tasks)}")
    add(f"- traces: {len(traces)} (agent steps: {sum(t[1] for t in traces)})")
    if holdout:
        train_eps = [e for e in episodes if e[1] not in holdout]
        train_traces = [t for t in traces if t[0] not in holdout]
        add(f"- episodes on hold-out tasks (untrainable): {n - len(train_eps)}")
        add(f"- episodes on train-pile tasks: {len(train_eps)} "
            f"({sum(1 for e in train_eps if e[2])} resolved)")
        add(f"- traces on hold-out tasks: {len(traces) - len(train_traces)}"
            f"/{len(traces)}")
    add("")

    add("## Per configuration")
    add("")
    add("| batch | eps | resolved | pass@1 | mean calls | resolved tasks |")
    add("|---|---|---|---|---|---|")
    # One tag is often reused across returns (the notebook's tag cell is not
    # always edited), so a repeated name is qualified with its run directory.
    names = Counter(Path(b).name for b in by_batch)
    for batch, rows in sorted(by_batch.items()):
        k = sum(1 for r in rows if r[1])
        calls = sum(r[2] for r in rows) / len(rows)
        ids = ", ".join(sorted(r[0] for r in rows if r[1])) or "-"
        p = Path(batch)
        run = p.parent.parent.name if p.parent.name == "results" else p.parent.name
        label = p.name if names[p.name] == 1 else f"{p.name} @{run}"
        add(f"| `{label}` | {len(rows)} | {k} | {k / len(rows):.2f} | "
            f"{calls:.1f} | {ids} |")
    add("")

    per_task = defaultdict(lambda: [0, 0])
    for _, task, res, _, _, _ in episodes:
        per_task[task][0] += 1
        per_task[task][1] += 1 if res else 0
    ps = {t: k / c for t, (c, k) in per_task.items()}

    add("## Per task")
    add("")
    add("| task | attempts | resolved | p | Wilson 95% |")
    add("|---|---|---|---|---|")
    for task, (count, k) in sorted(per_task.items(), key=lambda kv: (-kv[1][1], kv[0])):
        lo, hi = wilson(k, count)
        add(f"| `{task}` | {count} | {k} | {ps[task]:.2f} | [{lo:.2f}, {hi:.2f}] |")
    add("")

    practice, shared = practice_set(by_batch)
    if len(practice) >= 2:
        add("## Practice set (the task list the daily runs share)")
        add("")
        add(f"{shared} of {len(by_batch)} batches run the same {len(practice)} tasks. "
            "This is the batch an online method would sample from today.")
        add("")
        add("| task | attempts | resolved | p |")
        add("|---|---|---|---|")
        for task in sorted(practice):
            count, k = per_task[task]
            add(f"| `{task}` | {count} | {k} | {ps[task]:.2f} |")
        add("")
        add("| G | all-zero | mixed (non-zero advantage) | all-one |")
        add("|---|---|---|---|")
        for g, zero, mixed, one in group_table({t: ps[t] for t in practice}):
            add(f"| {g} | {zero:.1%} | {mixed:.1%} | {one:.1%} |")
        add("")

    add("## Group variance (empirical p, independent rollouts)")
    add("")
    add("| G | all-zero | mixed (non-zero advantage) | all-one |")
    add("|---|---|---|---|")
    for g, zero, mixed, one in group_table(ps):
        add(f"| {g} | {zero:.1%} | {mixed:.1%} | {one:.1%} |")
    add("")
    add("A group carries a gradient only when it is *mixed*. All-zero and all-one")
    add("groups contribute exactly zero advantage, so their rollouts are spent.")
    add("")

    add_dense_section(add, episodes, practice, rewards)

    informative = {t: p for t, p in ps.items() if 0.0 < p < 1.0}
    add("## Variance-filtered task set (0 < p < 1)")
    add("")
    add(f"{len(informative)} of {len(ps)} tasks have a mixed outcome record: "
        + ", ".join(f"`{t}` ({p:.2f})" for t, p in sorted(informative.items())) if informative
        else "no task has a mixed outcome record")
    add("")
    if informative:
        add("| G | all-zero | mixed (non-zero advantage) | all-one |")
        add("|---|---|---|---|")
        for g, zero, mixed, one in group_table(informative):
            add(f"| {g} | {zero:.1%} | {mixed:.1%} | {one:.1%} |")
        add("")
        add("This is the task set an online group-relative method can actually")
        add("learn from today; the zero tasks are excluded by measurement, not by")
        add("choice, and mining more tasks is the only way to grow it.")
        add("")

    add("## Reward hygiene")
    add("")
    empty = sum(1 for e in episodes if e[2] and e[4] == 0)
    nocalls = sum(1 for e in episodes if e[2] and e[3] == 0)
    add(f"- resolved rows with an empty patch: {empty}")
    add(f"- resolved rows with zero recorded tool calls: {nocalls}")
    add(f"- unresolved rows: {n - resolved}")
    add("")

    if traces:
        ran = sum(1 for t in traces if t[2] > 0)
        submitted = sum(1 for t in traces if t[3])
        add("## Trace behaviour")
        add("")
        add(f"- traces that ran any command: {ran}/{len(traces)} ({ran / len(traces):.1%})")
        add(f"- traces whose last tool call is `submit_patch`: "
            f"{submitted}/{len(traces)} ({submitted / len(traces):.1%})")
        add(f"- mean agent steps per trace: "
            f"{sum(t[1] for t in traces) / len(traces):.1f}")
        add("")

    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--roots", nargs="+", default=list(DEFAULT_ROOTS))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--holdout", type=Path, default=Path("training/holdout_tasks.json"))
    args = ap.parse_args()

    episodes, batches_skipped = load_episodes(args.roots)
    if not episodes:
        raise SystemExit(f"no eval_details_* batches under {args.roots}")
    traces, traces_skipped = load_traces(args.roots)
    if batches_skipped or traces_skipped:
        print(f"deduplicated: skipped {batches_skipped} copied batch(es), "
              f"{traces_skipped} copied trace(s)", file=sys.stderr)
    holdout = load_holdout(Path(args.holdout))
    text = render(episodes, traces, holdout)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
