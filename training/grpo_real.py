#!/usr/bin/env python3
"""GRPO weights from real rollouts: dense reward, group advantage, ratio, KL.

W2 (`training/grpo.py`) proved the algorithm on a toy MDP. This file is the
other half of W5: it consumes what `notebooks/cells/collect_rollouts.py`
records on Kaggle - k rollouts per task, each agent turn with the exact
messages vLLM saw and the per-token log-probability it returned - and turns
them into a per-token coefficient.

The three quantities, and why each needs the transcript:

  reward        resolved is 1.0; otherwise the grader's own pytest log decides
                (`test_fraction`, the same parser the audit uses). A clock-out
                with no summary is 0.0, not a missing value: the group needs a
                number for every sample.
  advantage     (r - mean) / std within the task's group, exactly as in
                `training/grpo.py`, with one addition: a group whose spread is
                below `--min-spread` is treated as constant. std-normalisation
                turns a 0.01 difference into +-1, which is noise, not signal.
  coefficient   d(loss)/d(log pi) for the token under the PPO-clipped
                surrogate at the *current* policy, plus the k3 KL penalty
                against the adapter-off reference. `ratio = exp(new - old)`
                where `old` is the log-prob recorded at sampling time and
                `new` is what the policy scores the same token now.

Without a running vLLM the ratio is 1.0 and the coefficients are the plain
REINFORCE weights of the sampled tokens; that is still the correct update at
the sampling step (the first GRPO epoch), and it is what the offline tests pin.

Usage:
    python training/grpo_real.py --inspect grpo_rollouts.jsonl
    python training/grpo_real.py --score grpo_rollouts.jsonl --out coefs.jsonl \
        --base-url http://127.0.0.1:8000 --model main_lora
"""
from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np

try:  # imported as a package from the repo root
    from training.rl_reward_audit import test_fraction
except ImportError:  # run as a script: python training/grpo_real.py
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from rl_reward_audit import test_fraction

SCHEMA = 1
CLIP = 0.2
KL_COEF = 0.02
MIN_SPREAD = 0.05


# -- reward -----------------------------------------------------------------
def reward_of(row: dict) -> float | None:
    """The dense reward of one rollout, or None when its log cannot say.

    A resolved episode is 1.0. Otherwise the grader's pytest summary decides.
    An episode that wrote no test output at all (clock-out, empty patch) graded
    nothing and is 0.0. A non-empty log with no summary in it is a third case:
    the harness stores only the first 6,016 characters of `test_output`
    (measured on the 2026-11-21 collection - 9 of 20 logs end exactly there), so
    a long failure list loses the summary line. Scoring that 0.0 invents a
    failure, and one such record was the only reason a group in that collection
    looked mixed: it read 0.43, 0.00, 0.43, 0.43 when the three parseable
    samples all failed the same four tests. So it is None and the group drops
    the rollout instead of paying it. `frac` overrides the parse when present.
    """
    if row.get("resolved"):
        return 1.0
    frac = row.get("frac")
    if frac is None:
        frac = test_fraction(row.get("test_output"))
    if frac is None:
        return None if (row.get("test_output") or "").strip() else 0.0
    return float(min(max(frac, 0.0), 1.0))


def group_advantages(rewards, min_spread: float = MIN_SPREAD) -> np.ndarray:
    """Std-normalised advantage, zeroed for a group that is (nearly) constant.

    `min_spread` is the deadband. It is applied to max-min, not to std, because
    max-min is what a reader can check by eye in the audit table, and because
    std depends on the group size in a way that makes one threshold mean
    different things at G=4 and G=16.
    """
    r = np.asarray(rewards, dtype=np.float64)
    if r.size < 2:
        return np.zeros_like(r)
    if float(r.max() - r.min()) < min_spread:
        return np.zeros_like(r)
    std = r.std()
    if std < 1e-8:
        return np.zeros_like(r)
    return (r - r.mean()) / (std + 1e-8)


# -- token coefficients -----------------------------------------------------
def token_coefs(adv: float, old_lp, new_lp, ref_lp=None, clip: float = CLIP,
                kl_coef: float = KL_COEF) -> np.ndarray:
    """d(loss)/d(log pi) per token, the same maths as `training/grpo.py`.

    `surrogate_coef` there is the scalar reference; this is its vectorised form
    and `tests/test_grpo_real.py` pins the two equal over a grid. The clipped
    branch returns 0, which is what makes the update trust-region bounded. The
    KL term is the k3 estimator's gradient: it is positive when the current
    policy is more likely than the reference and pushes that token back down.
    """
    old = np.asarray(old_lp, dtype=np.float64)
    new = np.asarray(new_lp, dtype=np.float64)
    if old.shape != new.shape:
        raise ValueError(f"logprob shape mismatch: old {old.shape} vs new {new.shape}")
    ratio = np.exp(new - old)
    unclipped = ratio * adv
    clipped = np.clip(ratio, 1.0 - clip, 1.0 + clip) * adv
    coef = np.where(unclipped <= clipped, -adv * ratio, 0.0)
    if ref_lp is not None:
        ref = np.asarray(ref_lp, dtype=np.float64)
        if ref.shape != new.shape:
            raise ValueError(f"reference shape mismatch: ref {ref.shape} vs new {new.shape}")
        coef = coef + kl_coef * (1.0 - np.exp(ref - new))
    return coef


def score_completion(base_url: str, model: str, prompt: str, tokens,
                     timeout: float = 180.0):
    """Log-probs of `tokens` under `model`, scored as the tail of `prompt`.

    Asks vLLM's `/v1/completions` with `prompt_logprobs`, which returns one
    entry per prompt token: the full top-k distribution it scored, not a
    re-sampling. `prompt` must already end with the completion text; the last
    len(tokens) entries are then the completion's own log-probs.

    Alignment is verified by comparing each entry's `decoded_token` with the
    token string we meant to score. A mismatch returns None so the caller drops
    the turn: a silently shifted vector would train on the wrong tokens, and a
    template or tokenizer difference is exactly how that happens.
    """
    if not tokens:
        return []
    body = json.dumps({
        "model": model,
        "prompt": prompt,
        "max_tokens": 1,
        "temperature": 0.0,
        "prompt_logprobs": 0,
    }).encode("utf-8")
    request = urllib.request.Request(
        base_url.rstrip("/") + "/v1/completions", data=body,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    choices = payload.get("choices") or []
    entries = (choices[0] if choices else {}).get("prompt_logprobs") or []
    if len(entries) < len(tokens):
        return None
    out = []
    for want, entry in zip(tokens, entries[-len(tokens):]):
        if not entry:
            return None
        best = max(entry.values(), key=lambda v: v.get("logprob", -1e9))
        decoded = best.get("decoded_token")
        if decoded is not None and decoded != want:
            return None
        logprob = best.get("logprob")
        if not isinstance(logprob, (int, float)):
            return None
        out.append(float(logprob))
    return out


# -- rollout files ----------------------------------------------------------
def _check_row(row, where: str) -> None:
    if row.get("schema") != SCHEMA:
        raise ValueError(f"{where}: schema is {row.get('schema')!r}, expected {SCHEMA}")
    for key in ("task", "sample", "turns"):
        if key not in row:
            raise ValueError(f"{where}: missing {key!r}")
    if not isinstance(row["turns"], list):
        raise ValueError(f"{where}: turns is not a list")
    for i, turn in enumerate(row["turns"]):
        completion = turn.get("completion")
        if not isinstance(completion, list) or not completion:
            raise ValueError(f"{where}: turn {i} has no completion tokens")
        for tok in completion:
            if not isinstance(tok.get("token"), str):
                raise ValueError(f"{where}: turn {i} token is not a string")
            if not isinstance(tok.get("logprob"), (int, float)):
                raise ValueError(f"{where}: turn {i} logprob is not a number")
        ref = turn.get("ref_logprobs")
        if ref is not None and len(ref) != len(completion):
            raise ValueError(f"{where}: turn {i} has {len(ref)} reference logprobs"
                             f" for {len(completion)} tokens")


def load_rollouts(path) -> list[dict]:
    """Read the JSONL the collection cell writes, with the errors located."""
    rows = []
    for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        where = f"{path}:{lineno}"
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"{where}: not JSON ({exc})") from exc
        _check_row(row, where)
        rows.append(row)
    return rows


def summarise(rollouts, new_lp_fn=None, clip: float = CLIP,
              kl_coef: float = KL_COEF, min_spread: float = MIN_SPREAD) -> dict:
    """Per-rollout weights plus the numbers a reader needs to judge them.

    `new_lp_fn(row, turn, tokens)` returns the current policy's log-probs for a
    turn, or None to drop it. Without it the ratio is 1.0 (the sampling policy
    is the current policy) and the report says so.
    """
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rollouts:
        groups[row["task"]].append(row)

    report = {"tasks": {}, "flat_groups": 0, "groups": 0, "rollouts": len(rollouts),
              "tokens": 0, "dropped_turns": 0, "clipped": 0, "scored": 0,
              "ratio_max": 1.0, "kl_sum": 0.0, "kl_tokens": 0, "unknown": 0,
              "rewards": [], "weights": []}
    for task in sorted(groups):
        rows, rewards = [], []
        for row in groups[task]:
            reward = reward_of(row)
            if reward is None:  # the log was truncated before its summary
                report["unknown"] += 1
                continue
            rows.append(row)
            rewards.append(reward)
        advs = group_advantages(rewards, min_spread)
        flat = bool(np.all(advs == 0.0))
        report["groups"] += 1
        report["flat_groups"] += int(flat)
        report["tasks"][task] = {
            "n": len(rows), "unknown": len(groups[task]) - len(rows),
            "rewards": [round(r, 4) for r in rewards],
            "adv": [round(float(a), 4) for a in advs], "flat": flat,
        }
        for row, adv in zip(rows, advs):
            total = 0
            coef_sum = 0.0
            for turn in row["turns"]:
                tokens = [tok["token"] for tok in turn["completion"]]
                old = [float(tok["logprob"]) for tok in turn["completion"]]
                ref = turn.get("ref_logprobs")
                new = None
                if new_lp_fn is not None:
                    new = new_lp_fn(row, turn, tokens)
                    if new is None:
                        report["dropped_turns"] += 1
                        continue
                    report["scored"] += 1
                coef = token_coefs(adv, old, old if new is None else new, ref,
                                   clip=clip, kl_coef=kl_coef)
                ratio = np.exp((old if new is None else np.asarray(new)) - np.asarray(old))
                report["ratio_max"] = max(report["ratio_max"], float(ratio.max()))
                report["clipped"] += int(np.sum((ratio > 1.0 + clip) | (ratio < 1.0 - clip)))
                if ref is not None:
                    report["kl_sum"] += float(np.sum(np.asarray(ref) - np.asarray(old)))
                    report["kl_tokens"] += len(ref)
                total += len(coef)
                coef_sum += float(coef.sum())
            report["tokens"] += total
            report["rewards"].append(reward_of(row))
            report["weights"].append({
                "task": task, "sample": row["sample"],
                "reward": round(reward_of(row), 4), "adv": round(float(adv), 4),
                "tokens": total, "coef_sum": round(coef_sum, 4),
                "flat": flat,
            })
    return report


def render(report: dict) -> str:
    lines = ["task                          n  rewards                    adv"
             "                  flat",
             "--------------------------  ---  -------------------------  "
             "-------------------  ----"]
    for task, row in report["tasks"].items():
        rewards = " ".join(f"{r:.2f}" for r in row["rewards"])
        advs = " ".join(f"{a:+.2f}" for a in row["adv"])
        unknown = f" ?{row['unknown']}" if row["unknown"] else ""
        lines.append(f"{task:<26}  {row['n']:>3}  {rewards:<25}  {advs:<19}  "
                     f"{'yes' if row['flat'] else 'no'}{unknown}")
    ratio = "n/a (no current policy)" if not report["scored"] else f"{report['ratio_max']:.3f}"
    lines += ["",
              f"rollouts {report['rollouts']}, groups {report['groups']}, "
              f"flat groups {report['flat_groups']}, tokens {report['tokens']}, "
              f"unknown reward {report['unknown']}",
              f"scored turns {report['scored']}, dropped {report['dropped_turns']}, "
              f"tokens outside the clip {report['clipped']}, max ratio {ratio}"]
    if report["kl_tokens"]:
        lines.append(f"mean (ref - policy) log-prob over {report['kl_tokens']} tokens: "
                     f"{report['kl_sum'] / report['kl_tokens']:+.4f}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inspect", type=Path, default=None,
                        help="read a rollout JSONL and print the group table")
    parser.add_argument("--score", type=Path, default=None,
                        help="write per-rollout coefficients")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--base-url", default=None,
                        help="vLLM origin; without it the ratio is 1.0")
    parser.add_argument("--model", default="main_lora")
    parser.add_argument("--clip", type=float, default=CLIP)
    parser.add_argument("--kl-coef", type=float, default=KL_COEF)
    parser.add_argument("--min-spread", type=float, default=MIN_SPREAD)
    args = parser.parse_args()

    if not args.inspect and not args.score:
        raise SystemExit("nothing to do: pass --inspect or --score")

    path = args.inspect or args.score
    rollouts = load_rollouts(path)
    new_lp_fn = None
    if args.base_url and args.score:
        def new_lp_fn(row, turn, tokens):  # noqa: F811 - the real scorer
            try:
                return score_completion(args.base_url, args.model,
                                        turn["prompt"] + "".join(tokens), tokens)
            except (urllib.error.URLError, TimeoutError) as exc:
                print(f"  [score] {row['task']} sample {row['sample']}: {exc}")
                return None

    report = summarise(rollouts, new_lp_fn=new_lp_fn, clip=args.clip,
                       kl_coef=args.kl_coef, min_spread=args.min_spread)
    print(render(report))
    if args.score:
        if not args.base_url:
            print("note: no --base-url, so the ratio is 1.0 and these are the "
                  "REINFORCE weights at the sampling step")
        out = args.out or args.score.with_name(args.score.stem + "_coefs.jsonl")
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8", newline="\n") as handle:
            for weight in report["weights"]:
                handle.write(json.dumps(weight) + "\n")
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
