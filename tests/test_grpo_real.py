#!/usr/bin/env python3
"""Checks for training/grpo_real.py (W5's real-rollout weights).

The trainer's maths has to agree with `training/grpo.py`, the version already
pinned by `tests/test_grpo.py`; the reward has to agree with the audit's
`test_fraction`; and the endpoint parser has to reject a misaligned vector
instead of training on it. All three are checked here, offline, against a
local HTTP stub standing in for vLLM.

Run: python tests/test_grpo_real.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))

from grpo import surrogate_coef  # noqa: E402
from grpo_real import (group_advantages, load_rollouts, reward_of,  # noqa: E402
                       score_completion, summarise, token_coefs)

FAILURES = []
COUNT = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global COUNT
    COUNT += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILURES.append(name)


# -- reward -----------------------------------------------------------------
check("resolved is 1.0 whatever the log says",
      reward_of({"resolved": True, "test_output": "1 failed, 3 passed"}) == 1.0)
check("an unresolved near-miss is paid its fraction",
      abs(reward_of({"resolved": False, "test_output": "1 failed, 10 passed in 2.31s"})
          - 10 / 11) < 1e-9)
check("a clock-out with no pytest summary is 0.0, not missing",
      reward_of({"resolved": False, "test_output": ""}) == 0.0)
check("an explicit frac overrides the parse",
      reward_of({"resolved": False, "frac": 0.25, "test_output": ""}) == 0.25)
check("a log truncated before its summary is unknown, not 0.0",
      reward_of({"resolved": False, "test_output": "STDOUT:\n....F....\n"}) is None,
      "the grader stores 6016 chars; the summary is the part that falls off")

# -- advantage --------------------------------------------------------------
constant = group_advantages([0.62] * 8)
check("eight identical rewards carry no advantage", np.allclose(constant, 0.0))
deadband = group_advantages([0.49, 0.51, 0.50, 0.50, 0.49, 0.51, 0.50, 0.50])
check("a 0.02 spread is inside the deadband and carries no advantage",
      np.allclose(deadband, 0.0), f"max-min=0.02 < 0.05")
mixed = group_advantages([0.0, 0.25, 0.5, 0.75, 1.0, 0.5, 0.25, 0.0])
check("a mixed group is zero-mean, unit-scale",
      abs(float(mixed.mean())) < 1e-9 and abs(float(mixed.std()) - 1.0) < 1e-6,
      f"mean={mixed.mean():.2e} std={mixed.std():.4f}")
check("G=1 has no baseline", np.allclose(group_advantages([0.7]), 0.0))
check("the deadband is a parameter, not a magic constant",
      not np.allclose(group_advantages([0.49, 0.51], min_spread=0.01), 0.0))

# -- coefficients match the scalar reference --------------------------------
mismatch = []
for adv in (-1.0, -0.3, 0.0, 0.3, 1.0):
    for ratio in (0.5, 0.79, 0.8, 1.0, 1.19, 1.2, 2.0, 3.0):
        old = np.array([0.0])
        new = np.array([np.log(ratio)])
        got = float(token_coefs(adv, old, new, clip=0.2, kl_coef=0.0)[0])
        want = surrogate_coef(adv, ratio, 0.2)
        if abs(got - want) > 1e-12:
            mismatch.append((adv, ratio, got, want))
check("token_coefs == grpo.surrogate_coef over the adv/ratio grid",
      not mismatch, f"{len(mismatch)} mismatches" if mismatch else "40 cells")

check("a ratio above the clip gets no gradient",
      float(token_coefs(1.0, [0.0], [np.log(3.0)], kl_coef=0.0)[0]) == 0.0)
check("the unclipped coefficient is -adv * ratio for one token",
      abs(float(token_coefs(1.0, [0.0], [0.0], kl_coef=0.0)[0]) + 1.0) < 1e-12)
kl_up = float(token_coefs(0.0, [-1.0], [-0.5], ref_lp=[-2.0], kl_coef=0.02)[0])
check("KL is positive when the policy outruns the reference", kl_up > 0, f"{kl_up:+.5f}")
kl_down = float(token_coefs(0.0, [-1.0], [-2.0], ref_lp=[-0.5], kl_coef=0.02)[0])
check("KL is negative when the reference is more likely", kl_down < 0, f"{kl_down:+.5f}")
try:
    token_coefs(1.0, [0.0, 0.0], [0.0])
    check("a shape mismatch is refused", False, "no ValueError")
except ValueError as exc:
    check("a shape mismatch is refused", "shape mismatch" in str(exc), str(exc))

# -- end to end over rollouts ----------------------------------------------
def rollout(task, sample, logprobs, resolved=False, test_output="", ref=None):
    return {"schema": 1, "task": task, "sample": sample, "resolved": resolved,
            "test_output": test_output,
            "turns": [{"messages": [{"role": "user", "content": "fix it"}],
                       "tools": [], "prompt": "fix it",
                       "completion": [{"token": chr(97 + i), "logprob": lp}
                                      for i, lp in enumerate(logprobs)],
                       "ref_logprobs": ref}]}


flat = [rollout("t_flat", i, [-0.5, -0.6]) for i in range(4)]
report = summarise(flat)
check("a constant task is reported flat and contributes no weight",
      report["flat_groups"] == 1 and all(w["coef_sum"] == 0.0 for w in report["weights"]))

group = [rollout("t_mixed", 0, [-0.5, -0.6], resolved=True),
         rollout("t_mixed", 1, [-0.5, -0.6], test_output="1 failed, 3 passed")]
group += [rollout("t_mixed", i, [-0.5, -0.6]) for i in (2, 3)]
report = summarise(group)
weights = {w["sample"]: w for w in report["weights"]}
check("the resolved rollout gets a negative coefficient sum (ascent)",
      weights[0]["coef_sum"] < 0, f"{weights[0]['coef_sum']:+.3f}")
check("a zero-reward rollout gets a positive coefficient sum",
      weights[2]["coef_sum"] > 0, f"{weights[2]['coef_sum']:+.3f}")
check("the group is mixed, not flat", report["flat_groups"] == 0)

# The 2026-11-21 collection's only "mixed" group was three identical 0.43s and
# one log cut off before its summary; scoring that fourth 0.00 invented the
# variance. Three equal rewards plus one unknown must stay flat.
truncated = [rollout("t_trunc", i, [-0.5, -0.6], test_output="4 failed, 3 passed")
             for i in range(3)]
truncated.append(rollout("t_trunc", 3, [-0.5, -0.6],
                         test_output="STDOUT:\n" + "." * 200))
report = summarise(truncated)
check("a truncated fourth sample does not manufacture variance",
      report["unknown"] == 1 and report["flat_groups"] == 1
      and report["tasks"]["t_trunc"]["n"] == 3,
      f"unknown={report['unknown']} flat={report['flat_groups']} "
      f"n={report['tasks']['t_trunc']['n']}")

# ratio against a 'current policy' that likes the tokens 0.1 more: exp(0.1) is
# inside the 0.2 clip, so the advantage still moves the weights.
report = summarise(group, new_lp_fn=lambda row, turn, tokens: [-0.4, -0.5])
check("a current policy inside the clip is scored, not dropped",
      report["scored"] == 4 and report["dropped_turns"] == 0,
      f"scored={report['scored']} (4 rollouts, one turn each)")
check("the ratio is reported", abs(report["ratio_max"] - np.exp(0.1)) < 1e-9,
      f"{report['ratio_max']:.4f}")
report = summarise(group, new_lp_fn=lambda row, turn, tokens: None)
check("a dropped turn is counted, not silently skipped",
      report["dropped_turns"] == 4 and report["tokens"] == 0,
      f"dropped={report['dropped_turns']}")

# -- file round-trip and validation ----------------------------------------
with tempfile.TemporaryDirectory() as tmp:
    good = Path(tmp) / "rows.jsonl"
    rows = [rollout("t_a", 0, [-0.1], ref=[-0.2]), rollout("t_b", 0, [-0.3])]
    good.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    loaded = load_rollouts(good)
    check("a rollout file round-trips", [r["task"] for r in loaded] == ["t_a", "t_b"])

    for name, mutate, needle in [
        ("schema", lambda r: r.update(schema=2), "schema"),
        ("turns", lambda r: r.pop("turns"), "missing 'turns'"),
        ("completion", lambda r: r["turns"][0].update(completion=[]), "no completion"),
        ("logprob", lambda r: r["turns"][0]["completion"][0].update(logprob="x"),
         "logprob is not a number"),
        ("ref length", lambda r: r["turns"][0].update(ref_logprobs=[-0.1, -0.2]),
         "reference logprobs"),
    ]:
        bad = Path(tmp) / f"bad_{name.replace(' ', '_')}.jsonl"
        row = json.loads(json.dumps(rows[0]))
        mutate(row)
        bad.write_text(json.dumps(row) + "\n", encoding="utf-8")
        try:
            load_rollouts(bad)
            check(f"{name} corruption is refused", False, "no ValueError")
        except ValueError as exc:
            check(f"{name} corruption is refused", needle in str(exc), str(exc))

# -- the vLLM endpoint parser ----------------------------------------------
TOKENS = ["a", "b", "c"]
REPLY = {"choices": [{"prompt_logprobs": [
    None,
    {"7": {"logprob": -9.0, "decoded_token": "a"}},
    {"8": {"logprob": -0.25, "decoded_token": "b"},
     "9": {"logprob": -3.0, "decoded_token": "z"}},
    {"10": {"logprob": -0.5, "decoded_token": "c"}},
]}]}
SEEN = {}


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        SEEN["body"] = json.loads(self.rfile.read(length).decode("utf-8"))
        SEEN["path"] = self.path
        payload = json.dumps(SEEN["reply"]).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{server.server_address[1]}"

SEEN["reply"] = REPLY
got = score_completion(base, "main_lora", "abc", TOKENS)
check("the endpoint parser returns the completion's own log-probs",
      got == [-9.0, -0.25, -0.5], repr(got))
check("it asks vLLM for prompt_logprobs on /v1/completions",
      SEEN["path"] == "/v1/completions" and SEEN["body"]["prompt_logprobs"] == 0,
      SEEN["path"])
check("it forwards the model alias", SEEN["body"]["model"] == "main_lora")

SEEN["reply"] = {"choices": [{"prompt_logprobs": REPLY["choices"][0]["prompt_logprobs"][:-1]}]}
check("a too-short answer is refused", score_completion(base, "m", "abc", TOKENS) is None)

shifted = json.loads(json.dumps(REPLY))
shifted["choices"][0]["prompt_logprobs"][-1] = {"11": {"logprob": -0.5,
                                                      "decoded_token": "d"}}
SEEN["reply"] = shifted
check("a template/tokenizer shift is refused, not trained on",
      score_completion(base, "m", "abc", TOKENS) is None)

server.shutdown()
server.server_close()

print(f"\n{COUNT - len(FAILURES)}/{COUNT} checks passed")
if FAILURES:
    for name in FAILURES:
        print(f"  failed: {name}")
    sys.exit(1)
