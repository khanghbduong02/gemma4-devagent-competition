# RL plan: finished work, remaining work, 11 days

**Written 2026-11-21. Competition deadline 2026-12-02 23:59 UTC. Presentation due the same week.**

This plan is the single index of the RL workstream. Every task names its file, its
status, and what proves it done. Anything not on this page is not planned work.

## 0. One paragraph

We built the environment, the reward, the rollout log and the training loop, and
we trained the policy twice with supervised data (hidden 0.10 -> 0.13). What we
never built is the RL algorithm itself: there is no advantage, no log-probability
and no policy-gradient loss anywhere in the repo. The measured reward says why:
190 logged episodes resolve 13.2% of the time, six of the ten practice tasks have
never resolved in nine to twelve attempts, and at G=8 roughly two thirds of rollout groups
are all-zero, so their advantage is exactly zero. The plan therefore does the two
things that are still honest under that reward — audit it, and implement the
algorithm where it can demonstrably learn — then spends the remaining days on the
offline methods (RFT, preferences) that do not need within-group variance.

## W0. Baseline agent and submission line

**Owner: user (one manual submit per day).** The agent is a prompt + config bundle
served on the competition harness; the model is fixed and LoRA is optional.

| Task | File | Status |
|---|---|---|
| Prompt restored to the best-scoring bytes, 8,444 B `9d6032f9` | `submission/prompts/system.md` | DONE |
| Budget 28 calls / 240 s command / 5.5 min / 80 turns | `submission/eval_config.yaml` | DONE |
| Sampling `temperature: 0.4`, `top_p 0.95`, 6144 output | `submission/configs/sampling.yaml` | DONE |
| v41 dataset published and pinned in the notebook | `datasetVersion 22520947` | DONE |
| v41 run ingested: 1/10, four clock-outs at 18-25 calls | `notebooks/gemma-4-developer-agent-khang-duong-adapter.ipynb` | DONE |
| Row 18: v41 submitted, ref `58648772` scored **0.17** (0.16-0.19 band fired) | `docs/score_history.md` row 18 | DONE |
| v42: prompt pruned 8,444 -> 6,816 B `7aa9d164`, dataset published | `submission/prompts/system.md` | DONE |
| v42 pinned in the notebook (`datasetVersion 22603223`) and run: 2 h 14 m, Cell A `6816 B 7aa9d164`, local read **3/10** | `notebooks/gemma-4-developer-agent-khang-duong-adapter.ipynb` | DONE |
| Row 19: v42 submitted 2026-11-22 15:55Z, ref `58729477` scored **0.13** (the `<= 0.15` band fired) | `docs/score_history.md` row 19 | DONE |
| v43: row 18's 8,444 B bytes `6736d4cd`, locate 1-2 / first edit 3-4, built and published | `submission/prompts/system.md` | DONE |
| v43 pinned in the notebook and run on the frozen hold-out | `notebooks/gemma-4-developer-agent-khang-duong-adapter.ipynb` | **NEXT (user)** |
| v43 submitted as row 20 | `docs/score_history.md` | pending run |
| Two SFT adapters trained and scored (0.12, 0.13) | `submission/adapters/main_lora/` | DONE |

## W1. Reward and variance audit

**The question:** is the reward a trainable signal at all? This is the experiment
that decides every later workstream, and it needs no GPU.

| Task | File | Status |
|---|---|---|
| Collect every returned batch into one episode table | `training/rl_reward_audit.py` | DONE |
| Per-run pass@1, mean calls, resolved task ids | `docs/rl_reward_audit.md` | DONE |
| Per-task p with Wilson 95% intervals | `docs/rl_reward_audit.md` | DONE |
| Group-size table: all-zero / mixed / all-one for G=2,4,8,16 | `docs/rl_reward_audit.md` | DONE |
| Variance-filtered task set (0 < p < 1) and its G=8 numbers | `docs/rl_reward_audit.md` | DONE |
| Reward hygiene: resolved rows with empty patch or no calls | `docs/rl_reward_audit.md` | DONE |
| Trace behaviour: how often the agent runs a test at all | `docs/rl_reward_audit.md` | DONE |

The generator skips byte-identical copies of a returned batch: `iter11` was kept
twice (once under `backup/`), so before 2026-11-22 the audit counted 200 episodes
where the corpus has 190, and 20 traces twice. Regenerating the audit is the only
way a number in the talk moves.

## W2. GRPO implemented from scratch, with ablations

**The question:** can we show the algorithm working, and show the exact condition
under which it cannot? numpy only, no torch, runs in seconds.

| Task | File | Status |
|---|---|---|
| Miniature SWE MDP distilled from our failure modes | `training/mini_swe_env.py` | DONE |
| Softmax policy, behaviour-cloning warm start (`SFT`) | `training/mini_swe_env.py` | DONE |
| GRPO: group advantage, PPO clip, KL to reference, entropy | `training/grpo.py` | DONE |
| Ablation: cold start, G=1/2/4/8, sparse vs shaped reward | `training/grpo.py --ablation` | DONE |
| Ablation: zero-variance reward (our 0/10 tasks) kills the gradient | `training/grpo.py --ablation` | DONE |
| Regression test, script style like the rest of `tests/` | `tests/test_grpo.py` | DONE |

## W3. Offline RL on our own 200 traces

**Why:** offline methods do not need within-group variance. We have 47 resolved
traces (1,297 agent steps) and 153 unresolved (3,186 steps) already on disk.

| Task | File | Status |
|---|---|---|
| Reward-weighted SFT (RFT) over resolved traces | `training/export_outcome_sft.py` | DONE (code), gate met by data now |
| Exporter with a hard hold-out guard, same-task and cross-task modes | `training/export_pairs.py` | DONE |
| Same-task pairs (resolved rollout vs failed rollout on one task) | - | **BLOCKED: 0 admissible pairs** |
| Cross-task step pairs matched by tool and budget decile | `training/data/pairs_train.jsonl` | DONE: 282 pairs |
| DPO/ORPO recipe, frozen at r=8, one change per submission | `docs/training_plan.md` | TODO (needs GPU) |
| Frozen hold-out stays untouched by every exporter | `training/holdout_tasks.json` | DONE (guard, 120 traces skipped) |

**Measured 2026-11-21, and it changes the plan:** of 190 logged episodes, **120
are on hold-out tasks** (7 of the 25 successes are train-pile); 130 of 210 traces
are hold-out. Zero train-pile tasks have both a success and a failure: the four
that resolved (`fastapi_14851`, `requests_6644`, `fastapi_14786`,
`fastapi_14873`) resolved on every attempt, and every task with both outcomes is
frozen. So same-task preference pairs do not exist, and the only admissible
signal is 282 cross-task step pairs over 1,457 train-pile steps.

## W4. Public-data scale-up (SWE-smith / SWE-rebench)

**Why:** the corpus is 105 tasks from 4 repos. Public data buys repo diversity and
scale, not distribution match, and it cannot fund GRPO (offline, no environment).

| Task | File | Status |
|---|---|---|
| Loader: SWE-smith instances filtered to patch <= 8 KB, <= 3 files, rows stamped `verified: false` | `training/import_public_tasks.py` | DONE (6/6 checks on a fixture; corpus not downloaded) |
| Public-row export | `training/export_sft.py` | **REJECTED as designed** (see below) |
| Trajectory converter with our tool names and 2,000-char caps | `training/mint_public_trajectory.py` | TODO |
| Publish as `gemma4-devagent-public-sft`, attach to training notebook | Kaggle dataset | TODO (user, CPU session) |
| One Cell F run, one held-out A/B, recipe frozen at r=8 q/v | `notebooks/gemma-4-developer-agent-lora-sft.ipynb` | TODO |

**Why the no-replay export was rejected, not built:** `export_sft.py` replays
`edit_file` calls against the snapshot to derive each `old_string`. With no
snapshot it can only emit whole-file `write_file` calls - the blind-write
behaviour that `build_loop_sft.py` was written to remove. So a public row is only
usable after a snapshot exists (clone the repo at `base_commit` and tar it, the
same shape as `snapshots/<id>.tgz`), which is the real cost of W4: one clone per
repo, not one flag.

## W5. Online GRPO on the real harness

**Partly unblocked by measurement.** Not on the critical path for the
presentation, but the reward question it was blocked on now has an answer, and
as of 2026-11-21 the three build items below are code rather than plans.

| Task | File | Status |
|---|---|---|
| Dense reward measured: `passed / all tests` from the grader's `test_output`; practice-set mixed groups at G=8 go 30.8% -> 55.4% | `training/rl_reward_audit.py` | DONE |
| k-sample rollout loop (`temperature > 0`, k samples per task) | `notebooks/cells/collect_rollouts.py` | DONE (Cell K, a separate cell so the scored Cell D is untouched); **ran 2026-11-21**: 20 rollouts, 5 tasks, k=4, 80 min wall, 4.0 min per rollout; **re-ran 2026-11-22**: 20 rollouts, 581 completions, same flat groups |
| Per-token log-probs from vLLM, stored with each rollout | `notebooks/cells/collect_rollouts.py` | DONE, **PROVEN 2026-11-21**: the tap patched `litellm` + `google.adk.models.lite_llm`, 584 completions, 137,135 tokens, **0 with no log-probs** |
| Trainer: ratio against adapter-on vs adapter-off log-probs | `training/grpo_real.py` + `tests/test_grpo_real.py` | DONE (dense reward, deadband, clip, KL, `/v1/completions` parser; 35 offline checks) |
| Reference pass (KL against adapter-off) | `notebooks/cells/collect_rollouts.py` | BUILT, never run: `REFERENCE_PASS=False` in the only collection, so no record carries `ref_logprobs` and the trainer runs KL-off |
| Unblock: >= 6 **train-pile** tasks with a non-degenerate group at G=8 under the dense reward - measured **4** at n>=4 (`rich_4075` 0.59, `rich_4076` 0.60, `fastapi_14986` 0.35, `requests_6629` 0.30) plus `requests_7505` at n=3; one more task, never from the practice set (hold-out) | audit | 4/6 **pooled**, **0/5 within one policy** (below) |
| Unblock: ~2.2 h of L4 per update at G=8 over 4 variance tasks | arithmetic | BLOCKED |

**The first real collection closed the code question and opened a worse one.**
Five tasks x k=4 at `temperature: 1.0` on the base arm, 20 rollouts in 80
minutes. The tap worked and the dense reward parsed, but **every group is flat**
under it. The failures are not random: `rich_4075` failed exactly
`test_print_empty_with_end` in all four samples (0.99 four times), `rich_4076`
the same three decode tests, `fastapi_14986` the same four root-path tests, and
both `requests` tasks never reach a test because their snapshot's `conftest.py`
declares `httpbin` in terms of itself, so every test errors. The one group that
looked mixed - 0.43, 0.00, 0.43, 0.43 - was an artifact of the harness storing
only the first 6,016 characters of `test_output`: that sample's summary line was
cut, so `reward_of` paid a cut log 0.0. It now returns None for a cut log and
drops the rollout (`--inspect` prints `unknown reward N`), which leaves the
group at 3 x 0.43 and flat.

So the variance behind the 5/6 gate is **between** policies - 19 bundles, several
temperatures, 190 episodes - not within one, and a group-relative method needs
the second kind. Nothing in this pile supplies it: the train-pile tasks either
resolve or fail deterministically, and the tasks that sit near p=0.5
(`rich_3676`, `rich_4079`) are hold-out. That is a measured dead end for online
GRPO, not a missing flag, and it is the answer W5 existed to produce. A second
collection in the v42 session (2026-11-22, 5,283 s) reproduced it: 20 rollouts,
581 completions tapped, 0 with no log-probs, and every group flat again.

## W6. Presentation deliverables

| Task | File | Status |
|---|---|---|
| MDP formulation slide: state, action, reward, horizon | `docs/rl_talk.md` | DONE |
| Reward audit slide: p per task, group-size curve | `docs/rl_reward_audit.md` | DONE |
| GRPO algorithm slide + ablations table | `docs/rl_grpo_results.md` | DONE |
| Offline RL slide: RFT and preference pairs, data counts | `docs/rl_report.md` | DONE |
| Honest limitations slide: sparse reward, hold-out split, clock | `docs/rl_talk.md` | DONE |
| Rehearsal against a timer, questions on slide 10 | - | TODO (user) |

## Calendar

| Day | Work |
|---|---|
| Nov 21 (today) | W1 audit + W2 GRPO + ablations; dense-reward measurement added to the audit |
| Nov 22 | W3 preference exporter; W6 slide skeleton from the two generated docs |
| Nov 23 | W4 loader if the two corpora download cleanly; otherwise W5 mining plan |
| Nov 24-27 | One training session per data change; one submission per day, ledger row each |
| Nov 28-30 | Presentation build; freeze claims to numbers that exist in `docs/` |
| Dec 1-2 | Buffer: only ledger updates and slides, no new experiments |

## Non-goals

- No PPO with a critic: the value model doubles memory for a reward this sparse.
- No RL on the hidden set: it is unscored until submission time.
- No prompt rewrite in the same submission as an adapter change.
- No training on the frozen hold-out (`training/holdout_tasks.json`).
- No GRPO run on the 10-task practice set: the audit shows two thirds of groups
  would carry zero advantage.
