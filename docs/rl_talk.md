# RL talk: ten slides, every number sourced

**Audience:** an RL course. **Length:** 10 minutes + questions.
**Sources:** `docs/rl_reward_audit.md`, `docs/rl_grpo_results.md`,
`docs/rl_report.md`, `docs/rl_plan.md`. Do not quote a number that is not in one
of those four files.

## Slide 1 - What we studied

- An LLM agent on real software-engineering tasks: gemma-4-31b + LoRA, served by vLLM.
- It gets 28 tool calls and 330 seconds per task; the reward is whether the hidden tests pass.
- Claim: **the interesting RL problem here is not the algorithm, it is whether the reward has any variance.**

Speaker note: this is a deployed competition agent, not a toy; the harness is air-gapped.

## Slide 2 - The MDP

| Element | Value |
|---|---|
| State | prompt + full tool-call history, 10-30k tokens |
| Action | one tool call (`grep`, `read_file`, `run_command`, `edit_file`, `submit_patch`) |
| Reward | 1 if FAIL_TO_PASS tests pass, else 0 |
| Horizon | 28 calls / 330 s |
| Policy | Gemma 4 31B (+ rank-8 LoRA) |

Speaker note: the reward is the executable test result, deliberately not a proxy.

## Slide 3 - We logged 180 episodes before choosing an algorithm

- 18 returned configurations x 10 tasks; 21 resolved (11.7%); 35 distinct tasks.
- 200 ATIF traces, 4,483 agent steps; 57.5% end with `submit_patch`.
- 100 of the 180 episodes sit on frozen hold-out tasks - a split we must respect.

Speaker note: the hold-out is a training rule from the team plan, not a technical accident.

## Slide 4 - The reward is bimodal, and that decides everything

- `rich_4077` 0.90, `rich_3676` 0.29, `rich_4079` 0.29, `fastapi_15589` 0.10
- four practice tasks: 0 successes in 10 attempts
- at G=8: 78.8% of groups all-zero over all 35 tasks; 65.7% on the practice set

Speaker note: GRPO's advantage is `(R - mean)/std`; an all-zero group has exactly zero advantage, so those rollouts cannot teach anything.

## Slide 5 - One filter changes the arithmetic

| task set | all-zero | mixed (non-zero advantage) | all-one |
|---|---|---|---|
| all 35 tasks | 78.8% | 8.6% | 12.7% |
| 10-task practice set | 65.7% | 30.0% | 4.3% |
| 4 tasks with 0<p<1 | 14.1% | **75.1%** | 10.8% |

Speaker note: sampling from tasks with observed variance raises useful groups from 8.6% to 75.1% at the same rollout cost. That is a sampling change, not a training change.

## Slide 6 - GRPO, implemented from scratch

- group advantage `(R - mean)/std`; PPO clip 0.2; k3 KL to a frozen reference; entropy bonus.
- `training/grpo.py`, numpy only; environment `training/mini_swe_env.py`: 5 actions, 8 steps, edit success 0.02 blind vs 0.67 after grep+read.
- `tests/test_grpo.py`: 10/10 checks, including the clipped-ratio dead zone.

Speaker note: no torch, no trl; every gradient is written out so the claim can be checked.

## Slide 7 - Ablations: what actually creates the signal

| run | success | all-zero groups |
|---|---|---|
| random | 0.00 | - |
| SFT partial | 0.36 | - |
| GRPO warm, G=1 | 0.36 -> 0.36 | 100% |
| GRPO warm, G=2 | 0.36 -> 0.94 | 100% |
| GRPO warm, G=8 | 0.23 -> 0.97 | 50% |
| GRPO cold, sparse | 0.02 -> 0.67 | 88% |
| GRPO cold, shaped | 0.02 -> 0.97 | 0% |
| GRPO zero-variance reward | 0.36 -> 0.36 | 100% |

Speaker note: three findings, each measured - a group baseline is required (G=1 cannot move); a warm start beats a cold start under a sparse reward; shaping substitutes for variance; a constant reward moves the weights by exactly 0.0.

## Slide 8 - Offline RL is where our data actually lives

- 47 resolved traces / 1,297 steps; 153 unresolved / 3,186 steps.
- `training/export_outcome_sft.py`: reward-weighted SFT with `gamma**(calls - shortest_successful_calls)`.
- `training/export_pairs.py`: **0 same-task pairs** (every mixed-outcome task is hold-out), **282 cross-task pairs** by tool + budget decile.

Speaker note: this is the honest part - the textbook DPO recipe has no admissible data in this repo, and the exporter says so in its manifest.

## Slide 9 - What we would run next, and what it costs

- Reward = fraction of graded tests, read from the grader's `test_output`: practice-set mixed groups at G=8 go **29.9% -> 51.0%**, measured in `docs/rl_reward_audit.md`, with no new rollouts.
- Mine untried **train-pile** tasks until >= 6 have 0.2 <= p <= 0.8.
- G=8 on 4 tasks = 32 rollouts; at 4.2 min per rollout that is ~2.2 h of L4 per update.
- Proven on the real harness: 5 tasks x k=4 in 80 min, 137,135 per-token log-probs, none missing. It also measured the wall: **all five groups flat** - the same tests fail in all four samples - so the variance the audit saw was between policies, not within one (`docs/rl_plan.md` W5).

Speaker note: we can state the cost because the last 18 runs measured 4.2 min per episode, clock-bound not cap-bound.

## Slide 10 - Claims and limitations

Claims: the reward was measured before the algorithm was chosen; GRPO was implemented and its failure mode reproduced; the variance-filtered task set is a measured precondition, not a guess.

Limitations: the mini environment is a distillation, not the harness; p estimates rest on 1-10 attempts (Wilson intervals in the audit); 2 resolved rows carry empty patches; 18 batches are not 18 independent policies.

Speaker note: end on the limitation slide - it is the part a course audience will probe.
