# Review of the host starter and two public notebooks

Sources: hosts' `getting-started-gemma-4-developer-agent`, `gemma-4-walkthrough-first-submission`
(harness findings from swegemma 0.2.7 / adk_submission 0.2.11 / google-adk 1.36.1, forum links),
`black-cat-swe-agent-pack-instinct` (v10 = the public 0.12 bundle, v11 adds a skill).

## Facts that change our plan

| Fact | Consequence for us |
|---|---|
| ~120 hidden tasks from PRIVATE repos, run one after another, 12 h limit for everything; a run over 12 h errors and scores nothing | Per-task time must average ~5 min including setup/tests. Our local runs averaged ~9.5 min with a 30 min cap, which projects to ~19 h. Fixed in `eval_config.yaml` (5 min cap). |
| Hosts confirmed hidden tasks pass 100% with gold patches | Our local env gaps (inline_snapshot, httpbin, Pygments) are local only. They are not unsolvable in scoring (corrects an earlier note). |
| Every scoring public notebook (0.06-0.12) runs with thinking OFF | We ran thinking ON. ADK sends the previous thought as `reasoning_content` but vLLM reads `reasoning`, so thoughts are lost between calls and the model re-derives its reasoning each step. That matches our long, repetitive thoughts. `sampling.yaml` now has `include_thoughts: false`. |
| `run_command` keeps only the FIRST 5,000 chars; pytest prints its verdict last | Our old advice (`| head`) hid verdicts. Prompt now says redirect to a file and `tail`. |
| On compaction, old tool calls/outputs are dropped; only model text survives and the task message is summarized | `{problem_description}` is repeated at the end of both instructions; the coder writes short notes after findings. |
| A prompt over 32768 minus `max_output_tokens` is an uncaught error that discards the patch even after `submit_patch` | Keep `max_output_tokens` at 8192 (16384 crashed 15661 in iter 1). |
| `search_similar_code` returns full node source with no cap (136k-259k chars seen); graph has only lowercase `calls` edges and no async functions; the query must match an existing node or it returns nothing | Never call it. Removed from the analyzer. Explains our empty results (not a regression). |
| The top bundle's analyzer has `run_command` (grep) | Ours did not, which is why it flailed on empty searches. Added. |
| Skill calls do not count toward `max_tool_calls` (Black Cat); Gemma never calls a skill unless the prompt names it | A deterministic toolkit (locate / show / tests / check) is a cheap alternative to training. Their `locate.py` ranks the reference-fix file #1 for 43% of public tasks, top-5 for 70%. Unscored so far (v11 pending). |
| `skip_summarization: true` ends the coder's turn after every analyzer call, which triggers a harness nudge | Seen in our traces. The 0.12 bundle still uses true; the walkthrough's v3 uses false. Left unchanged for now. |
| Sample submission errored when submitted unmodified (1 min, 10 calls, no-op adapters) and a 5-min/50-call variant scored 0.00 | Do not submit an `eval_config.yaml` or adapters we have not checked. |

## Scores seen on the public leaderboard (about 60 of ~120 hidden tasks; one task = 0.017; noise about +/-0.03)

0.12 (v10 / romanrozen bundle: coder + analyzer, thinking off, 8192 out, no eval_config), 0.10 (analyzer variants),
0.06-0.08 (single agent / compact budgets). All prompt-only. Nobody has shown an adapter that helps.

## LoRA / GRPO: why they wait

- Any adapter makes the harness start vLLM with 8 LoRA slots at rank 128; on 4x L4 the KV cache drops from
  about 46,000 to about 7,600 tokens (forum measurement), so long agent prompts stall.
- Adapters were silently zeroed by a vLLM double-registration bug until wheelhouse v23; the sample adapters
  are no-ops (every `lora_B` is zero). We would have to prove an adapter actually changes behaviour.
- Hidden tasks are private repos; our 129 public tasks are 4 repos, ~100 gradable locally.
- GRPO needs many rollouts. At ~6-10 min per rollout, 100 rollouts is 10-17 GPU-hours (arithmetic, not measured).
- Black Cat lists a LoRA as their next step but has not shipped one either.

## Decision

1. Run a time-safe, thinking-off bundle locally and read the projected full-run hours.
2. Submit once (1 submission per day) to get a real hidden-set score before investing in training.
3. Revisit LoRA only if a failure mode survives that prompts and tools cannot fix, and the KV-cache issue is understood.