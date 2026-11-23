cover = f"""
<section class="cover">
  <div class="eyebrow">Gemma 4 Developer Agent Competition · Group project</div>
  <h1>Prompt, post-train,<br/>policy gradient</h1>
  <div class="rule"></div>
  <p class="sub">A whole-project report on what moved a Gemma 4 software-engineering agent —
  and what did not.</p>
  <div class="meta">
    Progress report · 23 November 2026<br/>
    Group of three · nine project tasks · equal 33.3% per member<br/>
    Repository: <span class="mono">D:\\gemma4-devagent-competition</span> · branch <span class="mono">lora-sft-dataset-adapters</span>
  </div>
  <div class="chips">
    <div class="chip"><b>129</b>tasks with a gold patch</div>
    <div class="chip"><b>126</b>replay-verified SFT examples</div>
    <div class="chip"><b>{LIFETIME}</b>competition submissions</div>
    <div class="chip"><b>{BEST:.2f}</b>best public score</div>
    <div class="chip"><b>{N['episodes']}</b>episodes audited</div>
    <div class="chip"><b>10/10</b>GRPO property checks</div>
  </div>
  <div class="abstract">
    <strong>Summary.</strong> We tested three levers on one fixed Gemma 4 31B agent: prompt and budget
    engineering, supervised fine-tuning with a LoRA adapter, and group-relative policy optimisation. The
    competition arm reached <b>0.17</b>, three times on two byte-identical bundles, and nine adapter
    submissions never beat it (0.08–0.15). The RL arm explains why the weights did not move the score:
    at G=8, <b>{V_ALL[0]}%</b> of rollout groups are all-zero, so the advantage is exactly zero, and two
    independent real-harness collections produced five flat groups each. GRPO works in a controlled
    environment exactly when groups are mixed — G=1 cannot move, G=8 moves 0.23 → 0.97, and a constant
    reward moves nothing. This report covers all nine project tasks, the measurements behind each, and
    the next actions for the final nine days.
  </div>
</section>
"""

exec_summary = f"""
<section class="part">
  <div class="kicker">Executive summary</div>
  <h1>Three levers, one plateau</h1>
  <p class="lede">The project asked a practical question with an RL core: with the model and the
  per-task budget fixed, can post-training beat prompt engineering — and which change is responsible
  for any gain?</p>

  <p><strong>The original question.</strong> The competition supplies a fixed open-weight Gemma 4 31B,
  a sandboxed repository, real GitHub-issue-style tasks and hidden tests. The score is the fraction of
  tasks whose tests pass, one visible task is worth 0.017, and only the hidden score is a valid A/B.
  We held the model and the deployed budget fixed and varied three levers: the prompt and call budget,
  the weights (a rank-8 or rank-16 LoRA), and the learning algorithm (GRPO). The question was not
  “which method is fashionable?” but “which lever moves the hidden score, and can the reward support
  the RL one?”</p>

  <p><strong>What we built.</strong> A data pipeline that turns a 129-task gold corpus and
  {N['traces']} returned traces into a frozen 24-task hold-out and a replay-verified SFT set; a serving and
  packaging pipeline that has produced {LIFETIME} scored submissions; and an RL workstream with a
  reward-and-variance audit over {N['episodes']} episodes, a numpy GRPO implementation with a
  controlled ablation suite, and a real-harness collector that taps per-token log-probabilities. All
  nine tasks are in the repository and named in the division table on the next page.</p>

  <p><strong>What we found.</strong> The competition arm reached <b>0.17</b> on the v30 bundle and
  again on two later submissions; the worst score, 0.08, came from cutting thinking to 1,536. Nine
  adapter submissions span 0.08–0.15: the weights never beat base. The RL arm found the reason the
  reward cannot train: {N['resolved']} of {N['episodes']} episodes resolve (13.2%), and at G=8
  {V_ALL[0]}% of groups are all-zero, {V_ALL[1]}% mixed and {V_ALL[2]}% all-one. GRPO reproduces
  that arithmetic exactly — G=1 moves by zero, G=8 moves a warm policy from {G8['first']} to
  {G8['last']}, and a constant reward moves the weights by 0.0. On the real harness, two collections
  of 20 rollouts produced five flat groups each time.</p>

  <p><strong>What it means.</strong> Prompt shape and budget are the only measured lever on the hidden
  score; SFT is a real pipeline but not yet a winning policy; and online GRPO is a measured dead end
  on the current task pile, not a missing flag. The project's contribution is the comparison of all
  three levers, the working implementations, and the negative results stated as results. The next
  nine days should spend no GPU on a method whose precondition is absent.</p>

  <table>
    <caption>Whole-project headline numbers, all regenerated from the repository</caption>
    <thead><tr><th style="width:12%">Workstream</th><th style="width:40%">Quantity</th><th class="num" style="width:30%">Value</th><th>Source</th></tr></thead>
    <tbody>
      <tr><td>Data</td><td>Gold-patch tasks / frozen hold-out</td><td class="num">129 / 24</td><td class="mono">training_plan.md</td></tr>
      <tr><td>Data</td><td>SFT examples (train + hold-out) / current train rows</td><td class="num">126 (102+24) / 181</td><td class="mono">training_plan.md</td></tr>
      <tr><td>SFT</td><td>Installed adapter / deployment KV cost</td><td class="num">110 tensors, 43.9 MB / 46,352 → 37,552</td><td class="mono">training_plan.md</td></tr>
      <tr><td>Competition</td><td>Submissions / best / worst</td><td class="num">{LIFETIME} / {BEST:.2f} / 0.08</td><td class="mono">score_history.md</td></tr>
      <tr><td>Competition</td><td>Adapter submissions / best adapter</td><td class="num">9 / 0.15</td><td class="mono">score_history.md</td></tr>
      <tr><td>RL</td><td>Episodes / resolved / tasks</td><td class="num">{N['episodes']} / {N['resolved']} ({N['resolved_pct']}%) / {N['tasks']}</td><td class="mono">rl_reward_audit.md</td></tr>
      <tr><td>RL</td><td>G=8 all-zero / mixed / all-one</td><td class="num">{V_ALL[0]}% / {V_ALL[1]}% / {V_ALL[2]}%</td><td class="mono">rl_reward_audit.md</td></tr>
      <tr><td>RL</td><td>Real-harness collections</td><td class="num">2 × 20 rollouts, 5/5 groups flat</td><td class="mono">rl_plan.md W5</td></tr>
      <tr><td>RL</td><td>GRPO property checks</td><td class="num">10/10</td><td class="mono">rl_grpo_results.md</td></tr>
    </tbody>
  </table>

  <h2>How the project is divided</h2>
  <p>The whole project is cut into nine tasks, three per member, and each member owns one work
  package end to end. Every task has the same 3 h 20 min report budget, so each member contributes
  exactly 10 hours and 33.3%; the full task table with artifacts and acceptance checks is in the
  group administration section after Part 3.</p>
  <table class="division">
    <caption>Equal division by project task</caption>
    <thead><tr><th>Member</th><th>Work package</th><th class="num">Tasks</th><th class="num">Share</th></tr></thead>
    <tbody>
      <tr><td>Member 1</td><td>WP1 · Corpus, SFT data, and the adapter</td><td class="num">T1–T3</td><td class="num">33.3%</td></tr>
      <tr><td>Member 2</td><td>WP2 · Serving, prompt/budget, and the score ledger</td><td class="num">T4–T6</td><td class="num">33.3%</td></tr>
      <tr><td>Member 3</td><td>WP3 · Reward audit, GRPO, and real-system test</td><td class="num">T7–T9</td><td class="num">33.3%</td></tr>
    </tbody>
  </table>
</section>
"""

part1 = f"""
<section class="partflow">
  <div class="kicker">Part 1 · Member 1 · Tasks T1–T3 · 33.3%</div>
  <h1>Data and SFT: from 129 tasks to an adapter</h1>
  <p class="lede">This part covers the half of the project that turns the competition's tasks into
  training data: the corpus and its frozen hold-out, the trace-faithful SFT export, and the LoRA
  training and deployment checks.</p>
  <p class="small"><b>Tasks owned:</b> T1 task corpus and hold-out · T2 trace-faithful SFT export ·
  T3 LoRA training, QA and deployment cost.</p>

  <h2>1.1 The original project question</h2>
  <p>The project began with a practical question, not an RL question. The competition supplies a fixed
  open-weight model, a sandboxed repository, a set of real GitHub-issue-style tasks, and hidden tests.
  An agent gets a small number of tool calls and a wall clock per task; the score is the fraction of
  tasks whose tests pass. Our question was:</p>

  <div class="callout">
    <p class="q">With the model held fixed — Gemma 4 31B, optionally plus a rank-8 LoRA — and the
    deployed budget held fixed at 28 tool calls and 330 seconds per task, can post-training on this
    competition's own tasks make an agent resolve more real software-engineering tasks than
    prompt-and-budget engineering alone; and, if the score moves, which lever — prompt/budget,
    weights, harness configuration, or measurement — is responsible?</p>
    <p class="small">The project's framing question, reconstructed from the planning documents and the
    submission ledger.</p>
  </div>

  <p>Each clause is doing work. <strong>“Model held fixed”</strong> removes scale as a confound.
  <strong>“Budget held fixed”</strong> matters because the score is measured under a clock, so gains
  that need unlimited time do not count. <strong>“The competition's own tasks”</strong> restricts the
  data to what the rules and hold-out permit. <strong>“Which lever”</strong> is the design: one change
  per submission where possible, the hidden score as the only A/B, and a pre-registered decision band
  for every bundle.</p>

  <p>That question produced a score history, not a clean causal answer — several knobs moved at once in
  the 0.17 run — but it produced a prior: the reachable band was roughly 0.10–0.17, at 0.017 per
  visible task, with about 15% of tasks flipping between two passes of one bundle. The next question
  was therefore not “which algorithm?” but “which of the three levers can move anything?” This part
  answers it for data and SFT.</p>

  <h2>1.2 T1 — The task corpus and the frozen hold-out</h2>
  <p>The competition ships 129 tasks with a gold patch: 67 fastapi, 48 rich, 13 requests and 1 httpx.
  About 100 are gradable locally; the rest are blocked by environment details such as
  <span class="mono">inline_snapshot</span> and <span class="mono">httpbin</span>, or by a harness that
  cannot apply its own test patch. That skew matters for every result in this report: the corpus is
  four repositories, not a random sample of software engineering.</p>

  <p>The corpus is also unevenly gradable. The local sandbox imports released wheels for src-layout
  repositories, so some requests and httpx tasks score zero however good the patch is; three sampled
  tasks encode unlearnable hidden interfaces (an exact message, an April Fool's string, a seven-name
  module); and one task's test patch cannot be applied by the harness at all. These are measurement
  defects, not policy failures, and every one of them is a task whose reward is constant-zero for a
  reason the model cannot influence.</p>

  <table>
    <caption>The corpus and its frozen hold-out, by repository</caption>
    <thead><tr><th>Repository</th><th class="num">Gold-patch tasks</th><th class="num">Frozen hold-out</th></tr></thead>
    <tbody>
      <tr><td>fastapi</td><td class="num">67</td><td class="num">13</td></tr>
      <tr><td>rich</td><td class="num">48</td><td class="num">8</td></tr>
      <tr><td>requests</td><td class="num">13</td><td class="num">2</td></tr>
      <tr><td>httpx</td><td class="num">1</td><td class="num">1</td></tr>
      <tr><td><b>Total</b></td><td class="num"><b>129</b></td><td class="num"><b>24</b></td></tr>
    </tbody>
  </table>

  <p>Because the hidden tasks are private repositories, a repo-mixed hold-out is mandatory. We froze
  24 tasks before any training run — 13 fastapi, 8 rich, 2 requests and 1 httpx — excluded
  environment-blocked tasks, and flagged the harness-blocked and src-layout cases. The list is
  <span class="mono">training/holdout_tasks.json</span>; <span class="mono">freeze_holdout.py --check</span>
  regenerates and verifies it. Every exporter and collector carries a hard guard against sampling it.
  The guard is not decoration: the audit shows 120 of 190 returned episodes are on hold-out tasks, and
  130 of 210 traces are hold-out, so a missing guard would silently train on the only clean test we
  have. The two tasks near p = 0.5 that make a GRPO group mixed are also hold-out, which is why the
  variance filter in Part 3 is arithmetic we may not use.</p>

  <h2>1.3 T2 — Trace-faithful prompts and the SFT export</h2>
  <p>An SFT example is only as good as the prompt it reproduces. Our first export rebuilt the system
  turn, the instructions block and the layout framing from prose in the harness README. All three were
  wrong on 102 of 102 examples. The harness passes <span class="mono">submission/prompts/system.md</span>
  verbatim, placeholder included; section 5 is <span class="mono">## Instructions:</span> with
  different text; and the problem statement is printed unmodified. The fix came from diffing the
  rebuilt prompt against the <span class="mono">source: user</span> and <span class="mono">source:
  system</span> steps of a returned trace. The captured blocks now carry their SHA-256 in the code and
  the manifest (<span class="mono">4e17c536…</span> instructions, <span class="mono">a53c8e31…</span>
  system), and <span class="mono">export_sft.py</span> refuses to read a task if a later capture
  disagrees. This is the project's main data lesson: the prompt is captured from a trace, never
  reconstructed.</p>

  <p>The first full export produced <strong>126 examples</strong> — 102 train and 24 hold-out — as a
  system turn, a user turn, and one assistant turn whose tool calls are the gold patch. Every call was
  replayed against the repository snapshot: <strong>126/126, zero errors</strong>. Three patches longer
  than 40,000 characters are skipped by default. The data was published as a private Kaggle dataset
  (3.89 MB train, 0.94 MB hold-out, 2.5 KB manifest) and attached to the training notebook, never to
  the scored session. One example is deliberately narrow: the system turn is the live prompt, the user
  turn is the captured harness prompt plus the problem statement, and the only loss target is the
  assistant's tool-call turn. The gold patch is replayed as edit calls against the snapshot, so the
  model learns the tool contract rather than a blind whole-file write. This is why the reverse-apply
  check matters: a row that does not reproduce the patch is a training example for the wrong action.</p>

  <p>The corpus then grew to <strong>181 train rows</strong>: 105 gold-patch rows and 76 verified
  trajectory-prefix rows from resolved agent traces, with the 24-task hold-out unchanged. A detour is
  worth recording. A 525-row loop corpus over 105 tasks was built to teach the test-read-edit-rerun
  loop; it trained 264 steps, drove loss to 0.02–0.30, produced a REAL 110-tensor adapter, and then
  resolved 1/10 against base's 3/10. Four epochs at learning rate 2e-4 collapsed the policy onto
  <span class="mono">submit_patch</span>, the most reinforced action. The corpus shape, not the
  optimizer, was the defect. That result is why the current 181-row set keeps one action per
  trajectory step and why the next data bet is scale and repo diversity, not more epochs.</p>

  <div class="figure">
    {sft_pipeline()}
    {cap("1", "The data and SFT pipeline. 129 gold-patch tasks become 126 replay-verified examples (102 train, 24 hold-out); the installed adapter has 110 lora_B tensors and costs 19% of the KV cache, still above the agent's prompt ceiling.", "docs/training_plan.md")}
  </div>

  <h2>1.4 T3 — LoRA training, adapter QA, and deployment cost</h2>
  <p>Stage-1 SFT is rank-8 q/v LoRA on the assistant turns; the prompt is context, not a loss target.
  The recipe trains on the attached 4-bit Kaggle base, one L4, with a single transformers + peft +
  bitsandbytes load. The first full run trained 100 examples for 13 steps in 6,068 s (1 h 31 m), loss
  1.682 → 0.778, and wrote a 509.4 MiB rank-16 adapter. The latest full run trained 181 rows for
  <strong>24 optimizer steps</strong> — not the 92 the cell printed — in four epochs, loss
  3.1516 → 0.9302, and wrote a <strong>110-tensor, 43,859,880-byte</strong> adapter, sha
  <span class="mono">427eefe5…</span>. It is installed at
  <span class="mono">submission/adapters/main_lora/</span> and is <em>not served</em>: the shipped
  bundle is the base arm.</p>

  <p>The run has to fit one L4 session: 31B QLoRA needs about 22 GB, an RTX 5070 Ti's 16 GB does not
  fit, and Cell F rejects non-bf16 hardware before loading. Checkpoints live under
  <span class="mono">/kaggle/working/lora_out/torch</span> and resume only when both the recipe and the
  data fingerprint match. The retired four-process DDP alternative loaded multiple model copies and
  measured about 3 h 20 for nine minutes of training, so it was removed rather than offered as a
  switch. For the 181-row set one session is enough.</p>

  <p>Two QA defects were caught and fixed, and both would have made a bad adapter look fine. The
  adapter check first inspected only the dtype of every <span class="mono">lora_B</span> tensor; dtype
  cannot separate a trained adapter from peft's zero-initialised one. It now reads the values and
  prints <span class="mono">REAL</span>, <span class="mono">NO-OP</span>,
  <span class="mono">PARTIAL</span>, <span class="mono">DIVERGED</span> or
  <span class="mono">SUSPECT</span> per tower, with the vision tower judged separately because the
  corpus is text-only. Separately, the first GPU run selected 2× T4 and loaded float32 weights; the
  loader now hard-exits without bf16, so the mistake costs seconds rather than a 20-minute download.</p>

  <p>Deployment cost was measured before it was argued about. Starting vLLM twice on the same bundle
  gave a KV cache of <strong>46,352 tokens</strong> without an adapter and <strong>37,552</strong> with
  one — a 19% drop, not the 84% reported on the forum — at the same served
  <span class="mono">max_model_len</span> of 32,768. The drop comes from reserving eight LoRA slots at
  rank 128, so it applies to any adapter shipped in this configuration. Since prompts are 10–30k
  tokens and 37,552 clears that ceiling, a main-agent adapter is deployable. The caveat is decisive:
  the sample adapter used for the measurement is a no-op, so this proves cost, not behaviour.</p>

  <p>An early paired A/B made the same point locally. On ten tasks with the same prompts and coverage,
the adapter and base arms both resolved 1/10; mean tool calls were 17.3 vs 17.2, mean patch size 974
vs 935 characters, and the adapter arm hit the timeout six times against base's four. No dimension —
resolution, call cost, patch size, latency — earned the adapter its ~490 MB and its deployment
complexity. The current adapter is smaller (43.9 MB, 110 tensors), but the hidden record has not
changed: nine adapter submissions span <strong>0.08–0.15</strong>; the best, 0.15, is one task above
the 0.13 base at the same v31 bundle and inside the ±0.03 flip noise. No adapter has scored 0.17.
The data pipeline is real and the adapter verifies REAL; the policy it produces is not better than
the base policy on the hidden set.</p>

  <h2>1.5 What Part 1 establishes</h2>
  <p>Three artifacts are now reproducible without a GPU: the 24-task hold-out, the trace-faithful SFT
  set (126 examples, later 181 rows), and a trained adapter with a value-level QA gate. The measured
  answer to T3 is negative: the adapter costs 19% of the KV cache, is deployable, and does not beat
  base. That is a result, not a setup failure. It hands Part 2 a concrete question: if the weights
  are not the lever, what did move the score from 0.08 to 0.17?</p>

  <p>The next data bet is therefore scale and diversity, not another epoch. The 181-row set is still
  four repositories; the public SWE-smith/SWE-rebench loader is written and checks 6/6 on a fixture,
  but a public row is usable only after a repository snapshot exists, because the exporter derives
  each <span class="mono">old_string</span> by replaying edit calls. That is one clone per repo, not a
  flag, and it is the honest cost of the next SFT run.</p>
</section>
"""

part2 = f"""
<section class="partflow">
  <div class="kicker">Part 2 · Member 2 · Tasks T4–T6 · 33.3%</div>
  <h1>Competition engineering: serving, tuning, nineteen submissions</h1>
  <p class="lede">This part covers the competition arm end to end: the notebook and bundle that serve
  the agent, the prompt and budget experiments, the adapter submissions, and the ledger that turns
  nineteen scores into decisions.</p>
  <p class="small"><b>Tasks owned:</b> T4 serving notebook and bundle · T5 prompt, budget and adapter
  experiments · T6 submission ledger and hidden-score analysis.</p>

  <h2>2.1 T4 — The serving notebook and the bundle</h2>
  <p>The scored artifact is a Kaggle notebook that rebuilds a six-file submission tree and starts
  vLLM. Cell A asserts the mounted prompt and config bytes before anything is served; Cell C installs
  the agent; Cell D runs the ten-task local read; Cell E writes traces; Cell R verifies the adapter
  fingerprint and the arm. The notebook is the artifact, so it is imported rather than pasted, and a
  plain <span class="mono">sync_cells.py</span> pass proves the notebook, the cell source and the
  paste document are byte-identical. The bundle is small on purpose: <span class="mono">agent.yaml</span>,
  <span class="mono">eval_config.yaml</span>, <span class="mono">prompts/*</span>,
  <span class="mono">configs/*</span>, <span class="mono">sub_agents/*</span>, and the optional
  <span class="mono">adapters/</span> slot. The packager walks the tree and allows 3 GiB, but the
  scored bundles are kilobytes: v42 is 6,816 bytes of prompt plus config.</p>

  <p>Two disciplines make the arm reproducible. First, the notebook is imported, never hand-pasted;
  <span class="mono">notebooks/sync_cells.py</span> owns every cell copy and a plain pass proves the
  notebook, the paste doc and the cell source are byte-identical. Second, every artifact is pinned by
  dataset version and verified in-session. A returned notebook's dataset pin is not proof of what
  ran: the v29 return still carried an older id even though Cell A printed the v29 prompt, so Cell A's
  hash assertion, not the metadata, is the evidence. v42's session printed
  <span class="mono">system.md: 6816 B sha256 7aa9d164</span> and
  <span class="mono">OK: v42 … base arm</span>, which is the only proof that the pruned text was
  served.</p>

  <p>Packaging has its own traps, and they cost submissions when ignored. The uploader ships any file
  under <span class="mono">adapters/</span> whose extension is allowed, so an untracked local adapter
  directory can add 43 MB to a bundle that is supposed to be kilobytes; the fix is a staging tree with
  exactly the six shipped files and a <span class="mono">datasets files</span> check. A dataset version
  that reports Ready is not immediately downloadable, and a returned notebook's dataset pin is not
  evidence of what ran. The only proof is in-session: Cell A prints the prompt size and hash, Cell R
  prints the adapter fingerprint and the arm. Every later claim in this part rests on those two
  outputs, not on metadata.</p>

  <p>Cell D's ten-task read is the only cheap behavioural signal, and it is diagnostic, not decisive.
  It reports resolved count, non-empty patches, malformed calls, clock timeouts and per-task traces;
  those traces are how the two tool defects behind v31 were found — 38 calls rejected for a missing
  argument and 10 scratch files written into the repo. The read never ranks two arms: v30 resolved
  0/10 locally and scored 0.17. Its value is the failure description, not the number.</p>

  <p>The serving configuration is 28 tool calls, 5.5 minutes, 80 turns and a 240 s command timeout,
  thinking 4096, <span class="mono">max_output_tokens</span> 6144, temperature 0.4, top_p 0.95. The
  call cap is soft: <span class="mono">rich_4070</span> ran 41 calls under a 28-call cap and
  <span class="mono">fastapi_15023</span> ran 32, so the clock is the only hard stop. That fact kills
  the simplest budget theory — “cut the cap and the agent finishes sooner” — before it reaches a
  submission.</p>

  <h2>2.2 T5 — Prompt, budget and adapter experiments</h2>
  <p>The competition arm has run nineteen submissions. Before v30, two prompt hypotheses were tested
  and rejected. v28 removed the skill directory and rewrote the pacing rules around the clock; on the
  ten pinned hold-out tasks it resolved 2/10, identical to the 0.13 bundle on the paired subset. The
  skill experiment was even clearer: the prompt invoked <span class="mono">run_skill_script</span> and
  the returned run called it <strong>0 times in 10 tasks</strong>, because the harness exposes no such
  tool. Prompt prose was not the lever. The first six submissions served an adapter at a
  20-call/4.5-minute budget and sat at 0.08–0.13. Run 6 is the controlled case for thinking: the same
  adapter and config with reasoning capped at 1,536 scored <strong>0.08</strong>, the worst result in
  the ledger. Starving the model cost 0.04; the weights were not the problem.</p>

  <p>v29 is the counter-example that makes the budget argument. Capping thinking at 1,536 and cutting
  the budget to 20 calls/4.5 minutes did free time, but the time went into more calls: 185 calls in
  2,316 s against v28's 166 in 1,953 s, five tasks still hit the clock, and resolved fell 2/10 → 1/10.
  The prompt also told the agent to edit by call 3 and submit by call 12; the model followed the
  schedule and still ran out of clock. That is why the v30 fix was a budget the clock can spend, not
  another pacing sentence.</p>

  <p>Run 7 (v30) is the only large step. Seven things changed together: the adapter was removed, calls 20 → 28,
  clock 4.5 → 5.5 minutes, turns 24 → 80, command timeout 120 → 240 s, thinking 1,536 → 4,096, and a
  prompt rebuilt from the public 0.18–0.24 record at 8,444 bytes instead of 16,716. It scored
  <strong>0.17</strong>, +0.09 over the previous submission. The score cannot be decomposed task by
  task, but the public record and the traces pin the shape: a budget the clock can spend, thinking
  back at 4,096, and a shorter prompt built from evidence rather than from our own failure census.</p>

  <p>What followed is a plateau, and the ledger is honest about it. v31 added two rules — a
  malformed-call escalation and a no-scratch-files rule — and scored 0.13. v32 cut
  <span class="mono">max_output_tokens</span> to 6,144 and scored 0.15; the cap never fired. v33
  changed pacing and added a prefix-cache probe and scored 0.12. v37 read 3/10 locally and scored
  0.15. The loop-v2 adapter scored 0.13. v40 raised the cap to 34 calls and scored 0.12 — six extra
  calls cost the gain, because 34 calls cannot fit 330 seconds at 9.8–10.6 s per call, and the pace
  milestones had to move with it. v41 returned to the 8,444-byte text with temperature 0.4 and scored
  <strong>0.17</strong> again, a decimal-for-decimal repeat of row 7. v42 pruned the prompt to 6,816
  bytes (deletion only, all thirteen rules kept) and is submitted as ref
  <span class="mono">58729477</span>, pending; its local read is 3/10, the first base-arm read above 1/10.</p>

  <p>The adapter arm has nine scored runs: 0.10, 0.13, 0.12, 0.10, 0.12, 0.08, 0.15, 0.13 and 0.15.
  The first adapter swap moved 0.10 → 0.13, which was real but small; the best adapter, 0.15, is one
  task above the same-bundle base and inside the flip noise. Four weight sets at one configuration
  spread 0.03, and a public 820-tensor rank-16 LoRA scored 0.10. No adapter has reached base's 0.17.
  The 2×2 at the v31 budget makes the interaction explicit: base + 8,444 B = 0.17, adapter + 8,444 B
  = 0.13, base + 9,163 B = 0.13, adapter + 9,163 B = 0.15. The adapter adds at most one task, and only
  in the cell where the base prompt is already the weaker one. That is not a weight effect worth
  another training run.</p>

  <table>
    <caption>The experiments that define the plateau; full 19-row ledger in Appendix B</caption>
    <thead><tr><th>Bundle</th><th>Change</th><th class="num">Score</th><th>Reading</th></tr></thead>
    <tbody>
      <tr><td>v29</td><td>thinking 4096 → 1536, 20 calls, adapter on</td><td class="num">0.08</td><td>Starving thinking cost 0.04.</td></tr>
      <tr><td>v30</td><td>base arm, 28 calls / 5.5 min / 80 turns, 8,444 B</td><td class="num">0.17</td><td>The only large step: +0.09.</td></tr>
      <tr><td>v31</td><td>v30 + two rules, base</td><td class="num">0.13</td><td>Rules did not separate from noise.</td></tr>
      <tr><td>v32</td><td>max output 8192 → 6144</td><td class="num">0.15</td><td>Cap never fired.</td></tr>
      <tr><td>v37</td><td>pacing rewrite, adapter loop-v1</td><td class="num">0.15</td><td>Best adapter, still below base.</td></tr>
      <tr><td>v40</td><td>34-call cap</td><td class="num">0.12</td><td>Extra calls do not fit the clock.</td></tr>
      <tr><td>v41</td><td>v30 bytes, temperature 0.4</td><td class="num">0.17</td><td>Sampler is flat.</td></tr>
      <tr><td>v42</td><td>prompt pruned to 6,816 B</td><td class="num">pending</td><td>One-variable A/B against row 18.</td></tr>
    </tbody>
  </table>

  <h2>2.3 T6 — The ledger and what the score says</h2>
  <p>The ledger is the project's measurement system: one row per submission with ref, arm, adapter,
  budget, thinking, prompt size and what changed. It is also a warning system. Row 15 is a
  byte-identical repeat of row 7 and scored 0.17 again, which measures the noise floor rather than a
  new idea. About 15% of tasks flip between two passes of one bundle, so ±0.03 is not evidence; one
  visible task is 0.017, and the public leader is 0.24, about four tasks above our best.</p>

  <p>The decision bands are the other half of the ledger. Before v42's score exists, its bands are
  already written: <b>≥ 0.20</b> means prompt size is the lever, so prune toward 5.5 KB; <b>0.16–0.19</b>
  means the schedule, not the prose, is the ceiling, so hold 6,816 bytes and move <span class="mono">top_p</span>
  or <span class="mono">temperature</span>; <b>≤ 0.15</b> means deleting the anecdotes cost something,
  so restore the 8,444-byte text and move the first-edit milestone instead. Writing the bands before
  the score is what stops a result from being reinterpreted after the fact.</p>

  <p>The ledger is also a gate against wasted quota. A submission needs a Kaggle version number, and
  that number must be checked against the artifact already scored: on 2026-11-16 a “reproduction
  check” sent version 48 again, an artifact already scored 0.17 as row 7, so it could not produce new
  information and cost a lifetime submission. Submitting an already-scored bundle measures noise;
  measuring noise is free locally. Each row therefore records version → artifact → ref → score, and a
  row without a version is incomplete even when its score is known.</p>

  <p>Three readings survive the noise. First, <strong>prompt and budget moved the score more than
  weights did</strong>: the largest single step is +0.09 from v30, and nine adapter runs top out at
  0.15. Second, <strong>the local hold-out never ranked the arms</strong>: v30 read 0/10 locally and
  scored 0.17; the loop-v2 adapter read 4/10 and scored 0.13; v37 read 3/10 and scored 0.15. A local
  read is a floor plus failure descriptions, never a gate. Third, <strong>no single knob has separated
  since v30</strong>: the 8,444-byte text has scored 0.17 twice and 0.15 once, and every prompt variant
  around it has landed inside 0.12–0.15. That is why v42 is a one-variable deletion test rather than
  another rewrite.</p>

  <div class="figure">
    {score_line()}
    {cap("2", "The scored submission record. The dashed line is the project's best public score (0.17, reached on rows 7, 15 and 18); row 15 is a byte-identical repeat of row 7. Row 19 (v42) is pending and not plotted as a score.", "docs/score_history.md")}
  </div>

  <h2>2.4 What Part 2 establishes</h2>
  <p>The competition arm has a working serving pipeline, a reproducible ledger, and a measured
  plateau at 0.12–0.17. The only large move came from fixing the budget and rebuilding the prompt, not
  from weights. v42 is the one open cell: if the pruned 6,816-byte text holds 0.17, the ceiling is the
  schedule and the next test is a sampler knob; if it drops, the deleted anecdotes were carrying a rule. The 0.17 bundle is base, 28 calls, 5.5 minutes, thinking 4,096 and 8,444 bytes. The
  open question is now the RL one: if the score is this insensitive to weights, is the competition's
  reward even a trainable signal? Part 3 answers that with the audit and the GRPO ablation.</p>
</section>
"""

part3 = f"""
<section class="partflow">
  <div class="kicker">Part 3 · Member 3 · Tasks T7–T9 · 33.3%</div>
  <h1>RL research: the reward, the algorithm, the real system</h1>
  <p class="lede">This part asks whether the competition's binary reward can train a policy at all,
  implements GRPO to test the arithmetic, and then samples the real harness to see whether the
  variance survives outside the audit.</p>
  <p class="small"><b>Tasks owned:</b> T7 reward and variance audit · T8 GRPO and controlled ablations ·
  T9 real-harness collections and next steps.</p>

  <h2>3.1 T7 — The reward and variance audit</h2>
  <p>The audit turns every returned Kaggle run into one episode table. It deduplicates batches by
  content hash — <span class="mono">iter11</span> existed twice under <span class="mono">backup/</span>,
  which had inflated the corpus from {N['episodes']} to 200 episodes — and records per-task p with
  Wilson intervals, group-size simulations at G=2, 4, 8 and 16, dense-reward coverage, and reward
  hygiene. The corpus is {N['episodes']} episodes from {N['configs']} returned configurations,
  covering {N['tasks']} tasks; {N['resolved']} resolve ({N['resolved_pct']}%). Its {N['traces']}
  traces hold {N['steps']:,} steps.</p>

  <p>The split is the first constraint: 120 episodes are on frozen hold-out tasks, leaving 70
  train-pile episodes of which 7 resolve. The rest of the arithmetic is worse. At G=8 over all tasks,
  <strong>{V_ALL[0]}% of groups are all-zero</strong>, {V_ALL[1]}% are mixed and {V_ALL[2]}% are
  all-one. On the ten-task practice set the mixed share is {V_PRACTICE[1]}% and all-zero
  {V_PRACTICE[0]}%; restricting to tasks with 0 &lt; p &lt; 1 raises mixed to {V_FILTER[1]}%, but all
  four of those tasks are hold-out, so the filter is arithmetic we may not use. A dense reward parsed
  from the grader's pytest log covers {N['dense_n']}/{N['dense_total']} episodes and finds
  {N['near_miss']} near-misses, but it is a measurement, not a training signal we have collected at
  scale.</p>

  <p>The audit also kills the obvious offline shortcut. Of the 190 episodes, zero train-pile tasks
  have both a success and a failure: the four that resolved did so on every attempt, and every task
  with both outcomes is frozen. Same-task preference pairs therefore do not exist. The only admissible
  signal is 282 cross-task step pairs over 1,457 train-pile steps — which is why the plan moved from
  DPO-style pairs to data scale and to testing the reward directly.</p>

  <div class="figure">
    {stacked_bars()}
    {cap("3", "Group composition at G=8. On the current task pile most groups carry no advantage; the only set with a healthy mixed share is the variance-filtered set, and all four of its tasks are in the frozen hold-out.", "docs/rl_reward_audit.md")}
  </div>

  <h2>3.2 T8 — GRPO from scratch and its controlled test</h2>
  <p>GRPO computes the advantage from the rewards inside a group of rollouts on one task:
  Â<sub>i</sub> = (R<sub>i</sub> − mean(R<sub>1..G</sub>)) / std(R<sub>1..G</sub>). If every rollout
  gets the same reward, the numerator is zero and so is the gradient, however good the optimiser.
  <span class="mono">training/grpo.py</span> implements the estimator in numpy: group-standardised
  advantage, a PPO-clipped surrogate against the sampling policy, a k3 KL penalty against a frozen
  reference, and an entropy bonus. Writing it by hand makes the failure mode testable: a constant
  reward must produce exactly zero, which is arithmetic rather than an empirical hope.</p>

  <p>The real harness cannot run locally, so the estimator is tested on a distilled mini-SWE MDP:
  five macro-actions (grep, read, edit, run_tests, submit), eight steps, a binary reward only at
  submit, and a behaviour-cloning warm start at 0.36 against a full-SFT ceiling of 0.97. An edit fixes
  the bug with probability 0.02 without reading and 0.67 after grep + read — the measured shape of
  our traces, where localization separates a guess from a fix. Every run uses the same seeds, 60
  updates and a greedy evaluation on 64 held-out seeds, so a row difference is the named factor.</p>

  <table>
    <caption>The ablation table; every row is one factor</caption>
    <thead><tr><th>Run</th><th class="num">First → last</th><th class="num">All-zero groups</th><th class="num">Mean |grad|</th></tr></thead>
    <tbody>
      <tr><td>GRPO warm, G=1</td><td class="num">{G1['first']} → {G1['last']}</td><td class="num">{G1['zero']}</td><td class="num">{G1['grad']}</td></tr>
      <tr><td>GRPO warm, G=2</td><td class="num">{G2['first']} → {G2['last']}</td><td class="num">{G2['zero']}</td><td class="num">{G2['grad']}</td></tr>
      <tr><td>GRPO warm, G=8</td><td class="num">{G8['first']} → {G8['last']}</td><td class="num">{G8['zero']}</td><td class="num">{G8['grad']}</td></tr>
      <tr><td>GRPO cold, sparse</td><td class="num">{COLD['first']} → {COLD['last']}</td><td class="num">{COLD['zero']}</td><td class="num">{COLD['grad']}</td></tr>
      <tr><td>GRPO cold, shaped</td><td class="num">{SHAPED['first']} → {SHAPED['last']}</td><td class="num">{SHAPED['zero']}</td><td class="num">{SHAPED['grad']}</td></tr>
      <tr><td>GRPO warm, zero-variance reward</td><td class="num">{ZERO['first']} → {ZERO['last']}</td><td class="num">{ZERO['zero']}</td><td class="num">{ZERO['grad']}</td></tr>
    </tbody>
  </table>

  <p>Four claims follow. A group baseline is what makes it work: G=1 cannot move, while G=2 and G=8
  both reach roughly 0.95 — the baseline, not the sample count beyond two, is the active ingredient.
  A warm start dominates a cold start under a sparse reward: {COLD['first']} → {COLD['last']} in the
  same 60 updates that take a warm policy from {G8['first']} to {G8['last']}. Reward shaping
  substitutes for variance: a shaped cold policy reaches 0.97 with no all-zero groups. And a constant
  reward is not a weak signal but no signal: the zero-variance control moves the weights by exactly
  0.0. <span class="mono">tests/test_grpo.py</span> pins these properties and passes 10/10 without
  torch or a GPU.</p>

  <div class="figure">
    {dumbbell()}
    {cap("4", "Greedy resolve rate before and after 60 GRPO updates on the miniature SWE MDP. The hollow dot is the starting policy, the filled dot the final policy; G=1 and the constant-reward control move by exactly zero.", "docs/rl_grpo_results.md")}
  </div>

  <h2>3.3 T9 — Two real-harness collections, five flat groups each</h2>
  <p>The miniature environment says GRPO works when groups are mixed. The real harness is the test
  that matters. <span class="mono">notebooks/cells/collect_rollouts.py</span> is a separate Kaggle
  cell so the scored Cell D is untouched. It samples k=4 rollouts per task at temperature 1.0 on the
  base arm, stores each rollout's reward and trace, and taps per-token log-probabilities from vLLM
  through <span class="mono">litellm</span> and <span class="mono">google.adk.models.lite_llm</span>.
  Both collections report zero missing log-probs, which closes the instrumentation question and
  leaves the reward question.</p>

  <p>The first collection ran five tasks × four samples: 20 rollouts in 80 minutes, 584 completions
  and 137,135 per-token log-probs. Every group was flat. The failures are not random:
  <span class="mono">rich_4075</span> failed exactly
  <span class="mono">test_print_empty_with_end</span> in all four samples (0.99 four times);
  <span class="mono">rich_4076</span> failed the same three decode tests; and both
  <span class="mono">requests</span> tasks never reached a test because their snapshot's
  <span class="mono">conftest.py</span> declares <span class="mono">httpbin</span> in terms of itself.
  One group looked mixed — 0.43, 0.00, 0.43, 0.43 — and it was an artifact: the harness stores only
  the first 6,016 characters of <span class="mono">test_output</span>, the pytest summary was cut, and
  the scorer paid the cut log 0.0. The audit now returns <em>unknown</em> for a cut log, which leaves
  3 × 0.43 and a flat group. The second collection, in the v42 session, reproduced the result: 20
  rollouts, 581 completions, zero missing log-probs, every group flat.</p>

  <p>The variance the audit measured is real, but it is <em>between</em> policies: 19 returned
  configurations, several prompts, temperatures and budgets. A group-relative method needs variance
  <em>within</em> one policy on one task at one temperature. Those are different quantities, and the
  first had been quietly standing in for the second. This is the answer W5 existed to produce, and it
  is why the RL plan moved to data scale and dense-reward mining rather than another GRPO run.</p>

  <h2>3.4 Whole-project findings</h2>
  <div class="finding"><div class="n">F1</div><p><b>Prompt shape and budget are the only measured
  lever on the hidden score.</b> The largest step is +0.09 from v30's rebuild; nine adapter runs top
  out at 0.15, below base's 0.17.</p></div>
  <div class="finding"><div class="n">F2</div><p><b>Thinking has a floor.</b> The same adapter and
  config at 1,536 thinking scored 0.08; 0.04 below its 4,096 counterpart. The lowest score in the
  ledger came from starving the model, not from bad weights.</p></div>
  <div class="finding"><div class="n">F3</div><p><b>The SFT pipeline is real; the policy is not yet
  better.</b> 126 replay-verified examples, a 110-tensor REAL adapter, and a deployable 19% KV cost —
  yet no adapter beats base. Data shape matters: the 525-row loop corpus collapsed onto
  <span class="mono">submit_patch</span> and resolved 1/10 against base's 3/10.</p></div>
  <div class="finding"><div class="n">F4</div><p><b>The local hold-out is a floor, not a ranking.</b>
  v30 read 0/10 and scored 0.17; loop-v2 read 4/10 and scored 0.13; v37 read 3/10 and scored 0.15.
  The hidden score is the only A/B.</p></div>
  <div class="finding"><div class="n">F5</div><p><b>GRPO needs within-group variance, and G=1 is not
  a baseline.</b> At G=8, {V_ALL[0]}% of groups are all-zero on the current pile; the controlled
  ablation shows G=1 {G1['first']} → {G1['last']} with mean gradient {G1['grad']}, while G=8 moves
  {G8['first']} → {G8['last']}.</p></div>
  <div class="finding"><div class="n">F6</div><p><b>On the real harness, the variance was between
  policies, not within one.</b> Two independent collections, 20 rollouts each, produced five flat
  groups each time. Online GRPO is a measured dead end on the current task pile.</p></div>

  <h2>3.5 Corrections and limitations</h2>
  <p>Four corrections were made while preparing this report. The audit double-counted
  <span class="mono">iter11</span>, inflating the corpus from {N['episodes']} to 200 episodes;
  content-hash dedupe fixed it. The first SFT export rebuilt the prompt from prose and was wrong on
  102/102 examples; trace capture fixed it. The adapter check inspected dtype only and could not see a
  no-op; value-level QA fixed it. And two resolved rows carry an empty patch, so the binary reward has
  a small false-positive rate that has not been audited task by task.</p>

  <p>The limitations to state plainly: per-task p rests on 1–12 attempts with wide Wilson intervals;
  the miniature environment is a distillation, not the harness; the dense reward parses only
  {N['dense_n']}/{N['dense_total']} episodes; the KL reference pass was never collected; 19 batches
  are not 19 independent policies; the 77.4% variance filter is arithmetic on hold-out tasks and is
  not available for training; and v42's score is still pending. None of these reverses the conclusion,
  and each is a place a reviewer should push.</p>

  <h2>3.6 What to do next</h2>
  <p>The next nine days have one rule: no new experiment unless it changes a decision. The list is
  ordered by dependency, with an owner and a proof.</p>
  <table>
    <caption>Next actions, 23 November – 2 December</caption>
    <thead><tr><th style="width:14%">When</th><th>Action</th><th style="width:13%">Owner</th><th style="width:17%">Proof it is done</th></tr></thead>
    <tbody>
      <tr><td>Now</td><td>Read ref <span class="mono">58729477</span> (v42). If it has left PENDING, record the score and apply the pre-registered band in <span class="mono">docs/score_history.md</span>.</td><td>Member 3</td><td>Ledger row 19 complete</td></tr>
      <tr><td>Now</td><td>Read v42's Kaggle <em>version number</em> off the Versions tab and fill the ledger's <span class="mono">?</span>; no submission instruction may name a version not in the ledger.</td><td>Member 3</td><td>Version → artifact → ref row</td></tr>
      <tr><td>24 Nov</td><td>Apply the band: <b>≥ 0.20</b> prune 6,816 B toward 5.5 KB; <b>0.16–0.19</b> hold bytes and move <span class="mono">top_p</span> 0.9 or <span class="mono">temperature</span> 0.6; <b>≤ 0.15</b> restore the 8,444 B text and take the schedule knob.</td><td>Member 2</td><td>Next bundle differs by one knob</td></tr>
      <tr><td>24–26 Nov</td><td>Scale the SFT data on the 181-row set: add repository-diverse gold rows and verified trajectory prefixes; never train on the hold-out. Publish a new dataset version and train once.</td><td>Member 1</td><td>Train rows &gt; 181; adapter REAL; hold-out untouched</td></tr>
      <tr><td>24–26 Nov</td><td>For RL, mine only train-pile tasks with a non-degenerate dense reward (4/6 today). Never sample the practice set. This is the only legal path to an online GRPO batch.</td><td>Member 3</td><td>6 tasks at n ≥ 4, all 0.2 ≤ fraction ≤ 0.8</td></tr>
      <tr><td>26 Nov</td><td>Integrate the three parts and appendices into one PDF; each member cross-reviews one other part against its source doc.</td><td>All</td><td>No number without a source path</td></tr>
      <tr><td>28–30 Nov</td><td>Freeze claims to numbers in <span class="mono">docs/</span>; rehearse the 10-minute talk twice; submit the report and supporting docs.</td><td>All</td><td>Timer + final PDF</td></tr>
      <tr><td>1–2 Dec</td><td>Buffer only: ledger updates and slide fixes. No new experiments, no new prompt variants.</td><td>Member 3</td><td>Submission freeze</td></tr>
    </tbody>
  </table>
  <p><strong>What not to do next.</strong> Do not run another prompt rewrite — four have landed inside
  the ±0.03 flip band and none separated. Do not submit another adapter — nine scored runs top out at
  0.15, below base's 0.17. Do not run GRPO on the practice set — two thirds of its groups are all-zero
  by measurement. And do not treat a local 10-task read as a gate; it has never ranked the arms.</p>
</section>
"""


def wc(chunk: str) -> int:
    import re

    return len(re.sub(r"<[^>]+>", " ", chunk).split())


W1, W2, W3 = wc(part1), wc(part2), wc(part3)
print("whole-project part words:", W1, W2, W3)

division = f"""
<section class="part">
  <div class="kicker">Group administration</div>
  <h1>Division of labour: nine project tasks, three each</h1>
  <p class="lede">The whole project is split by task, not by page count: nine concrete tasks in three
  work packages, three per member, each budgeted at 3 h 20 min. Every member therefore contributes
  exactly 10 hours of report work and 33.3% of the credit, and every task has one owner, one artifact
  and one acceptance check. Word counts are within 3% of the mean.</p>

  <table class="division">
    <caption>Work packages and hand-off contract</caption>
    <thead>
      <tr><th style="width:12%">Member</th><th style="width:20%">Work package</th><th>Tasks and deliverables</th><th style="width:7%">Words</th><th style="width:7%">Hours</th><th style="width:7%">Share</th></tr>
    </thead>
    <tbody>
      <tr>
        <td>Member 1<br/><span class="small">name: ______</span></td>
        <td>WP1 · Corpus, SFT data, adapter</td>
        <td><b>T1–T3:</b> §1.1–1.5; Figure 1; Appendix A; sources <span class="mono">training_plan.md</span>, <span class="mono">export_sft.py</span>, <span class="mono">train_lora_sft.py</span></td>
        <td class="num">{W1:,}</td><td class="num">10</td><td class="num">33.3%</td>
      </tr>
      <tr>
        <td>Member 2<br/><span class="small">name: ______</span></td>
        <td>WP2 · Serving, tuning, score ledger</td>
        <td><b>T4–T6:</b> §2.1–2.4; Figure 2; Appendix B; sources <span class="mono">leaderboard_submission.md</span>, <span class="mono">score_history.md</span>, <span class="mono">iteration_log.md</span></td>
        <td class="num">{W2:,}</td><td class="num">10</td><td class="num">33.3%</td>
      </tr>
      <tr>
        <td>Member 3<br/><span class="small">name: ______</span></td>
        <td>WP3 · Reward, GRPO, real system</td>
        <td><b>T7–T9:</b> §3.1–3.6; Figures 3–4; Appendix C; sources <span class="mono">rl_reward_audit.md</span>, <span class="mono">rl_grpo_results.md</span>, <span class="mono">collect_rollouts.py</span></td>
        <td class="num">{W3:,}</td><td class="num">10</td><td class="num">33.3%</td>
      </tr>
    </tbody>
  </table>

  <h2>Acceptance checks before submission</h2>
  <p>The nine-task table on the next page says what each member owns; these are the commands that prove it is done. A member
  signs off only after their row passes.</p>
  <table>
    <caption>One reproducible check per member</caption>
    <thead><tr><th style="width:11%">Member</th><th>Check</th><th style="width:24%">Pass condition</th></tr></thead>
    <tbody>
      <tr><td>Member 1</td><td>Run <span class="mono">training/freeze_holdout.py --check</span>; re-export the SFT set; run <span class="mono">notebooks/cells/check_adapter.py</span> on the installed adapter.</td><td>Hold-out unchanged; 126/126 or 181 rows valid; verdict REAL.</td></tr>
      <tr><td>Member 2</td><td>Run <span class="mono">tests/test_notebook_import.py</span> after staging; check Cell A's prompt hash and Cell R's arm; read <span class="mono">score_history.md</span> row 19.</td><td>Disk file equals staged blob; hash and arm match; ref recorded.</td></tr>
      <tr><td>Member 3</td><td>Run <span class="mono">training/rl_reward_audit.py --out docs/rl_reward_audit.md</span> and <span class="mono">tests/test_grpo.py</span>; confirm every score in §3 has a platform ref.</td><td>Audit matches Part 3; 10/10 checks; no score without a ref.</td></tr>
    </tbody>
  </table>

  <div class="sig">
    <div>Member 1 signature / date</div>
    <div>Member 2 signature / date</div>
    <div>Member 3 signature / date</div>
  </div>
  <h2 style="break-before:page">The nine tasks</h2>
  <p>Each task is self-contained, has one owner, and ends in an artifact a teammate can check. The
  hours are equal by construction: three tasks × 3 h 20 min = 10 hours per member.</p>
  <table>
    <caption>Whole-project task allocation: every row is 3 h 20 min, so three rows per member total 10 hours</caption>
    <thead><tr><th style="width:6%">Task</th><th style="width:10%">Owner</th><th>Project task</th><th style="width:25%">Artifact</th><th style="width:24%">Done when</th></tr></thead>
    <tbody>
      <tr><td>T1</td><td>Member 1</td><td>Build the 129-task corpus inventory and freeze the stratified 24-task hold-out; wire the guard into every exporter.</td><td>§1.2; <span class="mono">holdout_tasks.json</span>; <span class="mono">freeze_holdout.py</span></td><td>Hold-out is repo-mixed and no exporter can sample it.</td></tr>
      <tr><td>T2</td><td>Member 1</td><td>Capture the prompt from a trace and export replay-verified SFT rows; expand 126 → 181 rows without touching the hold-out.</td><td>§1.3; Figure 1; <span class="mono">export_sft.py</span>; <span class="mono">sft_train.jsonl</span></td><td>126/126 replay checks; 102+24 split; 181 current rows.</td></tr>
      <tr><td>T3</td><td>Member 1</td><td>Train and QA the LoRA adapter; measure the KV-cache cost and decide whether it ships.</td><td>§1.4; Appendix A; <span class="mono">train_lora_sft.py</span>; <span class="mono">check_adapter.py</span></td><td>Adapter REAL; KV 46,352 → 37,552; hidden read recorded.</td></tr>
      <tr><td>T4</td><td>Member 2</td><td>Maintain the serving notebook and six-file bundle; pin every prompt, config and adapter byte in-session.</td><td>§2.1; <span class="mono">notebooks/gemma-4-developer-agent-khang-duong-adapter.ipynb</span>; <span class="mono">submission/</span></td><td>Cell A hash matches; Cell R arm matches; packaging &lt; 3 GiB.</td></tr>
      <tr><td>T5</td><td>Member 2</td><td>Run the prompt, budget and adapter experiments; record each change and its pre-registered band.</td><td>§2.2; <span class="mono">prompts/system.md</span>; <span class="mono">eval_config.yaml</span></td><td>Every submission's changes are named and pre-registered.</td></tr>
      <tr><td>T6</td><td>Member 2</td><td>Maintain the 19-row ledger, plot the score history, and separate signal (0.09) from noise (±0.03).</td><td>§2.3; Figure 2; Appendix B; <span class="mono">score_history.md</span></td><td>Every score has a ref; no local read gates a submission.</td></tr>
      <tr><td>T7</td><td>Member 3</td><td>Audit the reward: per-task p, Wilson intervals, G=1/2/8/16 curves, dense coverage and hygiene.</td><td>§3.1; Figure 3; <span class="mono">rl_reward_audit.py</span></td><td>{N['episodes']} episodes, {N['traces']} traces, all Part 3 numbers match.</td></tr>
      <tr><td>T8</td><td>Member 3</td><td>Implement GRPO and the mini-SWE MDP; run the G, start, reward-shape and zero-variance ablations.</td><td>§3.2; Figure 4; <span class="mono">grpo.py</span>; <span class="mono">tests/test_grpo.py</span></td><td>10/10 checks; G=1 and zero-variance rows exactly 0.0.</td></tr>
      <tr><td>T9</td><td>Member 3</td><td>Collect two real-harness batches and turn the flat groups into the whole-project next-step plan.</td><td>§3.3–3.6; Appendix C; <span class="mono">collect_rollouts.py</span></td><td>2 × 20 rollouts, 0 missing log-probs, 5/5 groups flat.</td></tr>
    </tbody>
  </table>

  <div class="two-col">
    <div class="card"><h4>Shared work (outside the split)</h4><p>The executive summary is drafted jointly
    (one paragraph each), the final edit is one shared pass, each member reviews one other member's part
    against its source document, and the ten-minute talk (<span class="mono">docs/rl_talk.md</span>) is
    rehearsed together. That review is the acceptance check: a number that cannot be traced to a file is
    a defect.</p></div>
    <div class="card"><h4>Hand-off dates</h4><p>Draft parts to the shared folder by <b>26 Nov, 18:00</b>.
    Integration and cross-review on <b>27 Nov</b>. Final PDF and supporting documents submitted
    <b>30 Nov</b>. Buffer <b>1–2 Dec</b> for ledger and slide fixes only.</p></div>
  </div>

</section>
"""
