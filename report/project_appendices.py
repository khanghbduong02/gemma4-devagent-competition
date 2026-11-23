appendix_a = f"""
<section class="appendix">
  <div class="kicker">Appendix A · Member 1 · Tasks T1–T3</div>
  <h2>Data and SFT record: corpus, exports, adapter</h2>
  <p>Every number in Part 1 is traceable to <span class="mono">docs/training_plan.md</span> or to a
  generator in <span class="mono">training/</span>. The tables below record the dataset shape, the two
  representative training runs, and the deployment cost that decided the adapter could ship but did not
  win.</p>

  <table>
    <caption>SFT corpora in the repository</caption>
    <thead><tr><th>Dataset</th><th class="num">Train rows</th><th class="num">Hold-out</th><th>Notes</th></tr></thead>
    <tbody>
      <tr><td>First replay export</td><td class="num">102</td><td class="num">24</td><td>126 total; reverse-apply 126/126; 3 patches &gt; 40k skipped</td></tr>
      <tr><td>Current set (<span class="mono">iter15-sft-v5+prefix21</span>)</td><td class="num">181</td><td class="num">24</td><td>105 gold-patch rows + 76 verified trajectory prefixes</td></tr>
      <tr><td>loop-v1 experiment</td><td class="num">525</td><td class="num">24</td><td>105 tasks; 264 steps; failed at 1/10 vs base 3/10</td></tr>
    </tbody>
  </table>

  <table>
    <caption>Representative full training runs</caption>
    <thead><tr><th>Run</th><th class="num">Rows</th><th class="num">Steps</th><th class="num">Loss</th><th>Adapter written</th></tr></thead>
    <tbody>
      <tr><td>First rank-16 full run</td><td class="num">100</td><td class="num">13</td><td class="num">1.682 → 0.778</td><td>509.4 MiB, rank-16</td></tr>
      <tr><td>Latest rank-8 q/v run</td><td class="num">181</td><td class="num">24</td><td class="num">3.1516 → 0.9302</td><td>110 tensors, 43,859,880 B, sha <span class="mono">427eefe5…</span></td></tr>
    </tbody>
  </table>

  <table>
    <caption>Deployment cost measured on the competition L4 (Gate 1)</caption>
    <thead><tr><th>Run</th><th class="num">KV cache</th><th class="num">Served max_model_len</th><th>Verdict</th></tr></thead>
    <tbody>
      <tr><td>Base bundle, no adapter</td><td class="num">46,352</td><td class="num">32,768</td><td>Reference.</td></tr>
      <tr><td>Sample adapter mounted</td><td class="num">37,552</td><td class="num">32,768</td><td>−19%, still above the 10–30k prompt ceiling; cost proven, behaviour not.</td></tr>
    </tbody>
  </table>

  <p><strong>QA gate.</strong> <span class="mono">notebooks/cells/check_adapter.py</span> reads every
  <span class="mono">lora_B</span> value and prints <span class="mono">REAL</span>,
  <span class="mono">NO-OP</span>, <span class="mono">PARTIAL</span>, <span class="mono">DIVERGED</span>
  or <span class="mono">SUSPECT</span> per tower. The installed adapter is 110/110 non-zero language
  tensors; the vision tower is expected to be zero because the corpus is text-only. Dtype alone is not
  evidence: peft initialises every <span class="mono">lora_B</span> to zero in the same F32 storage.</p>

  <p class="note">Reproduce: <span class="mono">D:/anaconda3/python.exe training/freeze_holdout.py --check</span>;
  <span class="mono">D:/anaconda3/python.exe training/export_sft.py</span>;
  <span class="mono">D:/anaconda3/python.exe notebooks/cells/check_adapter.py</span>. The full data and
  training record is bundled in <span class="mono">supporting_docs.pdf</span>.</p>
</section>
"""

appendix_b = f"""
<section class="appendix">
  <div class="kicker">Appendix B · Member 2 · Tasks T4–T6</div>
  <h2>Submission ledger and bundle record</h2>
  <p>All nineteen rows of <span class="mono">docs/score_history.md</span>, with the platform ref and the
  change that distinguishes each submission. A score is only entered here with its ref; a bundle is only
  submitted with its Kaggle version number checked against this table.</p>

  <table>
    <caption>The scored record, 2026-10-10 to 2026-11-22</caption>
    <thead><tr><th class="num">#</th><th>Ref</th><th>Artifact / change</th><th class="num">Score</th></tr></thead>
    <tbody>
      <tr><td class="num">1</td><td class="mono">57035315</td><td>pruned 820-tensor rank-16, 20 calls, 16,716 B</td><td class="num">0.10</td></tr>
      <tr><td class="num">2</td><td class="mono">57125085</td><td>first trained 220-tensor rank-8</td><td class="num">0.13</td></tr>
      <tr><td class="num">3</td><td class="mono">57328955</td><td>v19 retrained rank-8</td><td class="num">0.12</td></tr>
      <tr><td class="num">4</td><td class="mono">57615865</td><td><span class="mono">676cb68b</span> retrained rank-8</td><td class="num">0.10</td></tr>
      <tr><td class="num">5</td><td class="mono">57730842</td><td>v27, skill directory removed, prompt reworded</td><td class="num">0.12</td></tr>
      <tr><td class="num">6</td><td class="mono">57898202</td><td>v29, thinking 1536, 20 calls, adapter on</td><td class="num"><b>0.08</b></td></tr>
      <tr><td class="num">7</td><td class="mono">57962857</td><td>v30, base arm, 28 calls, 8,444 B</td><td class="num"><b>0.17</b></td></tr>
      <tr><td class="num">8</td><td class="mono">58005205</td><td>v31, base arm, two rules</td><td class="num">0.13</td></tr>
      <tr><td class="num">9</td><td class="mono">58144755</td><td>v31 + adapter, first adapter at the v30 budget</td><td class="num"><b>0.15</b></td></tr>
      <tr><td class="num">10</td><td class="mono">58195183</td><td>adapter + 8,444 B, the losing cell</td><td class="num">0.13</td></tr>
      <tr><td class="num">11</td><td class="mono">58252437</td><td>v32, max output 8192 → 6144</td><td class="num"><b>0.15</b></td></tr>
      <tr><td class="num">12</td><td class="mono">58296977</td><td>v33, pacing + prefix-cache probe</td><td class="num">0.12</td></tr>
      <tr><td class="num">13</td><td class="mono">58329438</td><td>v36 loop-soft prompt, base arm</td><td class="num"><b>0.15</b></td></tr>
      <tr><td class="num">14</td><td class="mono">58377466</td><td>v37, 9,837 B, base arm, local 3/10</td><td class="num"><b>0.15</b></td></tr>
      <tr><td class="num">15</td><td class="mono">58417309</td><td>v30 resubmitted byte-identically — stability check</td><td class="num"><b>0.17</b></td></tr>
      <tr><td class="num">16</td><td class="mono">58493270</td><td>v39 loop-v2 adapter, 34 calls, local 4/10</td><td class="num">0.13</td></tr>
      <tr><td class="num">17</td><td class="mono">58576648</td><td>v40, 8,460 B with 34-call cap</td><td class="num">0.12</td></tr>
      <tr><td class="num">18</td><td class="mono">58648772</td><td>v41, 8,444 B <span class="mono">9d6032f9</span>, temperature 0.4</td><td class="num"><b>0.17</b></td></tr>
      <tr><td class="num">19</td><td class="mono">58729477</td><td>v42, 6,816 B <span class="mono">7aa9d164</span>, base arm — <b>PENDING</b></td><td class="num">—</td></tr>
    </tbody>
  </table>

  <table>
    <caption>The two bundles that define the project's ceiling</caption>
    <thead><tr><th>Knob</th><th>v30 (row 7)</th><th>v42 (row 19)</th></tr></thead>
    <tbody>
      <tr><td>Adapter</td><td>none</td><td>none</td></tr>
      <tr><td>Prompt</td><td>8,444 B <span class="mono">9d6032f9</span></td><td>6,816 B <span class="mono">7aa9d164</span></td></tr>
      <tr><td>Budget</td><td>28 calls / 5.5 min / 80 turns / 240 s</td><td>same</td></tr>
      <tr><td>Thinking / output</td><td>4096 / 6144</td><td>same</td></tr>
      <tr><td>Sampler</td><td>temperature 0.4, top_p 0.95</td><td>same</td></tr>
      <tr><td>Score</td><td><b>0.17</b></td><td><b>pending</b></td></tr>
    </tbody>
  </table>

  <p><strong>Reading.</strong> Rows 7, 15 and 18 reach 0.17; row 15 is the same artifact as row 7, so
  the stable ceiling is one bundle, not three ideas. Nine adapter rows (1–6, 9, 10, 16) span 0.08–0.15.
  Row 6 is the thinking control: 1,536 cost 0.04 against the same adapter at 4,096. Row 17 is the budget
  control in the other direction: 34 calls scored 0.12 against 0.17 at 28 calls.</p>

  <p class="note">Reproduce: <span class="mono">.freebuff/tools/kaggle-venv/Scripts/kaggle.exe competitions submissions gemma-4-developer-agent</span>
  and <span class="mono">… submission-limits gemma-4-developer-agent</span>. The full ledger and
  submission history are bundled in <span class="mono">supporting_docs.pdf</span>.</p>
</section>
"""

appendix_c = f"""
<section class="appendix">
  <div class="kicker">Appendix C · Member 3 · Tasks T7–T9</div>
  <h2>Reward audit and GRPO evidence</h2>
  <p>The excerpt below is the per-task record behind Figure 3. Attempts, resolved count, p and the 95%
  Wilson interval are parsed from <span class="mono">docs/rl_reward_audit.md</span> at build time. The
  full table — every task, every batch and the group-size curve — is in the supporting documents.</p>

  <table>
    <caption>Tasks that carry the variance, and tasks that carry none (excerpt)</caption>
    <thead><tr><th>Task</th><th class="num">Attempts</th><th class="num">Resolved</th><th class="num">p</th><th>Wilson 95%</th></tr></thead>
    <tbody>
      {APPX_A_ROWS}
    </tbody>
  </table>

  <p><strong>How to read it.</strong> <span class="mono">rich_4077</span> is effectively solved and
  contributes almost no learning signal; the five 0/12 tasks (and one 0/9) contribute none at all under
  the binary reward. The useful band is the middle: three tasks with p between 0.17 and 0.33, and all three are in
  the frozen hold-out or the practice set. That is the arithmetic behind the report's central claim.</p>

  <table>
    <caption>All ablation runs, as generated by <span class="mono">training/grpo.py --ablation</span></caption>
    <thead><tr><th>Run</th><th class="num">First</th><th class="num">Last</th><th class="num">All-zero</th><th class="num">Mean |grad|</th><th>What it isolates</th></tr></thead>
    <tbody>
      {"".join(f'<tr><td>{esc(r["run"])}</td><td class="num">{r["first"]}</td><td class="num">{r["last"]}</td><td class="num">{esc(r["zero"])}</td><td class="num">{esc(r["grad"])}</td><td>{esc(r["note"])}</td></tr>' for r in GRPO_ROWS)}
    </tbody>
  </table>

  <p><strong>Checks.</strong> <span class="mono">tests/test_grpo.py</span> covers environment
  determinism, the zero-advantage property for all-zero and all-one groups, the clipped-ratio dead zone,
  the warm-start lift, the zero-variance no-op, and the cold-sparse all-zero share. The suite is
  numpy-only, runs in seconds, and reports <b>10/10</b>. A failure in any property invalidates the
  corresponding row above.</p>

  <p><strong>Real-harness collections.</strong> The collector samples k=4 rollouts per task at
  temperature 1.0 and taps per-token log-probabilities. Collection 1: 20 rollouts, 584 completions,
  137,135 log-probs, none missing. Collection 2: 20 rollouts, 581 completions, none missing. Every group
  is flat after the truncated-log artifact is removed. The two collections are the empirical answer W5
  was built to produce.</p>

  <p><strong>Supporting documents.</strong> <span class="mono">report/supporting_docs.pdf</span> contains
  the full text of the eleven source documents: the training plan, leaderboard record, score ledger,
  iteration log, experiments file, reward audit, GRPO results, RL report, RL plan, talk script and team
  plan. The originals in <span class="mono">docs/</span> remain the source of truth.</p>

  <p class="note">Reproduce: <span class="mono">D:/anaconda3/python.exe training/rl_reward_audit.py --out docs/rl_reward_audit.md</span>;
  <span class="mono">D:/anaconda3/python.exe training/grpo.py --ablation --out docs/rl_grpo_results.md</span>;
  <span class="mono">D:/anaconda3/python.exe tests/test_grpo.py</span>. All three are offline; no GPU is
  used. The collector runs in the scored notebook as Cell K and requires the competition L4.</p>
</section>
"""
