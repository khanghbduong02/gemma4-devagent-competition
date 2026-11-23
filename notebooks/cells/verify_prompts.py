# Run on Kaggle right after the cell that copies the Dataset into /kaggle/working/submission.
# Confirms the working copy is the expected adapter bundle and prints harness versions.
# If an assert fails, the mounted Dataset version is stale or incomplete.
#
# The agent configs use the harness's non-standard `!include` tag. Plain
# yaml.safe_load has no constructor for it ("could not determine a constructor
# for the tag '!include'"), so this cell resolves includes itself.
import hashlib
import json
import os
from importlib import metadata
from pathlib import Path

import yaml

AGENT_DIR = Path(os.environ.get("AGENT_DIR", "/kaggle/working/submission"))


class IncludeLoader(yaml.SafeLoader):
    """safe_load semantics plus `!include`, resolved relative to the including file."""

    def __init__(self, stream):
        self._base = Path(getattr(stream, "name", ".")).resolve().parent
        super().__init__(stream)


def _include(loader, node):
    target = (loader._base / loader.construct_scalar(node)).resolve()
    if target.suffix in (".yaml", ".yml"):
        with target.open(encoding="utf-8") as handle:
            return yaml.load(handle, Loader=IncludeLoader)
    return target.read_text(encoding="utf-8")


IncludeLoader.add_constructor("!include", _include)


def load_yaml(path):
    """Parse a config with the same `!include` semantics the harness uses."""
    with (AGENT_DIR / path).open(encoding="utf-8") as handle:
        return yaml.load(handle, Loader=IncludeLoader)


def flat(path):
    return " ".join((AGENT_DIR / path).read_text(encoding="utf-8").split())


print("AGENT_DIR:", AGENT_DIR)


system_flat = flat("prompts/system.md")
analyzer_flat = flat("prompts/analyzer.md")

# The pins below are the reason a stale mount fails loudly instead of quietly
# serving the last bundle. They move with an intentional prompt edit - never
# away: a bundle that lost a rule that a failed run paid for is the bug.
assert "## Hard limits" in system_flat, "system.md is the OLD version"
assert "## Pace: spend the clock like this" in system_flat, (
    "system.md pace block is not at the top"
)
assert "{problem_description}" in system_flat, "system.md lost the repeated issue"
assert "mandatory input parameters" in system_flat, "system.md lacks the malformed-call rule"
assert "means your call lost an argument" in system_flat, (
    "system.md rule 8 no longer says a malformed call lost an argument"
)
assert "never more than once" in system_flat, (
    "system.md rule 8 has no single-retry limit"
)
assert "drop that edit and make a different one" in system_flat, (
    "system.md rule 7 has no escape from a repeatedly failing anchor"
)
# v30: the budget in the prompt must equal the budget in eval_config.yaml - a
# bundle whose prompt still says 20 calls paces to 20 calls while the clock runs
# to 28, which is exactly the mismatch that produced the v29 empties.
assert "28 tool calls" in system_flat, "system.md pace is not calibrated to the real call budget"
system_bytes = (AGENT_DIR / "prompts/system.md").read_bytes()
print(
    f"system.md: {len(system_bytes)} B sha256 "
    f"{hashlib.sha256(system_bytes).hexdigest()[:16]} - a stale mount prints an older size here"
)
assert "28 tool calls" in system_flat and "20 tool calls" not in system_flat, (
    "system.md still carries the retired 20-call budget"
)
# v40: a stale dataset pin is the one failure that scores the wrong bundle
# without an error anywhere - the run completes, the patch is graded, and the
# score belongs to the previous prompt. Pin the bytes so a stale mount stops
# the session before vLLM starts (a notebook error costs no submission quota).
assert system_bytes.startswith(b"You are an autonomous software engineering agent"), (
    "system.md does not start with the harness instruction - wrong file"
)
# v43: the 8,444-byte v30 body is back. The v42 prune (6,816 B) scored 0.13
# (row 19), 2.4 tasks under row 18's 0.17 on the same budget and sampler, so the
# deletion was not free - and this body is still the only text that has ever
# scored above 0.15 (0.17 on rows 7, 15 and 18). One knob moves against row 18:
# the first-edit milestone 4-6 -> 3-4 (locate 1-3 -> 1-2), because the v40/v41
# traces land the first edit at a median of call 10.5 and four tasks ended on the
# clock still reading.
V43_SYSTEM_SHA256 = "6736d4cd99074bf7c3bab5e4c2d2df0d29a0a8c1518a1e8958a10a076132609b"
assert hashlib.sha256(system_bytes).hexdigest() == V43_SYSTEM_SHA256, (
    "the mounted prompts/system.md is not the v43 text: expected sha256 "
    f"{V43_SYSTEM_SHA256[:16]}, got {hashlib.sha256(system_bytes).hexdigest()[:16]} "
    f"({len(system_bytes)} B). The attached gemma4-devagent-submission version is "
    "stale - select the 2026-11-23 version (8,444 B system.md) in the Data panel, "
    "rerun Cell R, then run this cell again."
)
assert "budget_warning" in system_flat, "system.md does not name the harness budget_warning field"
# v33: the warning is not a call-10 signal. The 2026-11-11 traces show the
# field reading "Only 8 tool call(s) remaining (20/28 used)", so a prompt that
# promised it from call 10 taught the agent to wait for a receipt that lands
# with two thirds of the clock spent.
# v40: the prompt is the v30 text - the only one that ever scored 0.17, and it
# did it twice on byte-identical bundles (57962857, 58417309) - with the call cap
# raised 28 -> 34 and the milestones re-timed so the extra six calls are
# reachable. The test-loop prose the 2026-11-12 census bought is gone with it: at
# 28 calls it raised the local pytest rate 0 -> 9 and still scored 0.15 (v37), so
# it was not the lever.
assert "calls 7-16, verify" in system_flat, (
    "system.md pace is not scaled to the 34-call budget"
)
assert "From call 10" in system_flat, (
    "system.md promises the budget_warning earlier than the harness sends it: at "
    "34 calls the field first appears at call 24 (tool_calls >= 20 and remaining "
    "<= 10), and the v33 traces show an agent waiting for a receipt that never came"
)
# v41 pacing: the v30 text verbatim, which is the 0.17/0.15 schedule - first
# edit by call 6, `budget_warning` from call 10, submit by call 22 of 28. The
# 34-call retiming v40 shipped scored 0.12; six extra calls did not buy a task.
assert "calls 1-2, locate" in system_flat, "system.md does not shorten the locate window"
assert "calls 3-4, first edit" in system_flat, "system.md lacks the call-4 first-edit milestone"
assert "by call 22" in system_flat, "system.md lacks the submit-by-call-22 milestone"
assert "136 seconds" in system_flat, "system.md pace lacks the measured burst cost"
assert "15.6 s" not in system_flat, "system.md still quotes the retracted 15.6 s per-call average"
assert "No heredocs and no scratch scripts" in system_flat, "system.md lacks the no-heredoc rule"
assert "reproduction script you leave behind" not in system_flat
assert "anything you create inside `/workspace` lands in the patch" in system_flat, (
    "system.md rule 10 no longer says a scratch file lands in the patch"
)
assert "run_skill_script" not in system_flat, "system.md still tells the agent to call the unused skill"
assert "Never edit test files or runner configuration" in system_flat, "system.md lacks the test-file rule"
assert "Never delete imports or definitions" in system_flat, "system.md lacks the defer-not-delete rule"
assert "count uses outside import lines" in system_flat, "system.md rule 2 lacks the grep-the-name check"
assert "define the fix in that class" in system_flat, "system.md rule 3 lacks the inherited-method recipe"
assert "Fix the object that owns the wrong behavior" in system_flat, "system.md lacks the fix-the-named-object rule"
assert "Docs tasks edit the example, not the prose" in system_flat, "system.md lacks the docs_src rule"
assert "Never read a path you already read" in system_flat, "system.md lacks the read-cap rule"
assert "Smoke-test the import" in system_flat, "system.md lacks the import smoke test"
assert "sed -n 'X,Yp'" in system_flat, "system.md lacks the truncated-read anchor rule"
assert "[analyzer v5]" in analyzer_flat, "analyzer.md is not the v5 version"
assert "{problem_description}" in analyzer_flat

sampling = load_yaml("configs/sampling.yaml")
assert sampling["max_output_tokens"] == 6144, (
    f"max_output_tokens is not the pinned 6144: {sampling['max_output_tokens']} - "
    "8192 is the v30 value that turned a 24,577-token prompt into a 32,769-token "
    "request and lost fastapi_15280 to ContextWindowExceededError, and a stale "
    "dataset version still carries it"
)
assert sampling["temperature"] == 0.4, (
    f"temperature is not the pinned 0.4: {sampling['temperature']} - 0.2 is the value every submission up to v40 shipped"
)
assert sampling["thinking_config"]["include_thoughts"] is True, "thinking must stay ON (iter 5 loops)"
# v30: back to 4096. The 1536 cap was measured on 2026-11-02 and did not pay -
# it cut the largest step from 4136 to 1988 tokens while total agent time rose
# and resolved fell 2/10 -> 1/10; the hidden score fell 0.12 -> 0.08. A public
# in-place cut 4096 -> 1024 cost 0.18 -> 0.15, so this pin guards the direction
# of the change: reasoning budget is bought back, not trimmed.
assert sampling["thinking_config"]["thinking_budget"] == 4096, (
    f"thinking budget is not the pinned 4096: {sampling['thinking_config']} - a "
    "stale dataset version still carries the v29 1536 cap"
)

ev = load_yaml("eval_config.yaml")["evaluation"]
# The 12 h wall: 120 tasks * 5.5 min = 11.0 h of task time, leaving ~1 h for
# model start and packaging. 8 min would be 16 h if every task used it.
assert ev["max_time_minutes"] == 5.5, f"per-task cap is not the pinned 5.5-minute value: {ev}"
assert ev["max_time_minutes"] * 120 / 60 <= 11.0, (
    f"120 tasks at this cap break the 12 h wall: {ev}"
)
# The call cap must expire BEFORE the clock at the public per-call calibration
# (8.68 s on 4x L4; 9.8-10.6 s measured on our v40 traces): 28 * 8.68 = 243 s < 330 s. If this ever inverts, the clock
# kills tasks mid-edit again, which is how 3-5 of every 10 lost their patch.
assert ev["max_tool_calls"] == 28, f"tool-call cap is not the pinned 28: {ev}"
assert ev["max_tool_calls"] * 8.68 < ev["max_time_minutes"] * 60, (
    f"call budget no longer fits the clock: {ev}"
)
assert 20 <= ev["max_tool_calls"], "budget_warning only fires once tool_calls >= 20"
assert ev["max_tool_calls"] <= ev["max_turns"], (
    f"turns must not cut a task short before the call cap: {ev}"
)
assert ev["timeout_seconds"] == 240, f"command timeout is not the pinned 240 s: {ev}"

root_cfg = load_yaml("agent.yaml")
assert root_cfg["instruction"].lstrip().startswith("You are an autonomous software engineering agent"), (
    "agent.yaml instruction did not resolve to prompts/system.md"
)
assert root_cfg["generate_content_config"] == sampling, "agent.yaml sampling include did not resolve"
# The arm is whatever Cell R built, and the two are opposites: `base` deletes
# adapters/ and comments the line out, `adapter` mounts the weights and appends
# `adapter: main_lora`. This cell used to demand the base arm unconditionally and
# killed the first real adapter run at In [3] ("v30 is the base arm", 2026-11-08),
# so each arm now checks its own invariant instead of the other's.
adapters_dir = AGENT_DIR / "adapters"
if adapters_dir.is_dir():
    mounted = sorted(path.name for path in adapters_dir.iterdir() if path.is_dir())
    assert mounted == ["main_lora"], f"adapters/ holds {mounted}, expected exactly ['main_lora']"
    assert root_cfg.get("adapter") == "main_lora", (
        f"the adapter arm mounted {mounted} but agent.yaml serves {root_cfg.get('adapter')!r} - "
        "the harness would serve the base model and the run would be wasted"
    )
    weights = adapters_dir / "main_lora" / "adapter_model.safetensors"
    assert weights.is_file(), f"agent.yaml names an adapter with no weights: {weights}"
    recipe = json.loads(
        (adapters_dir / "main_lora" / "adapter_config.json").read_text(encoding="utf-8")
    )
    targets = recipe["target_modules"]
    targets = {targets} if isinstance(targets, str) else set(targets)
    assert recipe["r"] == 8 and targets == {"q_proj", "v_proj"}, (
        f"adapter recipe is not the trained rank-8 q/v one: r={recipe['r']} targets={sorted(targets)}"
    )
    arm = "adapter"
    print(f"arm: adapter | {weights.stat().st_size:,} B weights | r=8 on q_proj/v_proj")
else:
    assert "adapter" not in root_cfg, (
        f"agent.yaml serves {root_cfg.get('adapter')!r} but no adapters/ is mounted - "
        "base arm and adapter arm disagree"
    )
    arm = "base"
    print("arm: base | no adapters/, no adapter line")
delegates = [t["agent_tool"]["config_path"] for t in root_cfg["tools"] if isinstance(t, dict)]
assert delegates == [], f"iteration 7 ships no sub-agent; found {delegates}"
analyzer_cfg = load_yaml("sub_agents/code_analyzer.yaml")
assert "run_command" in analyzer_cfg["tools"], "analyzer needs run_command for grep"
assert "search_similar_code" not in analyzer_cfg["tools"], "analyzer must not have search_similar_code"
assert "[analyzer v5]" in analyzer_cfg["instruction"], "analyzer instruction did not resolve to prompts/analyzer.md"
assert analyzer_cfg["generate_content_config"] == sampling, "analyzer sampling include did not resolve"

print(f"OK: v43 prompts and configs are in place on the {arm} arm, all !include tags resolved - "
      "v43 is the 8,444-byte v30 text that has scored 0.17 three times (rows 7, 15 and 18), "
      "with the first-edit milestone moved to call 4 (locate 1-2, edit 3-4) and every other "
      "byte unchanged, at 28 calls / 5.5 min / 4096 thinking and no adapter on the shipped arm")
print("sampling:", sampling)
print("eval_config:", ev)

# Harness versions the public notebooks reference: swegemma 0.2.7, adk_submission 0.2.11, google-adk 1.36.1
for pkg in ("swegemma", "adk_submission", "google-adk", "vllm"):
    try:
        print(f"  {pkg:<16} {metadata.version(pkg)}")
    except metadata.PackageNotFoundError:
        print(f"  {pkg:<16} not installed in this session")
