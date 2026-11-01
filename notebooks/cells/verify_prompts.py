# Run on Kaggle right after the cell that copies the Dataset into /kaggle/working/submission.
# Confirms the working copy is the expected adapter bundle and prints harness versions.
# If an assert fails, the mounted Dataset version is stale or incomplete.
#
# The agent configs use the harness's non-standard `!include` tag. Plain
# yaml.safe_load has no constructor for it ("could not determine a constructor
# for the tag '!include'"), so this cell resolves includes itself.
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

assert "## Hard rules (read first)" in system_flat, "system.md is the OLD version"
assert "## Pace" in system_flat and "{problem_description}" in system_flat, "system.md is not the iteration-6+ version"
assert "mandatory input parameters" in system_flat, "system.md lacks the malformed-call rule"
assert "Never send the same tool call twice" in system_flat, "system.md lacks the loop-breaker rule"
assert "Never submit an empty patch" in system_flat, "system.md lacks the empty-patch rule"
assert "Never rewrite or regenerate a tracked file" in system_flat, "system.md lacks the no-rewrite rule"
assert "20 tool calls" in system_flat, "system.md pace is not calibrated to the real call budget"
assert "budget_warning" in system_flat, "system.md does not name the harness budget_warning field"
# v28: the pace block is now the measured one - 15.6 s per call, ~16 calls in
# the clock, first edit inside call 3 and submit by call 12. It also drops the
# repo_navigation skill: the 2026-10-30 run called run_skill_script 0 times in
# 10 tasks (tool mix was run_command/read_file/edit_file/write_file only).
assert "call 3: decide" in system_flat, "system.md lacks the edit-inside-call-3 milestone"
assert "by call 12" in system_flat, "system.md lacks the submit-by-call-12 milestone"
assert "15.6 s" not in system_flat, "system.md still quotes the retracted 15.6 s per-call average"
# v29: the pace block prices the clock the way the 2026-11-01 traces do - a
# normal call is 2-5 s and one long thought block is what ends a task. The pin
# moved from the 15.6 s average to the 136 s burst that motivated the thinking
# budget cut pinned below.
assert "2-5 seconds" in system_flat, "system.md pace lacks the ordinary per-call cost"
assert "136 seconds" in system_flat, "system.md pace lacks the measured burst cost"
assert "no heredocs" in system_flat, "system.md lacks the no-heredoc rule"
assert "run_skill_script" not in system_flat, "system.md still tells the agent to call the unused skill"
# Iteration 8: the failures were decisions at the edit step, so the assertions now
# pin the rules that fix them (test-file edits, import deletion, wrong target,
# docs_src examples) and the read cap that keeps calls cheap.
assert "Never edit test files or runner configuration" in system_flat, "system.md lacks the test-file rule"
assert "Never delete imports or definitions" in system_flat, "system.md lacks the defer-not-delete rule"
assert "Fix the object that owns the wrong behavior" in system_flat, "system.md lacks the fix-the-named-object rule"
assert "Docs tasks edit the example, not the prose" in system_flat, "system.md lacks the docs_src rule"
assert "third consecutive read-only call" in system_flat, "system.md lacks the read-cap rule"
# Iteration 9: the pace block moves above the rules (salience) and the two
# near-miss killers get a mechanical check (grep before deleting an import,
# smoke-test the import after editing).
assert "Pace: spend the clock like this" in system_flat, "system.md pace block is not at the top"
assert "import smoke test" in system_flat, "system.md lacks the import smoke test"
assert "count its uses" in system_flat, "system.md rule 13 lacks the grep-the-name check"
assert "define the method" in system_flat, "system.md rule 14 lacks the inherited-method recipe"
assert "sed -n 'X,Yp'" in system_flat, "system.md lacks the truncated-read anchor rule"
assert "[analyzer v5]" in analyzer_flat, "analyzer.md is not the v5 version"
assert "{problem_description}" in analyzer_flat

sampling = load_yaml("configs/sampling.yaml")
assert sampling["max_output_tokens"] == 8192, "sampling.yaml is the OLD version"
assert sampling["thinking_config"]["include_thoughts"] is True, "thinking must stay ON (iter 5 loops)"
# v29: 4096 let one call spend 136 s of a 270 s clock (2026-11-01 traces).
# 1536 keeps every thought block the two resolved tasks used (max 1276).
assert sampling["thinking_config"]["thinking_budget"] == 1536, (
    f"thinking budget is not the pinned 1536: {sampling['thinking_config']} - a "
    "stale dataset version still reasons 4096 tokens and burns half the clock"
)

ev = load_yaml("eval_config.yaml")["evaluation"]
# (cap + 60 s setup/verify) * 120 tasks must stay well under the 12 h limit.
# Iteration 9: 4 -> 4.5 min, worst case (270 + 60) * 120 / 3600 = 11.0 h. Exact
# equality, not <=, so a stale mounted dataset (cap 4) fails loudly here instead
# of quietly running a shorter clock than the iteration was calibrated for.
assert ev["max_time_minutes"] == 4.5, f"per-task cap is not the pinned 4.5-minute value: {ev}"
# Iteration 10: the harness injects `budget_warning` only while the cap is
# >= 20 (HARNESS_README 6), and the warning is useful only while there are
# calls left to spend, so pin the window instead of just an upper bound.
assert 20 <= ev["max_tool_calls"] <= 24, (
    f"tool-call cap must keep budget_warning alive (>=20) and stay reachable: {ev}"
)
assert ev["max_tool_calls"] <= ev["max_turns"] <= 26, (
    f"turns must not cut a task short before the call cap: {ev}"
)

root_cfg = load_yaml("agent.yaml")
assert root_cfg["instruction"].lstrip().startswith("You are an autonomous software engineering agent"), (
    "agent.yaml instruction did not resolve to prompts/system.md"
)
assert root_cfg["generate_content_config"] == sampling, "agent.yaml sampling include did not resolve"
# Iteration 7 removed the code_analyzer AgentTool: 0/10 traces called it in
# iterations 5 and 6 while it cost schema tokens on every request.
delegates = [t["agent_tool"]["config_path"] for t in root_cfg["tools"] if isinstance(t, dict)]
assert delegates == [], f"iteration 7 ships no sub-agent; found {delegates}"

analyzer_cfg = load_yaml("sub_agents/code_analyzer.yaml")
assert "run_command" in analyzer_cfg["tools"], "analyzer needs run_command for grep"
assert "search_similar_code" not in analyzer_cfg["tools"], "analyzer must not have search_similar_code"
assert "[analyzer v5]" in analyzer_cfg["instruction"], "analyzer instruction did not resolve to prompts/analyzer.md"
assert analyzer_cfg["generate_content_config"] == sampling, "analyzer sampling include did not resolve"

print("OK: adapter prompts and configs are in place, all !include tags resolved")
print("sampling:", sampling)
print("eval_config:", ev)

# Harness versions the public notebooks reference: swegemma 0.2.7, adk_submission 0.2.11, google-adk 1.36.1
for pkg in ("swegemma", "adk_submission", "google-adk", "vllm"):
    try:
        print(f"  {pkg:<16} {metadata.version(pkg)}")
    except metadata.PackageNotFoundError:
        print(f"  {pkg:<16} not installed in this session")
