# Run on Kaggle right after the cell that copies the Dataset into /kaggle/working/submission.
# Confirms the working copy is the current iteration and prints harness versions.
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
assert "## Pace" in system_flat and "{problem_description}" in system_flat, "system.md is not the iteration-6 version"
assert "mandatory input parameters" in system_flat, "system.md lacks the malformed-call rule"
assert "Never send the same tool call twice" in system_flat, "system.md lacks the loop-breaker rule"
assert "Never submit an empty patch" in system_flat, "system.md lacks the empty-patch rule"
assert "[analyzer v5]" in analyzer_flat, "analyzer.md is not the v5 version"
assert "{problem_description}" in analyzer_flat

sampling = load_yaml("configs/sampling.yaml")
assert sampling["max_output_tokens"] == 8192, "sampling.yaml is the OLD version"
assert sampling["thinking_config"]["include_thoughts"] is True, "thinking must be ON in iteration 6"

ev = load_yaml("eval_config.yaml")["evaluation"]
# (cap + 60 s setup/verify) * 120 tasks must stay well under the 12 h limit
assert ev["max_time_minutes"] <= 4, f"per-task time cap too high for a 12h run: {ev}"

root_cfg = load_yaml("agent.yaml")
assert root_cfg["instruction"].lstrip().startswith("You are an autonomous software engineering agent"), (
    "agent.yaml instruction did not resolve to prompts/system.md"
)
assert root_cfg["generate_content_config"] == sampling, "agent.yaml sampling include did not resolve"
delegates = [t["agent_tool"]["config_path"] for t in root_cfg["tools"] if isinstance(t, dict)]
assert delegates == ["sub_agents/code_analyzer.yaml"], f"unexpected delegations: {delegates}"

analyzer_cfg = load_yaml("sub_agents/code_analyzer.yaml")
assert "run_command" in analyzer_cfg["tools"], "analyzer needs run_command for grep"
assert "search_similar_code" not in analyzer_cfg["tools"], "analyzer must not have search_similar_code"
assert "[analyzer v5]" in analyzer_cfg["instruction"], "analyzer instruction did not resolve to prompts/analyzer.md"
assert analyzer_cfg["generate_content_config"] == sampling, "analyzer sampling include did not resolve"

print("OK: iteration-6 prompts and configs are in place, all !include tags resolved")
print("sampling:", sampling)
print("eval_config:", ev)

# Harness versions the public notebooks reference: swegemma 0.2.7, adk_submission 0.2.11, google-adk 1.36.1
for pkg in ("swegemma", "adk_submission", "google-adk", "vllm"):
    try:
        print(f"  {pkg:<16} {metadata.version(pkg)}")
    except metadata.PackageNotFoundError:
        print(f"  {pkg:<16} not installed in this session")