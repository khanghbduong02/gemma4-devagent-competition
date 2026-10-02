# Run on Kaggle right after the cell that copies the Dataset into /kaggle/working/submission.
# Confirms the working copy is the current iteration and prints harness versions.
# If an assert fails, the mounted Dataset version is stale or incomplete.
from importlib import metadata
from pathlib import Path

import yaml

AGENT_DIR = Path("/kaggle/working/submission")


def flat(path):
    return " ".join((AGENT_DIR / path).read_text().split())


system_flat = flat("prompts/system.md")
analyzer_flat = flat("prompts/analyzer.md")

assert "## Hard rules (read first)" in system_flat, "system.md is the OLD version"
assert "## Pace" in system_flat and "{problem_description}" in system_flat, "system.md is not the iteration-5 version"
assert "mandatory input parameters" in system_flat, "system.md lacks the malformed-call rule"
assert "[analyzer v5]" in analyzer_flat, "analyzer.md is not the v5 version"
assert "{problem_description}" in analyzer_flat

sampling = yaml.safe_load((AGENT_DIR / "configs/sampling.yaml").read_text())
assert sampling["max_output_tokens"] == 8192, "sampling.yaml is the OLD version"
assert sampling["thinking_config"]["include_thoughts"] is False, "thinking must be OFF in iteration 5"

ev = yaml.safe_load((AGENT_DIR / "eval_config.yaml").read_text())["evaluation"]
assert ev["max_time_minutes"] <= 6, f"per-task time cap too high for a 12h run: {ev}"

analyzer_cfg = yaml.safe_load((AGENT_DIR / "sub_agents/code_analyzer.yaml").read_text())
assert "run_command" in analyzer_cfg["tools"], "analyzer needs run_command for grep"
assert "search_similar_code" not in analyzer_cfg["tools"], "analyzer must not have search_similar_code"

print("OK: iteration-5 prompts and configs are in place")
print("eval_config:", ev)

# Harness versions the public notebooks reference: swegemma 0.2.7, adk_submission 0.2.11, google-adk 1.36.1
for pkg in ("swegemma", "adk_submission", "google-adk", "vllm"):
    try:
        print(f"  {pkg:<16} {metadata.version(pkg)}")
    except metadata.PackageNotFoundError:
        print(f"  {pkg:<16} not installed in this session")