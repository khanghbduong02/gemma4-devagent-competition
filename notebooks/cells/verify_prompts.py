# Run on Kaggle BEFORE the eval cell. Costs no GPU quota.
# Confirms /kaggle/working/submission has the iteration-1 prompts.
# If either assert fails, the working copy is stale: see "Kaggle steps" below.
from pathlib import Path

AGENT_DIR = Path("/kaggle/working/submission")

system_txt = (AGENT_DIR / "prompts" / "system.md").read_text()
analyzer_txt = (AGENT_DIR / "prompts" / "analyzer.md").read_text()

assert "## Budget discipline" in system_txt, "system.md is the OLD version"
assert "Use at most 6 tool calls" in analyzer_txt, "analyzer.md is the OLD version"

print("OK: iteration-1 prompts are in place")
print("system.md   :", len(system_txt), "chars")
print("analyzer.md :", len(analyzer_txt), "chars")