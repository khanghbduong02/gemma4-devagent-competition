# Run on Kaggle right after the cell that copies the Dataset into /kaggle/working/submission.
# Confirms the working copy has the current prompts. Costs no GPU quota.
# If an assert fails, the mounted Dataset version is stale or incomplete.
from pathlib import Path

AGENT_DIR = Path("/kaggle/working/submission")

system_txt = (AGENT_DIR / "prompts" / "system.md").read_text()
analyzer_txt = (AGENT_DIR / "prompts" / "analyzer.md").read_text()

# Collapse whitespace so line wraps in the markdown don't break the match.
system_flat = " ".join(system_txt.split())
analyzer_flat = " ".join(analyzer_txt.split())

assert "## Hard rules (read first)" in system_flat, "system.md is the OLD version"
assert "## Budget discipline" in system_flat, "system.md is incomplete"
assert "mandatory input parameters" in system_flat, "system.md lacks the malformed-call rule"
assert "Use at most 6 tool calls" in analyzer_flat, "analyzer.md is the OLD version"
assert "[analyzer v4]" in analyzer_flat, "analyzer.md is not the v4 version"

import yaml
sampling = yaml.safe_load((AGENT_DIR / "configs" / "sampling.yaml").read_text())
assert sampling["max_output_tokens"] == 8192, "sampling.yaml is the OLD version"

print("OK: iteration-4 prompts and sampling config are in place")
print("system.md   :", len(system_txt), "chars")
print("analyzer.md :", len(analyzer_txt), "chars")