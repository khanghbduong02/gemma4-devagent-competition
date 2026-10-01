# Free check: no vLLM, no agent run. Needs the notebook's `tasks` and `DATA_DIR`
# (run cells [2], [4], [6] first; a CPU-only session is enough).
# Question it answers: are the "collection error / 196 errors" failures caused by
# test dependencies missing from the wheel data, i.e. unfixable by the agent?
import re
from collections import Counter
from pathlib import Path

WHEELS = [Path(DATA_DIR) / "wheels",  # noqa: F821
          Path("/kaggle/input/datasets/metric/gemma-4-developer-agent-wheelhouse")]
NEEDLES = ["inline_snapshot", "httpbin", "pytest_httpbin", "pygments"]


def norm(s):
    return re.sub(r"[-_.]+", "_", s.lower())


print("== Are these packages in the wheel data? ==")
for root in WHEELS:
    files = [p.name for p in root.rglob("*") if p.is_file()] if root.exists() else []
    print(f"\n{root}  ({len(files)} files)")
    for n in NEEDLES:
        hits = [f for f in files if norm(n) in norm(f)]
        print(f"  {n:<16} {'FOUND ' + hits[0] if hits else 'NOT FOUND'}")

print("\n== How many tasks' hidden tests import them? ==")
by_repo = Counter(t.repo for t in tasks)  # noqa: F821
print("tasks per repo:", dict(by_repo), "| total:", len(tasks))  # noqa: F821
for n in NEEDLES[:2]:
    c = Counter(t.repo for t in tasks if n in (getattr(t, "test_patch", "") or ""))  # noqa: F821
    print(f"  test_patch mentions {n}: {dict(c) or 'none'}")