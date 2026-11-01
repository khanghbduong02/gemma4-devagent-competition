# Run on Kaggle right BEFORE the eval cell ("## 5. Run Phase 1 ..."), only when a
# results/ folder from an earlier run exists in this same session.
# The eval cell always writes to /kaggle/working/results, so this keeps the
# previous traces for comparison. On a fresh session there is nothing to move.
import shutil
from pathlib import Path

OLD = Path("/kaggle/working/results")
ITER = "trained-v27"  # previous adapter run whose outputs are archived here

if OLD.exists():
    dest = Path(f"/kaggle/working/results_{ITER}")
    if dest.exists():
        shutil.rmtree(dest)
    shutil.move(str(OLD), str(dest))
    print("Moved previous results to", dest)
else:
    print("No previous results/ folder; nothing to move.")
