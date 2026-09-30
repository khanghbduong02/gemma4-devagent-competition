# Diagnostic cell. In the Kaggle notebook it REPLACES the last cell (the one that
# starts with `RESULTS_DIR = WORKING_DIR / 'results'`). Run it after the eval cell.
# Reads only files already on disk, so it does not spend quota.
#
# Needs from earlier cells: WORKING_DIR, and `predictions` (list of dicts built
# by the eval cell) for the patch printout.
import glob
import json
import os
from collections import Counter
from pathlib import Path

RESULTS_DIR = str(Path(WORKING_DIR) / "results")  # noqa: F821


def trunc(x, n=200):
    s = x if isinstance(x, str) else json.dumps(x, default=str)
    s = s.replace("\n", " | ")
    return s if len(s) <= n else s[:n] + f"... [+{len(s) - n}]"


print("=" * 90)
print(f"{'task':<18}{'steps':>6}{'calls':>7}{'edit_fail':>10}{'cmd_err':>8}"
      f"{'dup_calls':>10}{'git_reset':>10}{'submitted':>10}{'tokens':>10}")

for path in sorted(glob.glob(f"{RESULTS_DIR}/traces/*.json")):
    t = json.load(open(path))
    steps = t["steps"]
    calls = Counter()
    edit_fail = cmd_err = git_reset = 0
    sigs = Counter()
    submitted = False
    failed_previews = []
    for s in steps:
        for tc in s.get("tool_calls") or []:
            name = tc.get("function_name") or tc.get("name")
            args = tc.get("arguments") or tc.get("args")
            calls[name] += 1
            sigs[(name, json.dumps(args, sort_keys=True, default=str))] += 1
            if name == "submit_patch":
                submitted = True
            cmd = json.dumps(args, default=str)
            if name == "run_command" and any(
                k in cmd for k in ("git checkout", "git reset", "git stash", "git clean")
            ):
                git_reset += 1
        obs = s.get("observation")
        if obs:
            blob = json.dumps(obs, default=str)
            if "FileEditError" in blob:
                edit_fail += blob.count("FileEditError")
                for tc in s.get("tool_calls") or []:
                    if (tc.get("function_name") or tc.get("name")) == "edit_file":
                        a = tc.get("arguments") or tc.get("args") or {}
                        failed_previews.append(trunc(a.get("old_string", ""), 110))
            if "CommandError" in blob:
                cmd_err += blob.count("CommandError")
    dup = sum(v - 1 for v in sigs.values() if v > 1)
    fm = t.get("final_metrics", {})
    name = os.path.basename(path).replace("trace_", "").replace(".json", "")
    print(f"{name:<18}{len(steps):>6}{sum(calls.values()):>7}{edit_fail:>10}{cmd_err:>8}"
          f"{dup:>10}{git_reset:>10}{str(submitted):>10}{fm.get('total_tokens', 0):>10}")
    print("   tool mix:", dict(calls))
    for pv in failed_previews[:4]:
        print("   failed edit old_string:", pv)
    if len(failed_previews) > 4:
        print(f"   ... and {len(failed_previews) - 4} more failed edits")

print("=" * 90)

# Final patches, exactly what the eval cell stored for scoring
try:
    for row in predictions:  # noqa: F821
        patch = row["prediction"]
        print(f"\n--- {row['id']}: patch_chars={len(patch)} ---")
        print(patch[:2500] if patch else "(EMPTY PREDICTION)")
except NameError:
    print("No `predictions` variable in scope; skipped patch printing.")

# The eval cell only keeps the LAST task's result object
try:
    print("\nLast result -> resolved:", result.resolved,  # noqa: F821
          "| exit_code:", result.test_exit_code)
    print("status:", result.status, "| end_status:", result.end_status)
    print("error_message:", trunc(result.error_message or "", 600))
    print("--- test_output (tail) ---")
    print((result.test_output or "")[-3000:])
except NameError:
    pass