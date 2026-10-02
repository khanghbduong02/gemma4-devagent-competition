# Diagnostic cell. In the Kaggle notebook it REPLACES the last cell (the one that
# starts with `RESULTS_DIR = WORKING_DIR / 'results'`). Run it after the eval cell.
# Reads only files already on disk, so it does not spend quota.
#
# Needs from earlier cells: WORKING_DIR, and `predictions` (list of dicts built
# by the eval cell) for the patch printout.
import glob
import re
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
    malformed = empty_search = 0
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
            malformed += blob.count("mandatory input parameters")
            empty_search += len(re.findall(r'results\\*"\s*:\s*\[\]', blob))
            if "CommandError" in blob:
                cmd_err += blob.count("CommandError")
    dup = sum(v - 1 for v in sigs.values() if v > 1)
    fm = t.get("final_metrics", {})
    name = os.path.basename(path).replace("trace_", "").replace(".json", "")
    print(f"{name:<18}{len(steps):>6}{sum(calls.values()):>7}{edit_fail:>10}{cmd_err:>8}"
          f"{dup:>10}{git_reset:>10}{str(submitted):>10}{fm.get('total_tokens', 0):>10}")
    print("   tool mix:", dict(calls))
    print("   analyzer prompt loaded ([analyzer v5] seen in trace):", "[analyzer v5]" in json.dumps(t, default=str))
    print(f"   MALFORMED tool calls (missing required args): {malformed} | EMPTY search_similar_code results: {empty_search}")
    for pv in failed_previews[:4]:
        print("   failed edit old_string:", pv)
    if len(failed_previews) > 4:
        print(f"   ... and {len(failed_previews) - 4} more failed edits")

print("=" * 90)

# Per-task outcome from the checkpoint files written by the eval cell
details_dir = None
try:
    details_dir = Path(WORKING_DIR) / f"eval_details_{RUN_TAG}"  # noqa: F821
except NameError:
    cands = sorted(Path(WORKING_DIR).glob("eval_details_*"), key=os.path.getmtime)  # noqa: F821
    details_dir = cands[-1] if cands else None

if details_dir and details_dir.exists():
    rows = [json.loads(p.read_text()) for p in sorted(details_dir.glob("*.json"))]
    print(f"\nOutcome per task ({details_dir.name})")
    for r in rows:
        print(f"  {r['id']:<22} resolved={r['resolved']!s:<6} exit={r['exit_code']!s:<4} "
              f"calls={r['tool_calls']!s:<4} patch_chars={len(r['patch']):<6} "
              f"{r['duration_seconds']:.0f}s {r['error_message'][:80]}")
    print(f"\nResolved {sum(r['resolved'] for r in rows)}/{len(rows)}")
    mean_s = sum(r["duration_seconds"] for r in rows) / len(rows)
    worst_s = max(r["duration_seconds"] for r in rows)
    # ~120 hidden tasks run one after another inside a 12-hour limit; add ~60 s/task
    # for sandbox setup and verification. Local GPU speed may differ from 4x L4.
    proj_h = (mean_s + 60) * 120 / 3600
    print(f"Mean agent time {mean_s:.0f}s, slowest {worst_s:.0f}s -> projected full run "
          f"~{proj_h:.1f} h for 120 tasks (limit 12 h; local GPU may differ from 4x L4)")
    for r in rows:
        if not r["resolved"]:
            print("\n" + "-" * 90)
            print(f"{r['id']} (not resolved) test_output tail:")
            to = r["test_output"]
            print((to if len(to) <= 3000 else to[:1200] + "\n...[snipped]...\n" + to[-1800:]) or "(no test output)")
            print(f"--- patch ---\n{r['patch'][:1500] or '(EMPTY PREDICTION)'}")
else:
    print("No eval_details_* folder found; run the new eval cell first.")