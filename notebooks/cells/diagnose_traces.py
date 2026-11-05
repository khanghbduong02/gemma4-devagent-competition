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


# Iteration 8 checks: a patch that deletes import lines or touches test files can
# never help (hard rules 12-13), so both are counted and flagged.
TEST_PATH_RE = re.compile(r"(^|/)(tests?/)|(^|/)test_[^/]*\.py$|(^|/)conftest\.py$|(^|/)pytest\.ini$")
# Iteration 9: hard rule 16 asks for one `python3 -c "import <module>"` smoke
# test after the edits; the count says whether that step happened at all.
SMOKE_RE = re.compile(r"-c.{0,8}\b(from|import)\b")

# v31 check: the patch is the workspace diff, so a scratch script the agent
# leaves in the repo ships as the submission - v30 lost one task whose entire
# patch was a `repro.py` that never touched the bug. Count what was written
# that was never meant to be shipped.
SCRATCH_RE = re.compile(
    r"^(?:repro|scratch|tmp|temp|check|try|debug|probe)[\w\-]*\.(?:py|txt|md)$", re.I
)


def patch_stats(patch):
    """Line counts plus the iteration-8 checks: deleted imports, test-file paths."""
    added = removed = deleted_imports = 0
    touches_tests = False
    for ln in (patch or "").splitlines():
        if ln.startswith("+++") or ln.startswith("---"):
            path = ln[4:].strip()
            if TEST_PATH_RE.search(path):
                touches_tests = True
            continue
        if ln.startswith("+"):
            added += 1
        elif ln.startswith("-"):
            removed += 1
            body = ln[1:].lstrip()
            if body.startswith("import ") or body.startswith("from "):
                deleted_imports += 1
    return added, removed, deleted_imports, touches_tests


print("=" * 90)
smokes_by_task = {}
print(f"{'task':<18}{'steps':>6}{'calls':>7}{'edit_fail':>10}{'cmd_err':>8}"
      f"{'dup_calls':>10}{'repeat_run':>11}{'edits':>7}{'git_reset':>10}"
      f"{'submitted':>10}{'tokens':>10}")

run_malformed = run_scratch = 0
for path in sorted(glob.glob(f"{RESULTS_DIR}/traces/*.json")):
    t = json.load(open(path))
    steps = t["steps"]
    calls = Counter()
    edit_fail = cmd_err = git_reset = 0
    sigs = Counter()
    seq = []
    submitted = False
    failed_previews = []
    malformed = empty_search = 0
    scratch_writes = []
    first_edit = None
    read_calls = test_edits = call_no = 0
    import_smokes = 0
    for s in steps:
        for tc in s.get("tool_calls") or []:
            name = tc.get("function_name") or tc.get("name")
            args = tc.get("arguments") or tc.get("args") or {}
            calls[name] += 1
            call_no += 1
            sig = (name, json.dumps(args, sort_keys=True, default=str))
            sigs[sig] += 1
            seq.append(sig)
            if name == "submit_patch":
                submitted = True
            if name == "read_file":
                read_calls += 1
            if name in ("edit_file", "write_file"):
                if first_edit is None:
                    first_edit = call_no
                target = ""
                if isinstance(args, dict):
                    target = str(args.get("filepath") or args.get("file_path") or args.get("path") or "")
                if TEST_PATH_RE.search(target):
                    test_edits += 1
                base = target.replace("\\", "/").rsplit("/", 1)[-1]
                if SCRATCH_RE.match(base) and not TEST_PATH_RE.search(target):
                    scratch_writes.append(target)
            cmd = json.dumps(args, default=str)
            if name == "run_command" and SMOKE_RE.search(cmd):
                import_smokes += 1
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
    # Longest run of the SAME call back to back: iteration 5's failure shape was
    # a verbatim repeat storm (40 identical greps, 38 identical failed edits),
    # so the streak matters more than the total duplicate count.
    run = best_run = 0
    best_sig = None
    for i, sig in enumerate(seq):
        run = run + 1 if i and sig == seq[i - 1] else 1
        if run > best_run:
            best_run, best_sig = run, sig
    edits = calls.get("edit_file", 0) + calls.get("write_file", 0)
    top_sig, top_n = sigs.most_common(1)[0] if sigs else ((None, None), 0)
    fm = t.get("final_metrics", {})
    name = os.path.basename(path).replace("trace_", "").replace(".json", "")
    smokes_by_task[name] = import_smokes
    print(f"{name:<18}{len(steps):>6}{sum(calls.values()):>7}{edit_fail:>10}{cmd_err:>8}"
          f"{dup:>10}{best_run:>11}{edits:>7}{git_reset:>10}{str(submitted):>10}"
          f"{fm.get('total_tokens', 0):>10}")
    print("   tool mix:", dict(calls))
    print(f"   first edit at call: {first_edit} | read_file calls: {read_calls} "
          f"| test-file edits: {test_edits} | import smoke tests: {import_smokes}")
    if best_run > 2 and best_sig:
        print(f"   REPEAT STORM: {best_run} x the same call -> "
              f"{trunc(best_sig[0] + ' ' + best_sig[1], 150)}")
    if top_n > 2 and top_sig[0]:
        print(f"   most repeated call: {top_n} x {trunc(top_sig[0] + ' ' + top_sig[1], 150)}")
    if edits == 0:
        print("   NO EDIT ATTEMPTED -> empty patch unless run_command wrote the fix")
    print("   analyzer prompt loaded ([analyzer v5] seen in trace):", "[analyzer v5]" in json.dumps(t, default=str))

    print(f"   MALFORMED tool calls (missing required args): {malformed} | EMPTY search_similar_code results: {empty_search}")
    print(f"   SCRATCH files written into the repo (they ship in the patch): {scratch_writes or 'none'}")
    run_malformed += malformed
    run_scratch += len(scratch_writes)
    for pv in failed_previews[:4]:
        print("   failed edit old_string:", pv)
    if len(failed_previews) > 4:
        print(f"   ... and {len(failed_previews) - 4} more failed edits")

print("=" * 90)
print(f"v31 patch-hygiene check: {run_malformed} malformed tool calls, "
      f"{run_scratch} scratch files written into the repo "
      "(v30: 38 malformed in 269 calls, 10 scratch files; v31: 6 in 220, still "
      "7 scratch files - only the first rule held)")

# Per-task outcome from the checkpoint files written by the eval cell
details_dir = None
try:
    details_dir = Path(WORKING_DIR) / f"eval_details_{RUN_TAG}"  # noqa: F821
except NameError:
    cands = sorted(Path(WORKING_DIR).glob("eval_details_*"), key=os.path.getmtime)  # noqa: F821
    details_dir = cands[-1] if cands else None

if details_dir and details_dir.exists():
    rows = [json.loads(p.read_text()) for p in sorted(details_dir.glob("*.json"))]
    for row in rows:
        row["resolved"] = bool(row.get("resolved") and (row.get("patch") or "").strip())
    print(f"\nOutcome per task ({details_dir.name}; resolved requires a non-empty patch)")
    for r in rows:
        calls = r["tool_calls"]
        # ~13 s per model call is the real constraint in iterations 6-7: the
        # 4-minute cap allows about 18 decisive calls, so s/call decides how
        # much of the task the agent can see.
        spc = r["duration_seconds"] / calls if calls else 0.0
        added, removed, deleted_imports, touches_tests = patch_stats(r.get("patch"))
        flags = ""
        if removed > 40:
            flags += "  <-- WHOLE-FILE REWRITE?"
        if deleted_imports:
            flags += f"  <-- {deleted_imports} IMPORT LINES DELETED"
        if touches_tests:
            flags += "  <-- PATCH TOUCHES TEST FILES"
        if "Failed to apply test_patch" in (r.get("error_message") or ""):
            flags += "  <-- HARNESS-BLOCKED (test_patch)"
        if smokes_by_task and (r.get("patch") or "").strip() and not smokes_by_task.get(r["id"]):
            flags += "  <-- NO IMPORT SMOKE TEST (rule 16)"
        print(f"  {r['id']:<22} resolved={r['resolved']!s:<6} exit={r['exit_code']!s:<4} "
              f"calls={calls!s:<4} {spc:>4.1f}s/call patch_chars={len(r['patch']):<7} "
              f"+{added}/-{removed:<5} {r['duration_seconds']:.0f}s "
              f"{r['error_message'][:60]}{flags}")
    print(f"\nResolved with non-empty patches {sum(r['resolved'] for r in rows)}/{len(rows)}")
    mean_s = sum(r["duration_seconds"] for r in rows) / len(rows)
    worst_s = max(r["duration_seconds"] for r in rows)
    # ~120 hidden tasks run one after another inside a 12-hour limit; add ~60 s/task
    # for sandbox setup and verification. Local GPU speed may differ from 4x L4.
    proj_h = (mean_s + 60) * 120 / 3600
    print(f"Mean agent time {mean_s:.0f}s, slowest {worst_s:.0f}s -> projected full run "
          f"~{proj_h:.1f} h for 120 tasks (limit 12 h; local GPU may differ from 4x L4)")
    timeouts = sum(1 for r in rows if "timeout" in (r.get("error_message") or "").lower())
    empties = sum(1 for r in rows if not (r.get("patch") or "").strip())
    empty_timeouts = sum(1 for r in rows if "timeout" in (r.get("error_message") or "").lower()
                         and not (r.get("patch") or "").strip())
    rewrites = sum(1 for r in rows if patch_stats(r.get("patch"))[1] > 40)
    blocked = sum(1 for r in rows
                  if "Failed to apply test_patch" in (r.get("error_message") or ""))
    deleted_imp = sum(patch_stats(r.get("patch"))[2] for r in rows)
    test_touch = sum(1 for r in rows if patch_stats(r.get("patch"))[3])
    total_calls = sum(r["tool_calls"] for r in rows)
    print(f"Timeouts: {timeouts}/{len(rows)} | empty patches: {empties}/{len(rows)} "
          f"(all of them timeouts: {empty_timeouts}) | patches deleting >40 lines: {rewrites} "
          f"| patches deleting imports: {deleted_imp} | patches touching tests: {test_touch} "
          f"| harness-blocked test_patch: {blocked}")
    if total_calls:
        print(f"Mean {mean_s / total_calls * len(rows):.1f}s per model call "
              f"({total_calls} calls in {sum(r['duration_seconds'] for r in rows):.0f}s total)")
    try:  # set by the eval cell; shows the worst case the shipped cap allows
        cap = float(max_time_minutes) * 60  # noqa: F821
        print(f"Worst case at the {max_time_minutes:g}-min cap: "  # noqa: F821
              f"({cap:.0f} + 60) * 120 / 3600 = {(cap + 60) * 120 / 3600:.1f} h")
    except NameError:
        pass
    for r in rows:
        if not r["resolved"]:
            print("\n" + "-" * 90)
            print(f"{r['id']} (not resolved) test_output tail:")
            to = r["test_output"]
            print((to if len(to) <= 3000 else to[:1200] + "\n...[snipped]...\n" + to[-1800:]) or "(no test output)")
            print(f"--- patch ---\n{r['patch'][:1500] or '(EMPTY PREDICTION)'}")
else:
    print("No eval_details_* folder found; run the new eval cell first.")

# Iteration 9 probe: the subprocess sandbox grades src-layout repos against the
# released wheels (its venv has no pip and the workspace .pth lands after
# site-packages), so httpx/requests scores stay unreadable. Print what the
# installed sandbox module exposes so the next iteration can patch the path
# injection instead of guessing at it.
try:
    import inspect as _inspect
    import swegemma.sandbox.subprocess as _sb
    print("\nSandbox path-injection symbols:",
          [n for n in dir(_sb) if any(k in n.lower() for k in ("pth", "path", "fast", "site"))])
    for _fn in ("execute_fast_path", "_write_pth", "write_pth"):
        if hasattr(_sb, _fn):
            print(f"--- {_fn} (first 40 lines) ---")
            print("\n".join(_inspect.getsource(getattr(_sb, _fn)).splitlines()[:40]))
            break
except Exception as exc:
    print("\nSandbox probe failed:", exc)
# Iteration 9 extension: did the eval cell's src-layout fix take? PATCHED means
# the sandbox venv now prefers the workspace source over the released wheels,
# so httpx/requests scores from this run can be trusted.
_report = globals().get("SRC_FIX_REPORT")
if _report is not None:
    print("\n[src-fix report]")
    for _line in _report:
        print("  ", _line)
    if not any(str(_l).startswith("PATCHED") for _l in _report):
        print("   -> no PATCHED line: src-layout tasks are still wheel confounded this run")
else:
    print("\n[src-fix report] not available; run the eval cell in this session first")

# Iteration 9 extension: capture the exact build_agent_prompt text so
# training/export_sft.py can replace its RECONSTRUCTED standard-instructions
# section with the real wording. The Phase 1 transcript holds it verbatim.
_logs = sorted(Path(WORKING_DIR).glob("results/logs/*.log"))  # noqa: F821
if _logs:
    _txt = _logs[0].read_text(encoding="utf-8", errors="replace")
    _at = _txt.find("You are evaluating a software engineering task")
    print(f"\n[prompt capture] from {_logs[0].name} (marker at {_at}):")
    if _at >= 0:
        print(_txt[_at:_at + 5000])
    else:
        print(_txt[:3500])
else:
    print("\n[prompt capture] no results/logs/*.log found")
