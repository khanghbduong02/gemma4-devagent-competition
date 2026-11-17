#!/usr/bin/env python3
"""Export supervised fine-tuning data from the competition tasks.jsonl.

One example per task:

- system  : submission/prompts/system.md VERBATIM, {problem_description}
            placeholder unsubstituted, exactly as the harness passes it (see
            render_system()).
- user    : the harness's initial task prompt (HARNESS_README section 5.2):
            repository + problem statement, hints (when present), the task
            budget from submission/eval_config.yaml, the execution rules, the
            standard instructions, the code-intelligence section (when a graph
            exists for the repo), and the workspace layout (approximated from
            the task snapshot's tar listing).
- assistant: one turn whose tool_calls apply the gold patch. submit_patch()
            takes no arguments (HARNESS_README 6.1), so the patch cannot ride
            on that call: the unified diff is converted into edit_file /
            write_file calls, and submit_patch() is appended last. No tool
            results are included, because the gold patch is the outcome, not a
            recorded trajectory. Every edit is replayed against the snapshot
            before the example is emitted (verified flag), so the training
            target is known to be applicable to the agent's real start state.

The prompt template is exact where HARNESS_README quotes it (sections 1-4,
6-7 of build_agent_prompt). Section 5 (the "0-5" instructions) was described
there but not quoted, so it used to be marked RECONSTRUCTED; since 2026-10-14 it
is the captured wording (HARNESS_INSTRUCTIONS below), byte-identical across all
10 traces of the adapter-swap run. Provenance: ATIF-v1.7 step 2 (`source: user`)
of the returned serving notebook's traces, sha256 of the block
4e17c536dbcfff36d1f2ede1b166d52924e2a124b912105da770a01dca037e41. The manifest
records the same hash, and main() recomputes both captured blocks against the pins
below, so a future capture that disagrees stops the export instead of quietly
producing a dataset for a prompt the harness never sends.

Hold-out: tasks listed in training/holdout_tasks.json are emitted to
sft_holdout.jsonl and never to sft_train.jsonl. The list is frozen at
iteration 9; verify it with training/freeze_holdout.py --check.

Usage:
    python training/export_sft.py
    python training/export_sft.py --tasks <path> --out-dir training/data --max-patch-chars 40000
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import re
import sys
import tarfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = REPO_ROOT.parent / "gemma4-workspace" / "data" / "gemma-4-developer-agent"
DEFAULT_TASKS = DEFAULT_DATA_DIR / "tasks.jsonl"
DEFAULT_SNAPSHOTS = DEFAULT_DATA_DIR / "snapshots"
DEFAULT_GRAPH_DIR = DEFAULT_DATA_DIR / "graphs"
DEFAULT_EMBEDDINGS_DIR = DEFAULT_DATA_DIR / "embeddings"
DEFAULT_SYSTEM = REPO_ROOT / "submission" / "prompts" / "system.md"
DEFAULT_EVAL_CONFIG = REPO_ROOT / "submission" / "eval_config.yaml"
DEFAULT_HOLDOUT = REPO_ROOT / "training" / "holdout_tasks.json"
DEFAULT_OUT_DIR = REPO_ROOT / "training" / "data"

# Bump when the template or the assistant-turn encoding changes; recorded in
# every example and in the manifest so mixed datasets are detectable.
# iter12-sft-v3 adds --chunk-oversize curriculum examples (largest-file partials
# of the 3 giants that iter11 skipped); full examples are byte-identical apart
# from this version string (meta.partial is None on those rows).
TEMPLATE_VERSION = "iter12-sft-v3"
LAYOUT_MAX_ENTRIES = 150  # HARNESS_README 5.2 section 7
# The captured prompts frame the tree with this line and a fenced block; the
# entry list the harness uses is index-driven and not derivable (see
# Snapshot.workspace_layout).
LAYOUT_INTRO = (
    "The repository is located at `/workspace`. "
    "Here is the directory tree (up to 3 levels):"
)
ENV_BLOCKED_MARKERS = ("inline_snapshot", "httpbin")
CONTEXT_LINES = 3

# ---------------------------------------------------------------------------
# tasks.jsonl
# ---------------------------------------------------------------------------


def load_tasks(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_budget(eval_config_text: str) -> dict:
    """Read the four budget knobs from submission/eval_config.yaml (no yaml dep)."""

    def grab(key: str, cast):
        m = re.search(rf"^\s*{key}:\s*([\d.]+)\s*$", eval_config_text, re.M)
        return cast(m.group(1)) if m else None

    budget = {
        "timeout_seconds": grab("timeout_seconds", int),
        "max_time_minutes": grab("max_time_minutes", float),
        "max_tool_calls": grab("max_tool_calls", int),
        "max_turns": grab("max_turns", int),
    }
    return {k: v for k, v in budget.items() if v is not None}


# ---------------------------------------------------------------------------
# snapshots (the agent's real starting state: Container A = snapshot + baseline)
# ---------------------------------------------------------------------------


def snapshot_path(snapshots_dir: Path, instance_id: str) -> Path:
    return snapshots_dir / f"{instance_id}.tgz"


class Snapshot:
    """Read-only access to a task snapshot tar (created from inside the repo root)."""

    def __init__(self, path: Path, instance_id: str):
        self.path = path
        self.id = instance_id
        self._tf = tarfile.open(path, "r:gz")
        self._names = set(self._tf.getnames())

    def close(self) -> None:
        self._tf.close()

    def file_text(self, repo_path: str) -> str | None:
        for candidate in (f"./{repo_path}", repo_path):
            if candidate in self._names:
                data = self._tf.extractfile(candidate)
                if data is None:
                    return None
                raw = data.read()
                try:
                    return raw.decode("utf-8")
                except UnicodeDecodeError:
                    return raw.decode("latin-1")
        return None

    def exists(self, repo_path: str) -> bool:
        return f"./{repo_path}" in self._names or repo_path in self._names

    def workspace_layout(self) -> str:
        """Approximate the harness's directory tree over the snapshot.

        Order is case-insensitive alphabetical, which is what the ten captured
        prompts show (rich: ./AI_POLICY.md, ./assets, ./asv.conf.json, ...), and
        root-level dot entries are dropped because none of the ten captured
        listings has one. .git/__pycache__/*.pyc are dropped like the harness
        does. pytest.ini and conftest.py are added because the harness writes
        them into the baseline workspace (HARNESS_README 10.2).

        Still an approximation, and the captured prompts say where: the harness
        also recurses into only some directories (it lists ./tests, ./docs and
        ./examples as bare names in every repo), and its largest listing has 156
        entries - above LAYOUT_MAX_ENTRIES - so ours is a superset that the cap
        truncates. The entry set is not derivable from a trace; the framing is.
        """
        entries: list[str] = []
        for name in self._names:
            rel = name[2:] if name.startswith("./") else name
            if not rel or rel == ".":
                continue
            parts = rel.split("/")
            if parts[0] == ".git" or "__pycache__" in parts or rel.endswith(".pyc"):
                continue
            if parts[0].startswith("."):
                continue
            if len(parts) > 3:
                continue
            entries.append(rel)
        entries.extend(["pytest.ini", "conftest.py"])
        entries = sorted(set(entries), key=str.lower)[:LAYOUT_MAX_ENTRIES]
        return "\n".join("." if p == "." else f"./{p}" for p in entries)


def has_code_graph(graph_dir: Path, embeddings_dir: Path, repo: str, base_commit: str) -> bool:
    prefix = repo.split("/")[-1]
    graph = graph_dir / f"{prefix}_{base_commit}.json"
    emb = embeddings_dir / f"{prefix}_{base_commit}.npz"
    return graph.exists() and graph.stat().st_size > 100 and emb.exists() and emb.stat().st_size > 100


# ---------------------------------------------------------------------------
# gold patch parsing (plain unified diff: --- a/path, +++ b/path, @@ hunks)
# ---------------------------------------------------------------------------


def parse_gold_patch(text: str) -> list[dict]:
    """Split a gold patch into per-file blocks with hunks.

    Returns [{'old_path','new_path','is_new','hunks'}] where each hunk is
    {'old_start': int, 'lines': [raw prefixed lines]}. The patch has no
    `diff --git` / mode lines and never uses /dev/null: a new file shows as
    `--- a/<path>` + `@@ -0,0 +1,N @@`.
    """
    lines = text.splitlines()
    files: list[dict] = []
    hunk: dict | None = None
    i = 0
    while i < len(lines):
        line = lines[i]
        is_file_header = (
            line.startswith("--- ")
            and i + 1 < len(lines)
            and lines[i + 1].startswith("+++ ")
        )
        if is_file_header:
            old_path = line[4:].strip()
            new_path = lines[i + 1][4:].strip()
            block = {
                "old_path": old_path[2:] if old_path.startswith("a/") else old_path,
                "new_path": new_path[2:] if new_path.startswith("b/") else new_path,
                "is_new": False,
                "hunks": [],
            }
            files.append(block)
            hunk = None
            i += 2
            continue
        m = re.match(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", line)
        if m and files:
            hunk = {"old_start": int(m.group(1)), "old_len": int(m.group(2) or 1), "lines": []}
            files[-1]["hunks"].append(hunk)
            i += 1
            continue
        if hunk is not None and line[:1] in (" ", "+", "-", "\\"):
            hunk["lines"].append(line)
            i += 1
            continue
        i += 1

    for block in files:
        positives = [l for h in block["hunks"] for l in h["lines"] if l[:1] in (" ", "+")]
        block["is_new"] = bool(block["hunks"]) and all(h["old_start"] == 0 for h in block["hunks"]) and not any(
            l[:1] == " " for l in block["hunks"][0]["lines"]
        )
        if not block["hunks"]:
            raise ValueError(f"no hunks for {block['old_path']}")
        if block["is_new"] and not positives:
            raise ValueError(f"empty new file {block['old_path']}")
    return files


def serialize_block(block: dict) -> str:
    """Re-emit one parsed file block as unified-diff text.

    Used for --chunk-oversize curriculum examples: the sub-patch re-parses
    through parse_gold_patch and replays through apply_hunks/synthesize_edits,
    so a chunked example is verified applicable like a full one. The @@ new-side
    numbers are recomputed from the hunk lines (parse only consumes the old side).
    """
    out = [f"--- a/{block['old_path']}", f"+++ b/{block['new_path']}"]
    for hunk in block["hunks"]:
        new_len = sum(1 for l in hunk["lines"] if l[:1] in (" ", "+"))
        out.append(f"@@ -{hunk['old_start']},{hunk['old_len']} +1,{new_len} @@")
        out.extend(hunk["lines"])
    return "\n".join(out) + "\n"


def pick_chunk_block(files: list[dict], max_patch_chars: int) -> tuple | None:
    """Largest non-new file block whose serialized patch fits the cap.

    New-file blocks are never chunk candidates: a truncated write_file would
    teach a partial file as the complete target. Returns (block, text) or None
    when no single real edit fits (then the task stays skipped).
    """
    ranked = sorted(
        (b for b in files if not b["is_new"]),
        key=lambda b: sum(len(l) for h in b["hunks"] for l in h["lines"]),
        reverse=True,
    )
    for block in ranked:
        text = serialize_block(block)
        if len(text) <= max_patch_chars:
            return block, text
    return None


class PatchMismatch(Exception):
    pass


def _hunk_src(hunk: dict) -> list[str]:
    """Context + removed lines of a hunk, without line endings."""
    return [l[1:] for l in hunk["lines"] if l[:1] in (" ", "-")]


def _hunk_dst(hunk: dict) -> list[str]:
    """Context + added lines of a hunk, without line endings."""
    return [l[1:] for l in hunk["lines"] if l[:1] in (" ", "+")]


def _locate(src_lines: list[str], orig_plain: list[str], near: int) -> int | None:
    """Find where a hunk's context/removed lines sit in the snapshot file."""
    if not src_lines:
        return near
    span = len(src_lines)
    if 0 <= near <= len(orig_plain) - span and orig_plain[near : near + span] == src_lines:
        return near
    hits = [i for i in range(0, len(orig_plain) - span + 1) if orig_plain[i : i + span] == src_lines]
    if not hits:
        return None
    at_or_after = [h for h in hits if h >= near]
    return (at_or_after or hits)[0]


def apply_hunks(orig_lines: list[str], hunks: list[dict]) -> list[str]:
    """Apply hunks to the snapshot content, relocating by context when needed.

    Lines are compared with their endings normalized (a context line can be
    the last line of a file without a trailing newline), and every written
    line gets a trailing newline, which is what the gold patches produce.
    """
    orig_plain = [l.rstrip("\r\n") for l in orig_lines]
    out: list[str] = []
    pos = 0
    for hunk in hunks:
        src = _hunk_src(hunk)
        dst = _hunk_dst(hunk)
        near = hunk["old_start"] - 1 if hunk["old_start"] > 0 else 0
        idx = _locate(src, orig_plain, max(near, pos))
        if idx is None:
            raise PatchMismatch(f"hunk context not found (old_start={hunk['old_start']})")
        out.extend(orig_lines[pos:idx])
        out.extend(s + "\n" for s in dst)
        pos = idx + len(src)
    out.extend(orig_lines[pos:])
    return out


def _aligned_context(i1: int, i2: int, j1: int, j2: int, orig: list[str], patched: list[str], limit: int) -> tuple[int, int, int, int]:
    left = 0
    while left < limit and i1 > 0 and j1 > 0 and orig[i1 - 1] == patched[j1 - 1]:
        i1 -= 1
        j1 -= 1
        left += 1
    right = 0
    while right < limit and i2 < len(orig) and j2 < len(patched) and orig[i2] == patched[j2]:
        i2 += 1
        j2 += 1
        right += 1
    return i1, i2, j1, j2


def synthesize_edits(orig_text: str | None, patched_text: str | None, filepath: str) -> list[dict]:
    """Convert one file's original->patched content into edit_file calls.

    Uses difflib on lines, merges nearby changes, adds 3 lines of context and
    grows the context until old_string is unique in the file. Falls back to a
    single write_file when uniqueness cannot be achieved; returns tool_calls
    ready to drop into the assistant message.
    """
    if orig_text is None:
        if patched_text is None:
            raise PatchMismatch(f"{filepath}: neither side exists")
        return [tool_call("write_file", filepath=filepath, content=patched_text)]

    if patched_text is None:
        return [tool_call("run_command", command=f"rm {filepath}")]

    orig = orig_text.splitlines(keepends=True)
    patched = patched_text.splitlines(keepends=True)
    sm = difflib.SequenceMatcher(None, orig, patched, autojunk=False)
    ops = [op for op in sm.get_opcodes() if op[0] != "equal"]
    if not ops:
        return []

    blocks: list[list[int]] = []
    for tag, i1, i2, j1, j2 in ops:
        if blocks and i1 - blocks[-1][1] <= 2 * CONTEXT_LINES:
            blocks[-1][1], blocks[-1][2], blocks[-1][3] = i2, blocks[-1][2], j2
        else:
            blocks.append([i1, i2, j1, j2])

    calls: list[dict] = []
    for i1, i2, j1, j2 in blocks:
        i1, i2, j1, j2 = _aligned_context(i1, i2, j1, j2, orig, patched, CONTEXT_LINES)
        while i1 == i2 and (i1 > 0 or i2 < len(orig)):  # never emit an empty old_string
            if i1 > 0:
                i1 -= 1
            else:
                i2 += 1
        old_string = "".join(orig[i1:i2])
        new_string = "".join(patched[j1:j2])
        if not old_string:
            raise PatchMismatch(f"{filepath}: empty old_string after context expansion")
        if orig_text.count(old_string) != 1:
            grown = None
            for limit in (CONTEXT_LINES + 7, 23, 59):
                gi1, gi2, gj1, gj2 = _aligned_context(i1, i2, j1, j2, orig, patched, limit)
                if orig_text.count("".join(orig[gi1:gi2])) == 1:
                    grown = (gi1, gi2, gj1, gj2)
                    break
            if grown is None:
                # Real agents may rewrite a file; for training we prefer the
                # whole-file write over an edit that would be rejected.
                return [tool_call("write_file", filepath=filepath, content=patched_text)]
            i1, i2, j1, j2 = grown
            old_string = "".join(orig[i1:i2])
            new_string = "".join(patched[j1:j2])
        calls.append(tool_call("edit_file", filepath=filepath, old_string=old_string, new_string=new_string))

    # Replay the edits; the result must equal the gold-patched content.
    replay = orig_text
    for call in calls:
        args = json.loads(call["function"]["arguments"])
        if call["function"]["name"] == "write_file":
            replay = args["content"]
            break
        if replay.count(args["old_string"]) != 1:
            raise PatchMismatch(f"{filepath}: edit no longer unique during replay")
        replay = replay.replace(args["old_string"], args["new_string"], 1)
    if replay != patched_text:
        raise PatchMismatch(f"{filepath}: replayed edits differ from the gold-patched file")
    return calls


def tool_call(name: str, **args) -> dict:
    return {
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
    }


# ---------------------------------------------------------------------------
# prompts
# ---------------------------------------------------------------------------


def render_system(system_md: str) -> str:
    """The harness passes prompts/system.md through UNSUBSTITUTED.

    Captured evidence (2026-10-14): the system turn of all ten traces in the
    adapter-swap run is byte-identical to `submission/prompts/system.md`
    (16692 chars, sha256 a53c8e31c37de132...), the literal
    `{problem_description}` placeholder included, across repos and tasks. So the
    statement is NOT injected here - the harness puts it in the user turn, which
    is what system.md says ("The harness has already given you the problem
    statement ... in the initial message").
    """
    return system_md


# Section 5 of build_agent_prompt, captured from the harness itself: the user
# turn of every trace in the adapter-swap run carries this block verbatim and
# all ten are byte-identical (sha256
# 4e17c536dbcfff36d1f2ede1b166d52924e2a124b912105da770a01dca037e41). It
# replaces the previous reconstruction from HARNESS_README's prose, which had
# invented wording where the model was actually prompted with this text.
HARNESS_INSTRUCTIONS = [
    "## Instructions:",
    "0. All source code is under `/workspace`. Do NOT search outside `/workspace` "
    "(e.g. `/usr/`, `/wheels/`, system site-packages). If imports fail, the issue is "
    "in the source code under `/workspace`, not in missing system packages.",
    "1. Analyze the problem statement and any provided hints carefully to identify all "
    "requested script paths, CLI subcommands, or Python modules.",
    "2. Inspect existing codebase conventions and test files before making edits.",
    "3. Verify your implementation using targeted tests or inline assertions before submitting.",
    "4. Call submit_patch only after your implementation is complete and verified.",
    "5. As your final action, you must return a text-only response reporting your "
    "completion to terminate the session.",
]

# Pins for the two captured blocks. Both are verified against all ten traces of
# the adapter-swap run (2026-10-13); recomputing them on every export is what
# makes the pin a check instead of a comment.
HARNESS_SYSTEM_SHA256 = "470b8791a0b982c41aed0c7a2606a1493810ee18b294af9515b38e7860c4936c"
HARNESS_INSTRUCTIONS_SHA256 = "4e17c536dbcfff36d1f2ede1b166d52924e2a124b912105da770a01dca037e41"


def captured_instructions_block() -> str:
    """Section 5 as it lands in the user turn: newline-joined, trailing newline.

    The trailing newline is what makes it byte-identical to the captured block
    (747 chars); the 746-char rstrip() spelling hashes as 52b7cc36... instead.
    """
    return "\n".join(HARNESS_INSTRUCTIONS) + "\n"


def check_captured_blocks(system_md: str) -> None:
    """Refuse to export a prompt that no longer matches the captured traces."""
    pairs = {
        "system turn (submission/prompts/system.md)": (sha256_text(system_md), HARNESS_SYSTEM_SHA256),
        "section 5 (## Instructions: block)": (sha256_text(captured_instructions_block()), HARNESS_INSTRUCTIONS_SHA256),
    }
    bad = {k: v for k, v in pairs.items() if v[0] != v[1]}
    if not bad:
        return
    lines = ["ERROR: the prompt no longer matches the captured harness traces:"]
    for name, (have, want) in bad.items():
        lines.append(f"  {name}\n    have   {have}\n    pinned {want}")
    lines += [
        "Re-capture from a returned run's results/traces/*.json (the system step is",
        "prompts/system.md verbatim; the user step's `## Instructions:` block through its",
        "trailing newline is section 5), diff it against the block above, and only then",
        "update the pin - the pin is the claim that this text was diffed against a real run.",
    ]
    sys.exit("\n".join(lines))


def build_user_prompt(task: dict, budget: dict, layout: str | None, with_graph: bool) -> str:
    """Rebuild build_agent_prompt (HARNESS_README 5.2).

    Sections 1-4, 6 and 7 follow the README's quoted layout. Section 5 is the
    captured text in HARNESS_INSTRUCTIONS (see its comment), not a
    reconstruction.
    """
    parts: list[str] = [
        f"You are evaluating a software engineering task for repository {task['repo']}.",
        "",
        "Problem Statement:",
        # Verbatim, trailing newline included: the harness does not strip it,
        # and three fastapi tasks in the captured run have a statement that ends
        # with "\n", which is visible as a doubled blank line before the budget
        # section in their prompts.
        task["problem_statement"],
    ]

    hints = (task.get("hints_text") or "").strip()
    if hints:
        parts += ["", "## Hints:", hints]

    parts += [
        "",
        "## Task Budget (Session terminates when any budget is exhausted)",
        f"- Time allowance: {budget.get('max_time_minutes', 60.0):g} minutes",
        f"- Tool calls allowance: {budget.get('max_tool_calls', 100)} calls",
        f"- Max loop iterations: {budget.get('max_turns', 500)} turns",
    ]

    parts += [
        "",
        "## Execution Environment Rules",
        f"- Single command timeout: {budget.get('timeout_seconds', 300)} seconds (commands exceeding this fail without ending the session)",
        "- Command output limit: 5000 characters",
        "- File view limit: 150 lines per read_file call",
        "- File character limit: 10000 characters per read_file call",
        "- Environment is offline (no network/PyPI access). All repository and test dependencies are ALREADY pre-installed. Do NOT attempt to run pip install or download packages.",
        "",
    ]
    parts += HARNESS_INSTRUCTIONS

    if with_graph:
        parts += [
            "",
            "## Code Intelligence Tools",
            "This repository has pre-built code graph and embedding data. Use these tools for fast, targeted navigation:",
            "- `search_similar_code(query)`: Find semantically similar functions/classes by keyword.",
            "- `get_code_neighbors(node)`: Find callers, callees, and definitions related to a symbol.",
            "- `get_code_subgraph(nodes)`: Get the induced subgraph for a set of symbols.",
        ]

    if layout:
        # No blank line before the header: item 5 of the captured instructions
        # runs straight into `## Workspace Layout` in all ten traces.
        parts += ["## Workspace Layout", LAYOUT_INTRO, "```", layout, "```"]

    return "\n".join(parts).rstrip("\n") + "\n"


# ---------------------------------------------------------------------------
# export
# ---------------------------------------------------------------------------


def export_task(
    task: dict,
    snapshots_dir: Path,
    system_md: str,
    budget: dict,
    graph_ok: bool,
    max_patch_chars: int,
    include_layout: bool,
    split: str,
    chunk_oversize: bool = False,
) -> dict:
    iid = task["instance_id"]
    reason = None
    example = None
    snapshot = None
    partial = None
    try:
        patch_text = task["patch"]
        if len(patch_text) > max_patch_chars:
            if not chunk_oversize:
                raise PatchMismatch(f"gold patch too large ({len(patch_text)} chars > {max_patch_chars})")
            files_all = parse_gold_patch(patch_text)
            picked = pick_chunk_block(files_all, max_patch_chars)
            if picked is None:
                raise PatchMismatch(
                    f"gold patch too large even chunked ({len(patch_text)} chars, no single file fits {max_patch_chars})"
                )
            block, patch_text = picked
            partial = {
                "mode": "largest-file",
                "file": block["new_path"],
                "files_total": len(files_all),
                "patch_chars_total": len(task["patch"]),
                "patch_sha256_total": sha256_text(task["patch"]),
            }
        files = parse_gold_patch(patch_text)

        snap_path = snapshot_path(snapshots_dir, iid)
        if not snap_path.exists():
            raise PatchMismatch(f"snapshot missing: {snap_path}")
        snapshot = Snapshot(snap_path, iid)

        calls: list[dict] = []
        file_stats: list[dict] = []
        for block in files:
            path = block["new_path"]
            orig_text = None if block["is_new"] else snapshot.file_text(path)
            if block["is_new"]:
                patched_lines = [l[1:] for h in block["hunks"] for l in h["lines"] if l[:1] == "+"]
                patched_text: str | None = "".join(s + "\n" for s in patched_lines)
            else:
                if orig_text is None:
                    raise PatchMismatch(f"file not in snapshot: {path}")
                orig_lines = orig_text.splitlines(keepends=True)
                patched_lines = apply_hunks(orig_lines, block["hunks"])
                patched_text = "".join(patched_lines) if patched_lines else None
            file_calls = synthesize_edits(orig_text, patched_text, path)
            calls.extend(file_calls)
            file_stats.append(
                {
                    "path": path,
                    "is_new": block["is_new"],
                    "edits": len(file_calls),
                    "write_file_fallback": any(c["function"]["name"] == "write_file" for c in file_calls),
                }
            )

        if not calls:
            raise PatchMismatch("gold patch produced no tool calls")
        calls.append(tool_call("submit_patch"))

        system_msg = {"role": "system", "content": render_system(system_md)}
        user_msg = {
            "role": "user",
            "content": build_user_prompt(task, budget, snapshot.workspace_layout() if include_layout else None, graph_ok),
        }
        assistant_msg = {"role": "assistant", "content": "", "tool_calls": calls}
        example = {
            "id": iid,
            "repo": task["repo"],
            "base_commit": task["base_commit"],
            "split": split,
            "messages": [system_msg, user_msg, assistant_msg],
            "meta": {
                "template": TEMPLATE_VERSION,
                "verified": True,
                "partial": partial,
                "env_blocked": any(m in (task.get("test_patch") or "") for m in ENV_BLOCKED_MARKERS),
                "statement_chars": len(task["problem_statement"]),
                "gold_patch_chars": len(patch_text),
                "test_patch_chars": len(task.get("test_patch") or ""),
                "gold_patch_sha256": sha256_text(patch_text),
                "tool_calls": len(calls),
                "files": file_stats,
                "graph_section": graph_ok,
                "layout_section": include_layout,
                "gold_patch": patch_text,
                "test_patch": task.get("test_patch") or "",
            },
        }
    except PatchMismatch as exc:
        reason = str(exc)
    except Exception as exc:  # noqa: BLE001 - keep the exporter running, report per task
        reason = f"{type(exc).__name__}: {exc}"
    finally:
        if snapshot is not None:
            snapshot.close()

    return {"example": example, "reason": reason}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--snapshots", type=Path, default=DEFAULT_SNAPSHOTS)
    parser.add_argument("--graph-dir", type=Path, default=DEFAULT_GRAPH_DIR)
    parser.add_argument("--embeddings-dir", type=Path, default=DEFAULT_EMBEDDINGS_DIR)
    parser.add_argument("--system", type=Path, default=DEFAULT_SYSTEM)
    parser.add_argument("--eval-config", type=Path, default=DEFAULT_EVAL_CONFIG)
    parser.add_argument("--holdout", type=Path, default=DEFAULT_HOLDOUT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--max-patch-chars",
        type=int,
        default=40000,
        help="skip tasks whose gold patch is larger than this (default 40000; rich_3930 is 308k)",
    )
    parser.add_argument(
        "--chunk-oversize",
        action="store_true",
        help="emit oversize tasks as largest-file partial examples (verified replay, meta.partial set) instead of skipping them",
    )
    parser.add_argument("--no-layout", action="store_true", help="omit the workspace-layout section")
    parser.add_argument("--exclude-env-blocked", action="store_true", help="drop tasks needing inline_snapshot/httpbin")
    parser.add_argument("--limit", type=int, default=0, help="debug: only the first N tasks")
    args = parser.parse_args()

    if not args.tasks.exists():
        sys.exit(f"ERROR: tasks file not found: {args.tasks}")
    system_md = args.system.read_text(encoding="utf-8")
    if "{problem_description}" not in system_md:
        sys.exit(f"ERROR: {args.system} has no {{problem_description}} placeholder")
    check_captured_blocks(system_md)
    budget = parse_budget(args.eval_config.read_text(encoding="utf-8"))

    all_tasks = load_tasks(args.tasks)
    tasks = all_tasks[: args.limit] if args.limit else all_tasks

    holdout_ids: set[str] = set()
    if args.holdout.exists():
        frozen = json.loads(args.holdout.read_text(encoding="utf-8"))
        holdout_ids = {t["instance_id"] for t in frozen["tasks"]}
        unknown = holdout_ids - {t["instance_id"] for t in all_tasks}
        if unknown:
            sys.exit(f"ERROR: hold-out ids not in tasks.jsonl: {sorted(unknown)}")
    else:
        print(f"WARNING: no hold-out file at {args.holdout}; everything goes to train")

    counts = {"train": 0, "holdout": 0, "skipped": 0, "chunked": 0, "env_blocked_train": 0, "env_blocked_holdout": 0}
    skipped: list[dict] = []
    train_lines: list[str] = []
    holdout_lines: list[str] = []

    for idx, task in enumerate(tasks, start=1):
        iid = task["instance_id"]
        split = "holdout" if iid in holdout_ids else "train"
        env_blocked = any(m in (task.get("test_patch") or "") for m in ENV_BLOCKED_MARKERS)
        if args.exclude_env_blocked and env_blocked:
            skipped.append({"id": iid, "reason": "env-blocked (flag)"})
            counts["skipped"] += 1
            continue
        graph_ok = has_code_graph(args.graph_dir, args.embeddings_dir, task["repo"], task["base_commit"])
        result = export_task(
            task=task,
            snapshots_dir=args.snapshots,
            system_md=system_md,
            budget=budget,
            graph_ok=graph_ok,
            max_patch_chars=args.max_patch_chars,
            include_layout=not args.no_layout,
            split=split,
            chunk_oversize=args.chunk_oversize,
        )
        example = result["example"]
        if example is None:
            skipped.append({"id": iid, "reason": result["reason"]})
            counts["skipped"] += 1
            print(f"[{idx}/{len(tasks)}] SKIP {iid}: {result['reason']}")
            continue
        line = json.dumps(example, ensure_ascii=False)
        if split == "holdout":
            holdout_lines.append(line)
            counts["holdout"] += 1
            counts["env_blocked_holdout"] += int(example["meta"]["env_blocked"])
        else:
            train_lines.append(line)
            counts["train"] += 1
            counts["env_blocked_train"] += int(example["meta"]["env_blocked"])
        counts["chunked"] += int(example["meta"]["partial"] is not None)
        if idx % 20 == 0 or idx == len(tasks):
            print(f"[{idx}/{len(tasks)}] exported={counts['train'] + counts['holdout']} skipped={counts['skipped']}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "sft_train.jsonl").write_text("\n".join(train_lines) + ("\n" if train_lines else ""), encoding="utf-8")
    (args.out_dir / "sft_holdout.jsonl").write_text("\n".join(holdout_lines) + ("\n" if holdout_lines else ""), encoding="utf-8")

    manifest = {
        "generated_by": "training/export_sft.py",
        "template_version": TEMPLATE_VERSION,
        "inputs": {
            "tasks": str(args.tasks),
            "tasks_sha256": sha256_text(args.tasks.read_text(encoding="utf-8")),
            "system": str(args.system),
            "system_sha256": sha256_text(system_md),
            "instructions_sha256": sha256_text(captured_instructions_block()),
            "eval_config_sha256": sha256_text(args.eval_config.read_text(encoding="utf-8")),
            "holdout": str(args.holdout),
            "holdout_sha256": sha256_text(args.holdout.read_text(encoding="utf-8")) if args.holdout.exists() else None,
        },
        "budget": budget,
        "counts": counts | {"tasks_total": len(tasks)},
        "skipped": skipped,
        "template_notes": (
            "System turn: submission/prompts/system.md VERBATIM (placeholder unsubstituted; verified against all 10 traces, sha256 a53c8e31...). "
            "User turn: HARNESS_README 5.2 build_agent_prompt; sections 1-4/6/7 quoted from the README, "
            "statement verbatim, "
            "section 5 instructions captured from the adapter-swap run's traces "
            "(sha256 4e17c536dbcfff36d1f2ede1b166d52924e2a124b912105da770a01dca037e41, 10/10 byte-identical), "
            "workspace layout approximated from the snapshot tar (sorted, first 150 entries). "
            "Assistant turn: one message, tool_calls = gold patch as edit_file/write_file calls + submit_patch(), "
            "content empty, no tool results (gold patch, not a recorded trajectory). "
            "Every call was replayed against the snapshot; skipped tasks failed that replay. "
            "With --chunk-oversize, oversize gold patches emit one largest-file partial example "
            "(meta.partial records the file, the totals and the full-patch sha256; the chunk itself "
            "replays cleanly, new-file blocks are never chunk candidates)."
        ),
        "usage_notes": [
            "Train only on sft_train.jsonl; sft_holdout.jsonl exists so the same pipeline can score it later.",
            "env_blocked train examples are kept on purpose: the gold patch is a valid training target and only local grading is affected. Pass --exclude-env-blocked to drop them.",
            "The assistant turn uses OpenAI-style tool_calls with JSON-string arguments; adapt to the trainer's schema if needed.",
            "submit_patch takes no arguments (HARNESS_README 6.1); the patch rides on the preceding edit_file/write_file calls.",
        ],
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print()
    print(f"Wrote {args.out_dir}/sft_train.jsonl    ({counts['train']} examples)")
    print(f"Wrote {args.out_dir}/sft_holdout.jsonl  ({counts['holdout']} examples)")
    print(f"Wrote {args.out_dir}/manifest.json")
    print(f"skipped={counts['skipped']}")
    for item in skipped:
        print(f"  SKIP {item['id']}: {item['reason']}")


if __name__ == "__main__":
    main()
