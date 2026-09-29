"""
Packages the submission/ directory into submission.zip at the repo root,
validating it against the competition's structural constraints before
declaring success.

Usage:
    python scripts/package_submission.py
    python scripts/package_submission.py --output dist/submission.zip
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

# Mirrors swegemma.config.ALLOWED_SUBMISSION_EXTENSIONS / MAX_SUBMISSION_SIZE_BYTES
# per HARNESS_README.md section 2.4. Kept as a local constant so this script
# runs without the swegemma package installed (it's Kaggle-wheelhouse-only).
ALLOWED_EXTENSIONS = {
    ".yaml", ".yml",       # agent / eval configs
    ".md", ".txt",         # prompts & SKILL.md
    ".py",                 # ADK skill scripts
    ".json",                # adapter_config.json
    ".safetensors",         # adapter_model.safetensors
}
MAX_SUBMISSION_SIZE_BYTES = 3 * 1024 * 1024 * 1024  # 3 GiB

REPO_ROOT = Path(__file__).resolve().parent.parent
SUBMISSION_DIR = REPO_ROOT / "submission"


def validate_submission_dir(submission_dir: Path) -> None:
    if not submission_dir.exists():
        sys.exit(f"ERROR: submission directory not found: {submission_dir}")

    root_configs = [
        f for f in ("agent.yaml", "agent.yml", "root_agent.yaml", "root_agent.yml")
        if (submission_dir / f).exists()
    ]
    if len(root_configs) == 0:
        sys.exit(
            "ERROR: no root agent config found. Expected one of "
            "agent.yaml / agent.yml / root_agent.yaml / root_agent.yml "
            f"directly inside {submission_dir}"
        )
    if len(root_configs) > 1:
        sys.exit(f"ERROR: multiple root configs found: {root_configs} — only one is allowed.")

    bad_ext_files = []
    total_size = 0
    for f in submission_dir.rglob("*"):
        if f.is_file():
            total_size += f.stat().st_size
            if f.suffix.lower() not in ALLOWED_EXTENSIONS:
                bad_ext_files.append(f.relative_to(submission_dir))

    if bad_ext_files:
        sys.exit(
            "ERROR: disallowed file extensions found in submission/:\n  "
            + "\n  ".join(str(f) for f in bad_ext_files)
        )

    if total_size > MAX_SUBMISSION_SIZE_BYTES:
        sys.exit(
            f"ERROR: submission exceeds 3 GiB limit "
            f"({total_size / (1024**3):.2f} GiB)"
        )

    print(f"  Root config: {root_configs[0]}")
    print(f"  Total size:  {total_size / (1024**2):.2f} MiB")
    print(f"  Files:       {sum(1 for f in submission_dir.rglob('*') if f.is_file())}")


def package(submission_dir: Path, output_path: Path) -> Path:
    if output_path.exists():
        output_path.unlink()

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(submission_dir.rglob("*")):
            if f.is_file():
                arcname = f.relative_to(submission_dir)
                zf.write(f, arcname)

    return output_path


def validate_zip(zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        total_size = sum(i.file_size for i in infos)
        assert total_size <= MAX_SUBMISSION_SIZE_BYTES, (
            f"Archive exceeds 3 GiB limit: {total_size}"
        )
        for info in infos:
            if not info.is_dir():
                ext = Path(info.filename).suffix.lower()
                assert ext in ALLOWED_EXTENSIONS, f"Disallowed file extension: {info.filename}"

        names = zf.namelist()
        has_root_config = any(
            n in ("agent.yaml", "agent.yml", "root_agent.yaml", "root_agent.yml")
            for n in names
        )
        assert has_root_config, "agent.yaml (or equivalent) not found at zip root!"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--submission-dir",
        type=Path,
        default=SUBMISSION_DIR,
        help="Directory whose contents become the zip root (default: ./submission)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "submission.zip",
        help="Output zip path (default: ./submission.zip)",
    )
    args = parser.parse_args()

    print(f"Validating {args.submission_dir} ...")
    validate_submission_dir(args.submission_dir)

    print(f"\nPackaging into {args.output} ...")
    zip_path = package(args.submission_dir, args.output)

    print("Validating packaged archive ...")
    validate_zip(zip_path)

    size_mib = zip_path.stat().st_size / (1024 * 1024)
    print(f"\nSuccess: {zip_path} ({size_mib:.2f} MiB)")


if __name__ == "__main__":
    main()