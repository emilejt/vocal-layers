"""Freeze a confirmed run: copy its text and image results from outputs/baselines/<run>/ (untracked) to
results/<run>/ (committed), with a FROZEN.json (date, git commit, uncommitted changes, file list).

Which files are copied for each kind of run: results/README.md. Audio is never copied. Files written into
results/<run>/ by hand (listening_notes.md) are kept on --force.

Run:
  uv run scripts/freeze_results.py --run medleyvox_v2_v1
  uv run scripts/freeze_results.py --run medleyvox_v1_v0 --predictions wavlm wavlm_stereo
"""

import argparse
import datetime as dt
import json
import shutil
import subprocess

import pandas as pd

from vocal_layers.config import PROJECT_ROOT, load_paths

AUDIO = {".wav", ".flac", ".mp3", ".aif", ".aiff", ".ogg", ".m4a"}
PATTERNS = (
    "results.md",
    "metrics_*.csv",
    "confusion*.csv",
    "timelines/*.png",
    "ladder*.md",
    "ladder_*.csv",
    "level_shift.md",
    "level_shift.csv",
    "level_bins.csv",
    "compressor_lift.csv",
    "wavlm_layers.md",
    "wavlm_layers.csv",
    "wavlm_layer_per_run.csv",
    "echo_test.md",
    "echo_test.csv",
    "echo_test_summary.csv",
    "mixparams.md",
)
ANALYSES = ("_level_shift", "_wavlm_layers", "_echo_test")  # runs named <version><suffix>
ENTRIES = ("results.md", "ladder.md", "level_shift.md", "wavlm_layers.md", "echo_test.md", "mixparams.md")


def dataset_version(run: str) -> str | None:
    """medleyvox_v2_v1 -> medleyvox_v2; scene runs and analyses carry the version first; mixparams has none."""
    if run == "mixparams":
        return None
    if "_scene_" in run:
        return run.split("_scene_")[0]
    for a in ANALYSES:
        if run.endswith(a):
            return run.removesuffix(a)
    return run.rsplit("_", 1)[0]


def git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def read_text_any(path) -> str:
    """Checklists edited in Excel on Windows come back as cp1252."""
    raw = path.read_bytes()
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="folder name in outputs/baselines/, e.g. medleyvox_v2_v1")
    parser.add_argument("--predictions", nargs="*", default=["wavlm"], help="models whose test predictions to keep")
    parser.add_argument("--force", action="store_true", help="overwrite an existing results/<run>/")
    args = parser.parse_args()

    paths = load_paths()
    src = paths["outputs_dir"] / "baselines" / args.run
    dst = PROJECT_ROOT / "results" / args.run
    version = dataset_version(args.run)
    entry = next((src / f for f in ENTRIES if (src / f).exists()), None)
    if entry is None:
        raise SystemExit(f"none of {', '.join(ENTRIES)} in {src}")
    if dst.exists() and not args.force:
        raise SystemExit(f"{dst} exists already; pass --force to overwrite the copied files")

    files = [p for pat in PATTERNS for p in sorted(src.glob(pat))]
    files += [
        src / f"predictions_test_{m}.csv" for m in args.predictions if (src / f"predictions_test_{m}.csv").exists()
    ]
    copied = []
    for p in files:
        if p.suffix.lower() in AUDIO:
            raise SystemExit(f"refusing to copy audio: {p}")
        out = dst / p.relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, out)
        copied.append(str(out.relative_to(dst)).replace("\\", "/"))

    settings = paths["data_dir"] / f"{version}_settings.json"
    if settings.exists():
        shutil.copy2(settings, dst / "dataset_settings.json")
        copied.append("dataset_settings.json")
    if args.run == f"{version}_ladder":  # scene settings per example, without local paths
        for name, table in (
            ("scene_table.csv", f"{version}_scene.csv"),
            ("moisesdb_accomp.csv", "moisesdb_accomp.csv"),
        ):
            t = pd.read_csv(paths["data_dir"] / table, keep_default_na=False)
            t.drop(columns=[c for c in t.columns if "path" in c]).to_csv(dst / name, index=False)
            copied.append(name)
    # the dataset's listening checklist, once per dataset run (scene runs and analyses would only repeat it)
    checklist = paths["outputs_dir"] / "previews" / str(version) / "previews.csv"
    derived = version is None or "_scene_" in args.run or args.run.endswith(ANALYSES)
    if checklist.exists() and not derived:
        (dst / "previews_checklist.csv").write_text(read_text_any(checklist), encoding="utf-8")
        copied.append("previews_checklist.csv")

    commit = git("rev-parse", "--short", "HEAD")
    info = {
        "run": args.run,
        "dataset_version": version,
        "frozen_on": dt.date.today().isoformat(),
        "git_commit_at_freeze": commit or "unknown (not a git repo)",
        "uncommitted_changes_at_freeze": bool(git("status", "--porcelain", "--", "src", "scripts", "pyproject.toml")),
        "results_written_on": dt.datetime.fromtimestamp(entry.stat().st_mtime).isoformat(timespec="minutes"),
        "source": src.relative_to(PROJECT_ROOT).as_posix() if src.is_relative_to(PROJECT_ROOT) else src.name,
        "files": copied,
    }
    (dst / "FROZEN.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Froze {len(copied)} files -> {dst} (commit {info['git_commit_at_freeze']})")
    if info["uncommitted_changes_at_freeze"]:
        print("Warning: src/ or scripts/ had uncommitted changes; commit them so the frozen run can be reproduced.")


if __name__ == "__main__":
    main()
