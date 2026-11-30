"""Run scripts/3_scene/separate.py on a free Kaggle GPU for rung D (both separators).

  push    tar the rung C files into a private Kaggle dataset <user>/vl-scene-c (created, or a new version) and stage
          the kernel (separate.py + metadata); Kaggle needs a few minutes to process the dataset, so the kernel is
          then pushed by hand with the printed `kaggle kernels push` command
  status  kernel status
  fetch   download D_htdemucs.tar / D_melroformer.tar and unpack them into <generated_root>/<version>_scene/
          (an existing D folder is never overwritten)
--suffix _fader: input C_fader, dataset vl-scene-c-fader, outputs D_<model>_fader.

Needs the Kaggle CLI (`uv tool install kaggle --with six`), the API token in ~/.kaggle/access_token and kaggle_user
in configs/paths.yaml. The data is CC BY-NC-SA (non-commercial): keep the dataset private and delete it once the run
is confirmed (`kaggle datasets delete <user>/vl-scene-c`).

Run:
  uv run scripts/3_scene/kaggle_separate.py push [--suffix _fader]
  uv run scripts/3_scene/kaggle_separate.py status
  uv run scripts/3_scene/kaggle_separate.py fetch [--suffix _fader]
"""

import argparse
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

from vocal_layers.config import VERSION, load_paths

DATASET, KERNEL = "vl-scene-c", "vl-separate"


def kaggle(*args) -> str:
    """Run the Kaggle CLI, show its output, stop on an error."""
    r = subprocess.run(
        ["kaggle", *args], check=False, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    print((r.stdout or "").strip()[-2000:], (r.stderr or "").strip()[-2000:])
    if r.returncode != 0:
        raise SystemExit(f"`kaggle {' '.join(args)}` failed (exit code {r.returncode})")
    return r.stdout or ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["push", "status", "fetch"])
    ap.add_argument("--version", default=VERSION)
    ap.add_argument("--suffix", default="", help="rung variant, e.g. _fader: reads C<suffix>, writes D_<model><suffix>")
    a = ap.parse_args()
    paths = load_paths()
    user = paths["kaggle_user"]
    dataset = DATASET + a.suffix.replace("_", "-")
    scene = paths["generated_root"] / f"{a.version}_scene"
    stage = paths["generated_root"] / "kaggle_stage"

    if a.action == "push":
        ds = stage / "dataset"
        ds.mkdir(parents=True, exist_ok=True)
        files = sorted((scene / f"C{a.suffix}").glob("*.flac"))
        print(f"tar {len(files)} rung C{a.suffix} files ...")
        with tarfile.open(ds / "C.tar", "w") as t:  # FLAC is already compressed: plain tar
            for f in files:
                t.add(f, arcname=f"C/{f.name}")  # always C/ inside: the kernel script stays the same
        (ds / "dataset-metadata.json").write_text(
            json.dumps({"title": dataset, "id": f"{user}/{dataset}", "licenses": [{"name": "other"}]})
        )
        listed = kaggle("datasets", "list", "--mine", "-s", dataset, "--csv")
        exists = f"{user}/{dataset}" in [c.strip() for c in listed.replace(",", " ").split()]
        if exists:
            kaggle("datasets", "version", "-p", str(ds), "-m", "new rung C render")
        else:
            kaggle("datasets", "create", "-p", str(ds))  # private by default
        kd = stage / "kernel"
        kd.mkdir(parents=True, exist_ok=True)
        shutil.copy(Path(__file__).with_name("separate.py"), kd / "separate.py")
        (kd / "kernel-metadata.json").write_text(
            json.dumps(
                {
                    "id": f"{user}/{KERNEL}",
                    "title": KERNEL,
                    "code_file": "separate.py",
                    "language": "python",
                    "kernel_type": "script",
                    "is_private": True,
                    "enable_gpu": True,
                    "enable_internet": True,
                    "dataset_sources": [f"{user}/{dataset}"],
                    "competition_sources": [],
                    "kernel_sources": [],
                }
            )
        )
        print(f"Dataset uploaded. In a few minutes (once Kaggle has processed it): kaggle kernels push -p {kd}")
    elif a.action == "status":
        kaggle("kernels", "status", f"{user}/{KERNEL}")
    else:
        dl = stage / "output"
        dl.mkdir(parents=True, exist_ok=True)
        kaggle("kernels", "output", f"{user}/{KERNEL}", "-p", str(dl), "--force")
        for model in ("htdemucs", "melroformer"):
            tf, dest = dl / f"D_{model}.tar", scene / f"D_{model}{a.suffix}"
            if not tf.exists():
                print("missing", tf)
                continue
            if dest.exists() and any(dest.iterdir()):
                print("exists, not overwritten:", dest)
                continue
            tmp = dl / "unpacked"
            shutil.rmtree(tmp, ignore_errors=True)
            with tarfile.open(tf) as t:
                t.extractall(tmp, filter="data")
            shutil.move(str(tmp / f"D_{model}"), dest)
            print(model, len(list(dest.glob("*.flac"))), "stems ->", dest)


if __name__ == "__main__":
    main()
