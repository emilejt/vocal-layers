"""Rung D: source separation of the rung C mixes into vocal stems, with HT-Demucs and Mel-Band RoFormer.

Self-contained on purpose (no vocal_layers import): the same file runs as the Kaggle GPU script.
  htdemucs     Demucs v4 hybrid transformer, `demucs` package, shifts=1, overlap 0.25
  melroformer  Mel-Band RoFormer vocals checkpoint by Kimberley Jensen, via `audio-separator` (which peak-normalises
               its output to 0.9; the features are level-invariant)
Resumable: stems already written are skipped.

Local:
  uv run scripts/3_scene/separate.py --model htdemucs --in-dir <generated_root>/medleyvox_v2_scene/C \
      --out-dir <generated_root>/medleyvox_v2_scene/D_htdemucs
  (melroformer: run it with the separate environment in external/envs/separation, ffmpeg from its bin/ on PATH)
Kaggle (no arguments, dataset with C.tar attached): both models, in parallel on two GPUs when there are two, then
  /kaggle/working/D_htdemucs.tar and D_melroformer.tar
"""

import argparse
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROFORMER_CKPT = "vocals_mel_band_roformer.ckpt"


def run_htdemucs(files, out_dir: Path, device: str):
    import soundfile as sf
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    model = get_model("htdemucs").to(device).eval()
    vi = model.sources.index("vocals")
    for f in files:
        x, sr = sf.read(f, dtype="float32", always_2d=True)
        assert sr == model.samplerate, (f, sr)
        with torch.no_grad():
            s = apply_model(
                model, torch.from_numpy(x.T.copy())[None].to(device), shifts=1, overlap=0.25, split=True, device=device
            )[0, vi]
        sf.write(out_dir / f"{Path(f).stem}.flac", s.cpu().numpy().T, sr, subtype="PCM_24")


def run_melroformer(files, out_dir: Path, model_dir: str):
    from audio_separator.separator import Separator

    sep = Separator(
        output_dir=str(out_dir), model_file_dir=model_dir, output_single_stem="Vocals", output_format="FLAC"
    )
    sep.load_model(model_filename=ROFORMER_CKPT)
    for f in files:
        out = sep.separate(str(f), {"Vocals": Path(f).stem})
        # audio-separator sanitises custom names (e.g. "__" -> "_"): rename back to the example id
        for o in out:
            o = Path(o) if Path(o).is_absolute() else out_dir / o
            if o.stem != Path(f).stem:
                o.rename(out_dir / f"{Path(f).stem}{o.suffix}")


def separate(model: str, in_dir: Path, out_dir: Path, device: str, model_dir: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    done = {p.stem for p in out_dir.glob("*.flac")}
    files = [f for f in sorted(in_dir.glob("*.flac")) if f.stem not in done]  # resumable
    print(f"{model}: {len(files)} files to do ({len(done)} already done) -> {out_dir}", flush=True)
    t0 = time.time()
    if model == "htdemucs":
        run_htdemucs(files, out_dir, device)
    else:
        run_melroformer(files, out_dir, model_dir)
    print(f"{model}: done in {(time.time() - t0) / 60:.1f} min", flush=True)


def kaggle_job():
    """Unpack C.tar from the attached dataset, run both models (in parallel on two GPUs if available), tar outputs."""
    import torch

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "demucs", "audio-separator[gpu]"], check=True)
    work = Path("/tmp/vl")
    work.mkdir(exist_ok=True)
    tars = list(Path("/kaggle/input").rglob("C.tar"))
    if tars:
        with tarfile.open(tars[0]) as t:
            t.extractall(work)
        in_dir = work / "C"
    else:  # Kaggle unpacks archives in datasets: use the C/ folder directly (read-only is fine)
        dirs = [d for d in Path("/kaggle/input").rglob("C") if d.is_dir() and any(d.glob("*.flac"))]
        assert len(dirs) == 1, (dirs, [str(p) for p in Path("/kaggle/input").rglob("*")][:20])
        in_dir = dirs[0]
    print("inputs:", len(list(in_dir.glob("*.flac"))), "| GPUs:", torch.cuda.device_count(), flush=True)
    me = Path(globals().get("__file__", "") or "/nonexistent")
    if torch.cuda.device_count() >= 2 and me.exists():  # one model per GPU, in parallel
        procs = [
            subprocess.Popen(
                [
                    sys.executable,
                    str(me),
                    "--model",
                    model,
                    "--in-dir",
                    str(in_dir),
                    "--out-dir",
                    str(work / f"D_{model}"),
                    "--device",
                    "cuda",
                ],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": str(k)},
            )
            for k, model in enumerate(("melroformer", "htdemucs"))
        ]
        for p in procs:
            p.wait()
            assert p.returncode == 0, p.args
    else:  # one GPU: one model after the other
        for model in ("htdemucs", "melroformer"):
            separate(model, in_dir, work / f"D_{model}", "cuda", "/tmp/audio-separator-models")
    for model in ("htdemucs", "melroformer"):
        d = work / f"D_{model}"
        print(model, "outputs:", len(list(d.glob("*.flac"))), flush=True)
        with tarfile.open(f"/kaggle/working/D_{model}.tar", "w") as t:
            t.add(d, arcname=f"D_{model}")


def main():
    if len(sys.argv) == 1 and Path("/kaggle/input").exists():
        return kaggle_job()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["htdemucs", "melroformer"], required=True)
    ap.add_argument("--in-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--model-dir", default="/tmp/audio-separator-models")
    a = ap.parse_args()
    separate(a.model, a.in_dir, a.out_dir, a.device, a.model_dir)


if __name__ == "__main__":
    main()
