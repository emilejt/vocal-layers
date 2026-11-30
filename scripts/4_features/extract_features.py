"""Window features for the detectors: hand-crafted features or WavLM Base+ embeddings, per 1 s window.

Each example is rendered to stereo first (rung A: vocal_layers.render, the same pan mode as on every rung; rungs B, C,
D: the files of render_scene.py / separate.py). Windows and their labels: vocal_layers.windows; features:
vocal_layers.features. Per-window metadata (META_COLS below) is stored with the features.

Run:
  uv run scripts/4_features/extract_features.py --what hand              # Cosacorr, spectral, echo, stereo
  uv run scripts/4_features/extract_features.py --what wavlm             # WavLM hidden states (~25-40 min, CPU)
  uv run scripts/4_features/extract_features.py --what hand --limit 20   # quick check
  uv run scripts/4_features/extract_features.py --what wavlm --rung C    # a realistic-scene rung
Outputs: <generated_root>/<version>_features/hand[_<rung>].npz (X, names, meta_*) and wavlm[_<rung>].npz (mean and std
of the hidden states per window for each kept layer, meta_*)
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

from vocal_layers import features as F
from vocal_layers import windows as W
from vocal_layers.config import SEED, VERSION, load_paths
from vocal_layers.render import Rendered, pan_rng, render_stereo

META_COLS = [
    "example_id",
    "split",
    "song_id",
    "condition",
    "method",
    "pair",
    "heldout",
    "singer_setup",
    "pan_mode",
    "layer_gain_db",
    "main_leak_db",
    "centre_s",
    "label",
    "l1",
    "l2",
    "label_frac",
    "level_db",
]


def rendered(row):
    if getattr(row, "scene_path", ""):  # rungs B/C/D: pre-rendered file + pan mode / layer gain from the scene table
        audio, sr = sf.read(row.scene_path, dtype="float32", always_2d=True)
        r = Rendered(audio.T, sr, row.scene_pan_mode, float(row.scene_layer_gain_db))
    else:
        r = render_stereo(row, pan_rng(row))
    st16 = librosa.resample(r.audio, orig_sr=r.sr, target_sr=F.ANALYSIS_SR).astype(np.float32)
    return st16, r


def window_meta(row, r: Rendered, duration_s: float):
    centres = W.window_centres(duration_s)
    wl = W.window_labels(row.labels_path, duration_s, centres, r.layer_gain_db)
    meta = pd.DataFrame(
        {
            "example_id": row.example_id,
            "split": row.split,
            "song_id": row.song_id,
            "condition": row.condition,
            "method": row.method,
            "pair": str(row.pair) == "True",
            "heldout": str(row.heldout) == "True",
            "singer_setup": row.singer_setup,
            "pan_mode": r.mode,
            "layer_gain_db": r.layer_gain_db,
            "main_leak_db": float(row.main_leak_db) if str(row.main_leak_db) not in ("", "nan") else np.nan,
            "centre_s": centres,
            **wl,
        }
    )
    return centres, meta


def hand_one(row):
    st16, r = rendered(row)
    L, R = st16
    centres, meta = window_meta(row, r, len(L) / F.ANALYSIS_SR)
    mid = (L + R) / 2
    xm, nm = F.mono_features(mid, centres)
    xd, nd = F.delay_features(mid, centres)
    xs, ns = F.stereo_features(L, R, centres)
    return np.concatenate([xm, xd, xs], 1), nm + nd + ns, meta


def run_hand(index: pd.DataFrame, workers: int):
    Xs, metas, names = [], [], None
    jobs = [SimpleNamespace(**r) for r in index.to_dict("records")]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for X, nm, meta in tqdm(ex.map(hand_one, jobs, chunksize=4), total=len(jobs)):
            Xs.append(X)
            metas.append(meta)
            names = nm
    return {"X": np.concatenate(Xs), "names": np.array(names)}, pd.concat(metas, ignore_index=True)


def run_wavlm(index: pd.DataFrame):
    import torch
    from transformers import WavLMModel

    model = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").eval()
    out = {f"L{l}_{s}": [] for l in F.WAVLM_LAYERS for s in ("mean", "std")}
    metas = []
    with torch.inference_mode():
        for row in tqdm([SimpleNamespace(**r) for r in index.to_dict("records")]):
            st16, r = rendered(row)
            x = F.agc(st16.mean(0))
            x = (x - x.mean()) / (x.std() + 1e-7)
            hs = model(torch.from_numpy(x)[None], output_hidden_states=True).hidden_states
            centres, meta = window_meta(row, r, len(x) / F.ANALYSIS_SR)
            t = (np.arange(hs[0].shape[1]) * 320 + 200) / F.ANALYSIS_SR  # frame centres (20 ms hop)
            for l in F.WAVLM_LAYERS:
                h = hs[l][0].numpy()
                mean, std = (
                    np.zeros((len(centres), h.shape[1]), np.float16),
                    np.zeros((len(centres), h.shape[1]), np.float16),
                )
                for k, c in enumerate(centres):
                    sel = (t >= c - W.WIN_S / 2) & (t < c + W.WIN_S / 2)
                    if sel.any():
                        mean[k], std[k] = h[sel].mean(0), h[sel].std(0)
                out[f"L{l}_mean"].append(mean)
                out[f"L{l}_std"].append(std)
            metas.append(meta)
    return {k: np.concatenate(v) for k, v in out.items()}, pd.concat(metas, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--what", choices=["hand", "wavlm"], required=True)
    parser.add_argument("--version", default=VERSION)
    parser.add_argument("--limit", type=int, default=None, help="only N examples (quick check)")
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--rung", default="A", help="A (clean) | B | C | D_htdemucs | D_melroformer [+ _fader]")
    args = parser.parse_args()

    paths = load_paths()
    index = pd.read_csv(paths["data_dir"] / f"{args.version}_index.csv", keep_default_na=False)
    if args.limit:
        k = max(args.limit // 4, 1)
        index = pd.concat([g.sample(min(len(g), k), random_state=SEED) for _, g in index.groupby("condition")])
    if args.rung != "A":
        # pan mode and layer gain of each example, from the render table of the same level placement
        placement = "_fader" if args.rung.endswith("_fader") else ""
        scene_csv = paths["data_dir"] / f"{args.version}_scene{placement}.csv"
        if args.limit and not scene_csv.exists():  # quick check after render_scene.py --limit with the same N
            scene_csv = scene_csv.with_name(f"{scene_csv.stem}_limit{args.limit}.csv")
        scene = pd.read_csv(scene_csv, keep_default_na=False)
        scene = scene.set_index("example_id").loc[index.example_id]
        rung_dir = paths["generated_root"] / f"{args.version}_scene" / args.rung
        index = index.assign(
            scene_path=[str(rung_dir / f"{e}.flac") for e in index.example_id],
            scene_pan_mode=scene.pan_mode.to_numpy(),
            scene_layer_gain_db=scene.layer_gain_db.to_numpy(),
        )
        missing = [q for q in index.scene_path if not Path(q).exists()]
        assert not missing, f"{len(missing)} rung {args.rung} files missing, e.g. {missing[:2]}"
    out_dir = paths["generated_root"] / f"{args.version}_features"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = (f"_{args.rung}" if args.rung != "A" else "") + (f"_limit{args.limit}" if args.limit else "")

    t0 = time.time()
    arrays, meta = run_hand(index, args.workers) if args.what == "hand" else run_wavlm(index)
    meta_arrays = {f"meta_{c}": meta[c].to_numpy() for c in META_COLS}
    path = out_dir / f"{args.what}{suffix}.npz"
    np.savez(path, **arrays, **meta_arrays)
    print(f"{len(meta)} windows from {len(index)} examples in {(time.time() - t0) / 60:.1f} min -> {path}")
    print(meta.groupby(["split", "l1"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
