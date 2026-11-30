"""Accompaniment for the realistic-scene rungs C and D, from MoisesDB.

For every MoisesDB song with no bleed flag on a non-vocal track (bleed could hide a voice in a guitar mic): the sum
of its non-vocal tracks (one stereo file); the loudness of that accompaniment, of the lead vocals and of all vocals
(var_lead_db = lead minus accompaniment, the vocal-to-accompaniment level the scene samples); and a pool song, the
MedleyVox song it is assigned to (shuffled round-robin), so a held-out song's accompaniment is never heard in training.

Run:
  uv run scripts/3_scene/prepare_accompaniment.py              # all eligible songs (one-off, ~15-30 min)
  uv run scripts/3_scene/prepare_accompaniment.py --limit 5    # quick check
Outputs: <generated_root>/moisesdb_accomp/<song_id>.flac, data/moisesdb_accomp.csv
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyloudnorm as pyln
import soundfile as sf
from tqdm import tqdm

from vocal_layers.audio import SR
from vocal_layers.config import SEED, SPLITS_CSV, load_paths

LEAD_TYPES = ("lead_male_singer", "lead_female_singer")


def eligible_songs(manifest: pd.DataFrame) -> list[str]:
    nv = manifest[manifest.stem != "vocals"]
    clean = nv.groupby("song_id").has_bleed.apply(lambda s: bool((s.astype(str) == "False").all()))
    return sorted(clean[clean].index)


def stereo(path: str) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    assert sr == SR, (path, sr)
    return (np.repeat(x, 2, axis=1) if x.shape[1] == 1 else x[:, :2]).T


def mix(paths: list[str]) -> np.ndarray | None:
    if not paths:
        return None
    out = None  # accumulate one track at a time (a song has up to ~20 tracks; keeps memory low)
    for p in paths:
        x = stereo(p)
        if out is None:
            out = x
            continue
        n = max(out.shape[1], x.shape[1])
        out = np.pad(out, [(0, 0), (0, n - out.shape[1])])
        out[:, : x.shape[1]] += x
    return out


def lufs(x: np.ndarray | None) -> float:
    if x is None or not np.any(x):
        return np.nan
    v = pyln.Meter(SR).integrated_loudness(x.T.astype(np.float64))
    return float(v) if np.isfinite(v) else np.nan


def accompaniment_row(job) -> dict:
    """Write one song's accompaniment and return its row of moisesdb_accomp.csv."""
    song_id, tracks, out_path = job
    acc = mix(tracks[tracks.stem != "vocals"].path.tolist())
    lead = mix(tracks[tracks.track_type.isin(LEAD_TYPES)].path.tolist())
    vocals = mix(tracks[tracks.stem == "vocals"].path.tolist())
    peak = float(np.abs(acc).max())
    sf.write(out_path, (acc / max(peak, 1.0)).T, SR, subtype="PCM_24")  # only scaled down if it would clip
    la, ll, lv = (
        lufs(acc / max(peak, 1.0)),
        lufs(lead / max(peak, 1.0) if lead is not None else None),
        lufs(vocals / max(peak, 1.0) if vocals is not None else None),
    )
    return {
        "song_id": song_id,
        "genre": tracks.genre.iloc[0],
        "duration_s": acc.shape[1] / SR,
        "stems": ";".join(sorted(tracks[tracks.stem != "vocals"].stem.unique())),
        "lufs_acc": la,
        "lufs_lead": ll,
        "lufs_vocals": lv,
        "var_lead_db": ll - la,
        "var_vocals_db": lv - la,
        "path": str(out_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    paths = load_paths()
    manifest = pd.read_csv(paths["data_dir"] / "manifest.csv", keep_default_na=False)
    songs = eligible_songs(manifest)
    if args.limit:
        songs = songs[: args.limit]
    out_dir = paths["generated_root"] / "moisesdb_accomp"
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(s, manifest[manifest.song_id == s], out_dir / f"{s}.flac") for s in songs]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = list(tqdm(ex.map(accompaniment_row, jobs), total=len(jobs)))
    df = pd.DataFrame(rows)

    # pool assignment: shuffled round-robin over the MedleyVox songs (fixed seed)
    mv_songs = sorted(pd.read_csv(SPLITS_CSV).song_id)
    order = np.random.default_rng(SEED).permutation(len(df))
    df["pool_song"] = ""
    for k, i in enumerate(order):
        df.loc[i, "pool_song"] = mv_songs[k % len(mv_songs)]
    df["license"] = "CC BY-NC-SA 4.0 (non-commercial research only)"
    suffix = f"_limit{args.limit}" if args.limit else ""
    df.to_csv(paths["data_dir"] / f"moisesdb_accomp{suffix}.csv", index=False)

    print(f"Wrote {len(df)} accompaniments -> {out_dir}")
    print("lead vocal vs accompaniment (dB):", df.var_lead_db.describe().round(1).to_dict())
    print("all vocals vs accompaniment (dB):", df.var_vocals_db.describe().round(1).to_dict())
    print("songs per pool:", df.pool_song.value_counts().describe()[["min", "max"]].to_dict())


if __name__ == "__main__":
    main()
