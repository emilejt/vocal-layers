"""List every track of every MoisesDB song: one row per track, with its stem, track type, bleed flag and license.

Read by scripts/3_scene/prepare_accompaniment.py (MoisesDB is the accompaniment source of the realistic scene).

Run:
  uv run scripts/1_data/build_manifest_moisesdb.py
Output: data/manifest.csv
"""

import json

import pandas as pd
import soundfile as sf
from tqdm import tqdm

from vocal_layers.config import MANIFEST_COLUMNS, load_paths

LICENSE = "CC BY-NC-SA 4.0 (non-commercial research only)"


def main() -> None:
    paths = load_paths()
    root = paths["moisesdb_root"] / paths["moisesdb_provider"]
    songs = sorted(p for p in root.iterdir() if (p / "data.json").exists())
    if not songs:
        raise SystemExit(f"No song folders with data.json found in {root}")

    rows = []
    for song_dir in tqdm(songs, desc="songs"):
        data = json.loads((song_dir / "data.json").read_text(encoding="utf-8"))
        for stem in data.get("stems", []):
            stem_name = stem["stemName"]
            for track in stem.get("tracks", []):
                path = song_dir / stem_name / f"{track['id']}.{track['extension']}"
                info = sf.info(str(path)) if path.exists() else None
                rows.append(
                    {
                        "song_id": song_dir.name,
                        "artist": data.get("artist", ""),
                        "song": data.get("song", ""),
                        "genre": data.get("genre", ""),
                        "stem": stem_name,
                        # a song can list the same stemName twice (e.g. two "vocals" entries);
                        # stem_id tells those entries apart
                        "stem_id": stem.get("id", ""),
                        "track_type": track.get("trackType", ""),
                        "track_id": track["id"],
                        "has_bleed": track.get("has_bleed", False),
                        "path": str(path),
                        "exists": info is not None,
                        "sample_rate": info.samplerate if info else None,
                        "channels": info.channels if info else None,
                        "n_frames": info.frames if info else None,
                        "duration_s": info.duration if info else None,
                        "source": "moisesdb",
                        "license": LICENSE,
                    }
                )

    df = pd.DataFrame(rows)[MANIFEST_COLUMNS]
    out = paths["data_dir"] / "manifest.csv"
    df.to_csv(out, index=False)
    print(
        f"Wrote {len(df)} tracks from {df.song_id.nunique()} songs ({(~df.exists).sum()} audio files missing) -> {out}"
    )


if __name__ == "__main__":
    main()
