"""List every track of every downloaded Cambridge-MT multitrack (real songs, the next stage of the project).

Not runnable yet: the Cambridge-MT multitracks have not been downloaded (by hand, into cambridge_root), and
data/cambridge/catalog.csv (artist / title / genre per project, from the library page) does not exist yet; without
it, artist and title are guessed from the folder names.
Cambridge-MT has no per-track metadata: stem, vocal role and layer hint (double, harmony) are guessed from the file
names by vocal_layers.cambridge.classify_track (weak labels).

Run:
  uv run scripts/1_data/build_manifest_cambridge.py
Output: data/manifest_cambridge.csv (one row per audio file)
"""

from pathlib import Path

import pandas as pd
import soundfile as sf
from tqdm import tqdm

from vocal_layers.cambridge import AUDIO_EXTENSIONS, LICENSE, classify_track
from vocal_layers.config import MANIFEST_COLUMNS, load_paths


def audio_files(song_dir: Path) -> list[Path]:
    return sorted(
        p
        for p in song_dir.rglob("*")
        if p.suffix.lower() in AUDIO_EXTENSIONS and "__MACOSX" not in p.parts and not p.name.startswith("._")
    )


def main() -> None:
    paths = load_paths()
    root = paths.get("cambridge_root")
    if root is None or not root.exists():
        raise SystemExit(f"Cambridge-MT folder not found: {root} (set cambridge_root in configs/paths.yaml)")
    song_dirs = sorted(p for p in root.iterdir() if p.is_dir() and audio_files(p))
    if not song_dirs:
        raise SystemExit(f"No project folders with audio found in {root}")

    cat_path = paths["data_dir"] / "cambridge" / "catalog.csv"
    catalog = {}
    if cat_path.exists():
        cat = pd.read_csv(cat_path, keep_default_na=False)
        cat = cat[cat.slug != ""].sort_values("kind", key=lambda k: ~k.str.startswith("Full"))
        catalog = cat.drop_duplicates("slug").set_index("slug").to_dict("index")
    else:
        print(f"Note: {cat_path} not found, artist/title guessed from folder names, genre left empty.")

    rows = []
    for song_dir in tqdm(song_dirs, desc="songs"):
        meta = catalog.get(song_dir.name, {})
        artist_guess, _, title_guess = song_dir.name.partition("_")
        for path in audio_files(song_dir):
            try:
                info = sf.info(str(path))
            except RuntimeError:  # unreadable / unsupported file
                info = None
            name_info = classify_track(path.name)
            rows.append(
                {
                    "song_id": song_dir.name,
                    "artist": meta.get("artist") or artist_guess,
                    "song": meta.get("title") or title_guess,
                    "genre": meta.get("genre", ""),
                    "stem": name_info["stem"],
                    "track_type": name_info["track_type"],
                    "stem_id": "",  # Cambridge-MT has no stem grouping
                    "track_id": path.stem,
                    "has_bleed": None,  # unknown: not annotated in Cambridge-MT
                    "path": str(path),
                    "exists": info is not None,
                    "sample_rate": info.samplerate if info else None,
                    "channels": info.channels if info else None,
                    "n_frames": info.frames if info else None,
                    "duration_s": info.duration if info else None,
                    "source": "cambridge-mt",
                    "license": LICENSE,
                    # Cambridge-only columns
                    "style": meta.get("style", ""),
                    "track_name": name_info["track_name"],
                    "layer_hint": name_info["layer_hint"],
                    "is_alt_take": name_info["is_alt_take"],
                    "rel_path": str(path.relative_to(song_dir)),
                }
            )

    df = pd.DataFrame(rows)
    df = df[MANIFEST_COLUMNS + [c for c in df.columns if c not in MANIFEST_COLUMNS]]
    out = paths["data_dir"] / "manifest_cambridge.csv"
    df.to_csv(out, index=False)

    vocals = df[(df.stem == "vocals") & ~df.is_alt_take]
    print(f"Wrote {len(df)} files from {df.song_id.nunique()} songs ({(~df.exists).sum()} unreadable) -> {out}")
    print(
        f"Vocal files: {len(vocals)}; songs with a named double: {vocals[vocals.layer_hint == 'double'].song_id.nunique()}"
        f", with a named harmony: {vocals[vocals.layer_hint == 'harmony'].song_id.nunique()}; "
        f"files the name rules did not recognise (stem 'other', check by hand): {(df.stem == 'other').sum()}"
    )


if __name__ == "__main__":
    main()
