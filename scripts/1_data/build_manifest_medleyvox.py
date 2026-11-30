"""List every MedleyVox file and segment, joined with the official segment configs and the MedleyDB metadata.

Expected layout (category = unison | duet | rest):
  <medleyvox_root>/<category>/<song>/seg_N/gt/<RAW track> - seg_N.wav   one isolated voice
  <medleyvox_root>/<category>/<song>/seg_N/mix/<song> - seg_N.wav       sum of the gt files
The audio carries no labels: the MedleyVox segment configs (main / other vocals, singers, gain_adjustment, position
in the song) and the MedleyDB metadata (has_bleed, instrument per RAW track) are downloaded once, at pinned commits,
into data/medleyvox/meta/ (needs internet the first time).

Run:
  uv run scripts/1_data/build_manifest_medleyvox.py
Outputs:
  data/manifest_medleyvox.csv   one row per audio file (gt + mix)
  data/medleyvox_segments.csv   one row per segment (the generator's input)
"""

import json
import re
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd
import soundfile as sf
import yaml
from tqdm import tqdm

from vocal_layers.config import MANIFEST_COLUMNS, load_paths

LICENSE = "CC BY-NC-SA 4.0 (MedleyVox / MedleyDB, non-commercial research only)"
CATEGORIES = ("unison", "duet", "rest")
TYPE_TO_FOLDER = {"unison": "unison", "duet": "duet", "main_vs_rest": "rest"}

MEDLEYVOX_CONFIG_URL = (
    "https://raw.githubusercontent.com/jeonchangbin49/MedleyVox/a185cd5eb4f1306600afba474acf04ea7bd6f3c7/"
    "testset/testset_config/{version_dir}/{song}.json"
)
CONFIG_DIRS = {"V1": "V1_rest_vocals_only_config", "V2": "V2_vocals_only_config"}
MEDLEYDB_META_URL = (
    "https://raw.githubusercontent.com/marl/medleydb/537bb7bad0601fc58e4fff8404f71658b86ef60e/"
    "medleydb/data/Metadata/{song}_METADATA.yaml"
)


def _get(url: str) -> str | None:
    req = urllib.request.Request(url, headers={"User-Agent": "vocal-layers-research"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


def fetch_metadata(songs: list[str], meta_dir: Path) -> None:
    """Download the segment config and MedleyDB metadata of each song, unless already cached."""
    (meta_dir / "configs").mkdir(parents=True, exist_ok=True)
    (meta_dir / "medleydb").mkdir(parents=True, exist_ok=True)
    for song in tqdm(songs, desc="metadata"):
        cfg_path = meta_dir / "configs" / f"{song}.json"
        if not cfg_path.exists():
            for version, version_dir in CONFIG_DIRS.items():
                text = _get(MEDLEYVOX_CONFIG_URL.format(version_dir=version_dir, song=song))
                if text is not None:
                    cfg_path.write_text(
                        json.dumps({"medleydb_version": version, "segments": json.loads(text)}, indent=1),
                        encoding="utf-8",
                    )
                    break
        meta_path = meta_dir / "medleydb" / f"{song}_METADATA.yaml"
        if not meta_path.exists():
            text = _get(MEDLEYDB_META_URL.format(song=song))
            if text is not None:
                meta_path.write_text(text, encoding="utf-8")


def raw_instruments(meta: dict) -> dict[str, str]:
    """RAW track id (e.g. 'Song_RAW_06_01') -> MedleyDB instrument label ('female singer', ...)."""
    out = {}
    for stem in (meta.get("stems") or {}).values():
        for raw in (stem.get("raw") or {}).values():
            out[Path(raw["filename"]).stem] = raw.get("instrument", "")
    return out


def audio_info(path: Path) -> dict:
    info = sf.info(str(path))
    return {
        "exists": True,
        "sample_rate": info.samplerate,
        "channels": info.channels,
        "n_frames": info.frames,
        "duration_s": info.duration,
    }


def main() -> None:
    paths = load_paths()
    root = paths.get("medleyvox_root")
    if root is None or not all((root / c).exists() for c in CATEGORIES):
        raise SystemExit(
            f"MedleyVox not found at {root}: set medleyvox_root in configs/paths.yaml "
            "(the folder that contains duet/, rest/, unison/)."
        )
    meta_dir = paths["data_dir"] / "medleyvox" / "meta"
    songs = sorted({p.name for c in CATEGORIES for p in (root / c).iterdir() if p.is_dir()})
    fetch_metadata(songs, meta_dir)

    configs, metas = {}, {}
    for song in songs:
        cfg_path = meta_dir / "configs" / f"{song}.json"
        meta_path = meta_dir / "medleydb" / f"{song}_METADATA.yaml"
        if cfg_path.exists():
            configs[song] = json.loads(cfg_path.read_text(encoding="utf-8"))
        if meta_path.exists():
            metas[song] = yaml.safe_load(meta_path.read_text(encoding="utf-8"))

    file_rows, seg_rows = [], []
    for category in CATEGORIES:
        for seg_dir in tqdm(sorted((root / category).glob("*/seg_*")), desc=category):
            song, seg = seg_dir.parent.name, seg_dir.name
            seg_id = f"{category}/{song}/{seg}"
            meta = metas.get(song, {})
            instruments = raw_instruments(meta)
            cfg = configs.get(song, {}).get("segments", {}).get(seg, {})
            if cfg and TYPE_TO_FOLDER.get(cfg.get("type")) != category:
                print(f"WARNING {seg_id}: config type '{cfg.get('type')}' does not match the folder")
            song_cols = {
                "song_id": song,
                "artist": meta.get("artist", song.split("_")[0]),
                "song": meta.get("title", song.partition("_")[2]),
                "genre": meta.get("genre", ""),
                "has_bleed": {"yes": True, "no": False}.get(meta.get("has_bleed")),  # song-level flag in MedleyDB
            }
            seg_cols = {
                "segment_id": seg_id,
                "category": category,
                "num_of_voices": cfg.get("num_of_voices"),
                "num_of_singers": cfg.get("num_of_singers"),
                "seg_start_s": cfg.get("start_sec"),  # position in the original MedleyDB song
                "seg_end_s": cfg.get("end_sec"),
                "medleydb_version": configs.get(song, {}).get("medleydb_version", ""),
            }

            gt_ids, stems = [], []
            for path in sorted((seg_dir / "gt").glob("*.wav")):
                raw_id = path.stem.rsplit(" - ", 1)[0]  # 'Song_RAW_06_01 - seg_3' -> 'Song_RAW_06_01'
                m = re.search(r"_RAW_(\d+)_(\d+)$", raw_id)
                gt_ids.append(raw_id)
                stems.append(m.group(1) if m else "")
                file_rows.append(
                    {
                        **song_cols,
                        "stem": "vocals",
                        "stem_id": f"S{m.group(1)}" if m else "",  # MedleyDB stem: RAW tracks of one stem = same part
                        "track_type": instruments.get(raw_id, ""),
                        "track_id": raw_id,
                        "path": str(path),
                        **audio_info(path),
                        "source": "medleyvox",
                        "license": LICENSE,
                        **seg_cols,
                        "role": "main" if raw_id == cfg.get("main_vocal") else ("other" if cfg else ""),
                        "gain_db": cfg.get("gain_adjustment", {}).get(raw_id),
                    }
                )

            mixes = sorted((seg_dir / "mix").glob("*.wav"))
            for path in mixes:
                file_rows.append(
                    {
                        **song_cols,
                        "stem": "vocal_mix",
                        "stem_id": "",
                        "track_type": "vocal_mix",
                        "track_id": path.stem,
                        "path": str(path),
                        **audio_info(path),
                        "source": "medleyvox",
                        "license": LICENSE,
                        **seg_cols,
                        "role": "mix",
                        "gain_db": None,
                    }
                )

            n_stems = len(set(stems))
            seg_rows.append(
                {
                    **seg_cols,
                    "song_id": song,
                    "genre": song_cols["genre"],
                    "has_bleed": song_cols["has_bleed"],
                    "n_gt": len(gt_ids),
                    "singer_setup": {1: "same_singer", None: ""}.get(cfg.get("num_of_singers"), "different_singers"),
                    # RAW tracks from one MedleyDB stem = takes of the same part (e.g. a singer double-tracking)
                    "stem_sharing": "all_same_stem"
                    if n_stems == 1
                    else ("some_shared" if n_stems < len(stems) else "all_different"),
                    "duration_s": sf.info(str(mixes[0])).duration if mixes else None,
                    "main_vocal": cfg.get("main_vocal", ""),
                    "other_vocals": ";".join(cfg.get("other_vocals", [])),
                    "gt_tracks": ";".join(gt_ids),
                    "gt_instruments": ";".join(instruments.get(g, "?") for g in gt_ids),
                    "mix_path": str(mixes[0]) if mixes else "",
                    "has_config": bool(cfg),
                }
            )

    files = pd.DataFrame(file_rows)
    files = files[MANIFEST_COLUMNS + [c for c in files.columns if c not in MANIFEST_COLUMNS]]
    segs = pd.DataFrame(seg_rows)
    files.to_csv(paths["data_dir"] / "manifest_medleyvox.csv", index=False)
    segs.to_csv(paths["data_dir"] / "medleyvox_segments.csv", index=False)

    listed = {
        f"{TYPE_TO_FOLDER.get(s['type'], s['type'])}/{song}/{k}"
        for song, c in configs.items()
        for k, s in c["segments"].items()
    }
    missing = sorted(listed - set(segs.segment_id))
    print(f"Wrote {len(files)} files / {len(segs)} segments from {segs.song_id.nunique()} songs -> {paths['data_dir']}")
    print(
        f"Configs for {len(configs)}/{len(songs)} songs, MedleyDB metadata for {len(metas)}/{len(songs)}; "
        f"segments without a config: {(~segs.has_config).sum()}; in the configs but not on disk: {len(missing)}"
    )


if __name__ == "__main__":
    main()
