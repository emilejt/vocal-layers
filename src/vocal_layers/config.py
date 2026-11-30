"""Project-wide settings: local paths (configs/paths.yaml), dataset version, seed, split, rung names."""

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PATHS_FILE = PROJECT_ROOT / "configs" / "paths.yaml"
SPLITS_CSV = PROJECT_ROOT / "configs" / "splits_medleyvox.csv"  # train / val / test per song (fixed, published)

VERSION = "medleyvox_v2"  # current dataset version (default of --version)
SEED = 0  # one seed for generation, pan modes, presets and accompaniment draws: rungs stay paired only with one seed

SCENE_RUNGS = ("B", "C", "D_melroformer", "D_htdemucs")  # realistic-scene rungs after rung A (clean)
FADER_RUNGS = ("B_fader", "C_fader", "D_melroformer_fader")  # level-placement check: layer level on the fader

# core columns shared by every manifest (data/manifest*.csv), in this order; extra columns follow
MANIFEST_COLUMNS = [
    "song_id",
    "artist",
    "song",
    "genre",
    "stem",
    "stem_id",
    "track_type",
    "track_id",
    "has_bleed",
    "path",
    "exists",
    "sample_rate",
    "channels",
    "n_frames",
    "duration_s",
    "source",
    "license",
]


def load_paths() -> dict:
    if not PATHS_FILE.exists():
        raise FileNotFoundError(
            f"{PATHS_FILE} not found. Copy configs/paths.example.yaml to configs/paths.yaml and set the dataset paths."
        )
    with open(PATHS_FILE, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    for key in ("data_dir", "outputs_dir"):
        p = Path(cfg[key])
        cfg[key] = p if p.is_absolute() else PROJECT_ROOT / p
        cfg[key].mkdir(parents=True, exist_ok=True)

    cfg["moisesdb_root"] = Path(cfg["moisesdb_root"])
    for key in ("cambridge_root", "medleyvox_root", "generated_root", "mixparams_csv"):  # optional
        if cfg.get(key):
            cfg[key] = Path(cfg[key])
    return cfg
