"""Generate timeline-labelled examples from MedleyVox isolated takes.

Every example = a main take + an added layer (or a mirrored pair of layers) switched on and off in pauses between
phrases; each region gets a timeline label and the two-level labels of vocal_layers.labels. Conditions and
ranges: vocal_layers.conditions. Real doubles: unison segments, unison vs octave from vocal_layers.pitch. Takes from
MedleyDB bleed songs never give singles: their unison segments are real doubles with the layer always on, and the
rest of the timeline is 'ignore'. Each take's leakage is recorded (main_leak_db, layer_leak_db). Per take (or pair of
takes) only non-overlapping segments are used. Split by song: configs/splits_medleyvox.csv.

Run:
  uv run scripts/2_generate/generate_medleyvox.py --limit 5 --version medleyvox_test   # quick check
  uv run scripts/2_generate/generate_medleyvox.py                                      # full run
Outputs:
  <generated_root>/<version>/<split>/<example_id>/  mix.flac (what the detector hears, mono), main.flac, layer.flac,
                                                    layer2.flac (second layer of a pair), labels.csv, labels_audacity.txt
  data/<version>_index.csv (one row per example), data/<version>_regions.csv (one row per region),
  data/<version>_settings.json (every generator constant)
"""

import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from vocal_layers import conditions as C
from vocal_layers import pitch as P
from vocal_layers.audio import load_audio, save_audio, to_mono
from vocal_layers.config import SEED, SPLITS_CSV, VERSION, load_paths
from vocal_layers.labels import level1, level2
from vocal_layers.timeline import (
    HOP_S,
    Region,
    activity,
    frame_db,
    frames_to_regions,
    shift_frames,
    write_audacity_labels,
    write_regions_csv,
)

MIN_DURATION_S = 1.5
TARGET_ACTIVE_DB = -20.0  # loudness of the mix while singing
PEAK_MAX = 0.98
TAPE_SHARE = 1 / 3  # share of single sources that also get a held-out tape-style ADT example


# ---------------------------------------------------------------------------- tables


def non_overlapping(rows: pd.DataFrame) -> pd.DataFrame:
    """Greedy: keep segments (sorted by start) that do not overlap a kept one in song time."""
    keep, last_end = [], -np.inf
    for i, r in rows.sort_values(["seg_start_s", "seg_end_s"]).iterrows():
        if r.seg_start_s >= last_end - 1e-6:
            keep.append(i)
            last_end = r.seg_end_s
    return rows.loc[keep]


def single_pool(man: pd.DataFrame) -> pd.DataFrame:
    """Every clean isolated take (main and other voices, any category), one row per non-overlapping segment."""
    g = man[(man.role != "mix") & man.exists & ~man.has_bleed & (man.duration_s >= MIN_DURATION_S)]
    return pd.concat([non_overlapping(rows) for _, rows in g.groupby("track_id")]).reset_index(drop=True)


def real_pool(seg: pd.DataFrame, man: pd.DataFrame) -> pd.DataFrame:
    """Unison segments (same and different singers), non-overlapping per pair of takes."""
    u = seg[(seg.category == "unison") & (seg.n_gt == 2) & (seg.duration_s >= MIN_DURATION_S)].copy()
    u["pair"] = u.gt_tracks.map(lambda s: ";".join(sorted(s.split(";"))))
    u = pd.concat([non_overlapping(rows) for _, rows in u.groupby("pair")]).reset_index(drop=True)
    gt = man[man.role != "mix"].set_index(["segment_id", "track_id"])
    u["main_path"] = [gt.loc[(r.segment_id, r.main_vocal), "path"] for r in u.itertuples()]
    u["other_path"] = [gt.loc[(r.segment_id, r.other_vocals), "path"] for r in u.itertuples()]
    u["main_type"] = [gt.loc[(r.segment_id, r.main_vocal), "track_type"] for r in u.itertuples()]
    return u


# ---------------------------------------------------------------------------- helpers


def short_track(track_id: str, song_id: str) -> str:
    return track_id[len(song_id) + 1 :] if track_id.startswith(song_id + "_") else track_id


def seg_tag(segment_id: str) -> str:
    cat, _, seg = segment_id.split("/")
    return f"{cat}-{seg.replace('_', '')}"


def load_mono(path: str) -> tuple[np.ndarray, int]:
    a, sr = load_audio(path)
    return to_mono(a).astype(np.float32), sr


def leak_db(x: np.ndarray, sr: int, act: np.ndarray) -> float:
    """Median level while the singer is silent minus median level while singing (higher = more leakage)."""
    db = frame_db(x, sr)[: len(act)]
    if act.all() or not act.any():
        return float("nan")
    return round(float(np.median(db[~act]) - np.median(db[act])), 1)


def assemble(
    main: np.ndarray,
    sr: int,
    main_act: np.ndarray,
    layers: list[np.ndarray],
    layer_act: np.ndarray | None,
    rng: np.random.Generator,
    always_on: bool,
    bleed: bool,
):
    """Gate the layer(s) with one shared on/off plan, build frame labels ('DOUBLE' placeholder), normalise."""
    n = len(main_act)
    labels = np.full(n, "silence", dtype=object)
    if not layers:
        layer_on = np.zeros(n, bool)
    else:
        on = C.switch_plan(main_act | layer_act, rng, always_on=always_on)
        env = C.gate_envelope(on, len(main), sr)
        layers = [l * env for l in layers]
        layer_on = layer_act & on
    labels[main_act ^ layer_on] = "single"
    labels[main_act & layer_on] = "DOUBLE"
    if bleed:
        labels[labels != "DOUBLE"] = "ignore"
    regions = frames_to_regions(labels)

    mix = main + sum(layers) if layers else main
    gain = 10 ** ((TARGET_ACTIVE_DB - C.active_rms_db(mix, sr, main_act | layer_on)) / 20)
    gain = min(gain, PEAK_MAX / (np.max(np.abs(mix)) + 1e-9))
    return main * gain, [l * gain for l in layers], regions, float(gain)


def write_example(out_dir: Path, sr: int, main: np.ndarray, layers: list[np.ndarray], regions: list[Region]) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"mix_path": out_dir / "mix.flac", "main_path": "", "layer_path": "", "layer2_path": ""}
    if not layers:
        save_audio(paths["mix_path"], main, sr)
        paths["main_path"] = paths["mix_path"]
    else:
        save_audio(paths["mix_path"], main + sum(layers), sr)
        save_audio(out_dir / "main.flac", main, sr)
        paths["main_path"] = out_dir / "main.flac"
        for k, l in enumerate(layers):
            name = "layer.flac" if k == 0 else f"layer{k + 1}.flac"
            save_audio(out_dir / name, l, sr)
            paths["layer_path" if k == 0 else f"layer{k + 1}_path"] = out_dir / name
    write_regions_csv(out_dir / "labels.csv", regions)
    write_audacity_labels(out_dir / "labels_audacity.txt", regions)
    paths["labels_path"] = out_dir / "labels.csv"
    return {k: str(v) if v else "" for k, v in paths.items()}


def index_row(ex_id, cond, method, pair, source: dict, layer_track, ex_seed, params, gain, regions, paths) -> dict:
    """One row of data/<version>_index.csv; source = the columns shared by every example of one source take."""
    return {
        "example_id": ex_id,
        "condition": cond,
        "method": method,
        "pair": pair,
        "heldout": method == "tape",
        **source,
        "layer_track": layer_track,
        "seed": ex_seed,
        "params": json.dumps(params, sort_keys=True),
        "gain": round(gain, 4),
        **summary_cols(regions),
        **paths,
    }


def summary_cols(regions: list[Region]) -> dict:
    total = sum(r.end_s - r.start_s for r in regions) or 1.0
    frac = {}
    for r in regions:
        k = level1(r.label, r.params)
        frac[k] = frac.get(k, 0.0) + (r.end_s - r.start_s) / total
    return {
        "doubled_frac": round(frac.get("yes", 0), 3),
        "not_doubled_frac": round(frac.get("no", 0), 3),
        "ignore_frac": round(frac.get("ignore", 0), 3),
        "silence_frac": round(frac.get("silence", 0), 3),
        "labels": ";".join(sorted({r.label for r in regions})),
        "n_regions": len(regions),
    }


# ---------------------------------------------------------------------------- generators


def _adt_copy(main, sr, main_act, rng, params):
    raw, info = C.adt_layer(main, sr, params, rng)
    act = shift_frames(main_act, round(params["delay_ms"] / 1000 / HOP_S))
    return C.match_level(main, raw, sr, main_act, act, params["level_db"]), act, info


def gen_from_single(r, split: str, out_root: Path, seed: int) -> list[tuple[dict, list[Region]]]:
    """single + double_artificial (pitchshift, sometimes a pair) + chorus, and for a third of takes a held-out
    tape-style double_artificial, all from one isolated take."""
    main, sr = load_mono(r.path)
    main_act = activity(main, sr)
    base = f"{r.song_id}__{seg_tag(r.segment_id)}__{short_track(r.track_id, r.song_id)}"
    common = {
        "song_id": r.song_id,
        "split": split,
        "source_segment_id": r.segment_id,
        "source_category": r.category,
        "singer_setup": "",
        "has_bleed": False,
        "main_track": r.track_id,
        "main_type": r.track_type,
        "duration_s": round(len(main) / sr, 3),
        "main_leak_db": leak_db(main, sr, main_act),
        "layer_leak_db": float("nan"),
    }
    variants = ["single", "double_artificial", "chorus"]
    if np.random.default_rng([seed, zlib.crc32(base.encode())]).random() < TAPE_SHARE:
        variants.append("double_artificial_tape")

    results = []
    for variant in variants:
        ex_id = f"{base}__{variant}"
        ex_seed = zlib.crc32(ex_id.encode())
        rng = np.random.default_rng([seed, ex_seed])
        cond = "double_artificial" if variant.startswith("double_artificial") else variant
        params, layers, layer_act, method, pair = {}, [], None, "", False
        if cond == "double_artificial":
            params = C.sample_tape(rng) if variant.endswith("tape") else C.sample_adt(rng)
            params["level_db"], params["quiet"] = C.sample_level(rng)
            method = params["method"]
            pair = method == "pitchshift" and rng.random() < C.P_PAIR
            l1, act1, info = _adt_copy(main, sr, main_act, rng, params)
            params.update(info)
            layers, layer_act = [l1], act1
            if pair:
                pb = C.sample_adt(rng)
                pb["level_db"] = round(float(np.clip(params["level_db"] + rng.uniform(-2, 2), -18, 0)), 2)
                l2, act2, info2 = _adt_copy(main, sr, main_act, rng, pb)
                layers.append(l2)
                layer_act = act1 | act2
                params = {**params, "pair": True, "b": {**pb, **info2}}
        elif cond == "chorus":
            params = C.sample_chorus(rng)
            raw = C.chorus_layer(main, sr, params)
            layer_act = shift_frames(main_act, round(params["centre_delay_ms"] / 1000 / HOP_S))
            layers = [C.match_level(main, raw, sr, main_act, layer_act, params["level_db"])]
            method = "chorus"
        m, ls, regions, gain = assemble(main, sr, main_act, layers, layer_act, rng, always_on=False, bleed=False)
        for reg in regions:
            if reg.label == "DOUBLE":
                reg.label, reg.params = cond, dict(params)
        paths = write_example(out_root / split / ex_id, sr, m, ls, regions)
        row = index_row(ex_id, cond, method, pair, common, "", ex_seed, params, gain, regions, paths)
        results.append((row, regions))
    return results


def gen_real(r, split: str, out_root: Path, seed: int) -> list[tuple[dict, list[Region]]]:
    main, sr = load_mono(r.main_path)
    other, sr2 = load_mono(r.other_path)
    assert sr == sr2
    n = min(len(main), len(other))
    main, other = main[:n], other[:n]
    main_act, other_act = activity(main, sr), activity(other, sr)

    ex_id = (
        f"{r.song_id}__{seg_tag(r.segment_id)}__{short_track(r.main_vocal, r.song_id)}+"
        f"{short_track(r.other_vocals, r.song_id)}__double_real"
    )
    ex_seed = zlib.crc32(ex_id.encode())
    rng = np.random.default_rng([seed, ex_seed])
    lvl, quiet = C.sample_level(rng)
    params = {"level_db": lvl, "quiet": quiet}
    layer = C.match_level(main, other, sr, main_act, other_act, lvl)
    m, ls, regions, gain = assemble(
        main, sr, main_act, [layer], other_act, rng, always_on=bool(r.has_bleed), bleed=bool(r.has_bleed)
    )

    f_main, f_other = P.f0(main, sr), P.f0(other, sr)
    whole = P.interval_stats(f_main, f_other, 0, n / sr)
    for reg in regions:
        if reg.label == "DOUBLE":
            stats = P.interval_stats(f_main, f_other, reg.start_s, reg.end_s)
            basis = "region" if stats["pitch_frames"] >= P.MIN_PITCH_FRAMES else "segment"
            reg.label = P.real_double_label(stats if basis == "region" else whole)
            reg.params = {**params, **stats, "label_basis": basis, "singer_setup": r.singer_setup}

    paths = write_example(out_root / split / ex_id, sr, m, ls, regions)
    source = {
        "song_id": r.song_id,
        "split": split,
        "source_segment_id": r.segment_id,
        "source_category": "unison",
        "singer_setup": r.singer_setup,
        "has_bleed": bool(r.has_bleed),
        "main_track": r.main_vocal,
        "main_type": r.main_type,
        "duration_s": round(n / sr, 3),
        "main_leak_db": leak_db(main, sr, main_act),
        "layer_leak_db": leak_db(other, sr, other_act),
    }
    params = {**params, **{f"whole_{k}": v for k, v in whole.items()}}
    row = index_row(ex_id, "double_real", "real", False, source, r.other_vocals, ex_seed, params, gain, regions, paths)
    return [(row, regions)]


# ---------------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default=VERSION, help="output folder / table prefix")
    parser.add_argument("--limit", type=int, default=None, help="only N sources per pool (quick test)")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    paths = load_paths()
    if not paths.get("generated_root"):
        raise SystemExit("Set generated_root in configs/paths.yaml")
    data = paths["data_dir"]
    out_root = paths["generated_root"] / args.version
    if out_root.exists() and any(out_root.iterdir()) and not args.overwrite:
        raise SystemExit(f"{out_root} already exists; pass --overwrite or another --version")

    seg = pd.read_csv(data / "medleyvox_segments.csv")
    man = pd.read_csv(data / "manifest_medleyvox.csv")

    splits = pd.read_csv(SPLITS_CSV)
    split_of = dict(zip(splits.song_id, splits.split))

    singles, reals = single_pool(man), real_pool(seg, man)
    if args.limit:
        singles = singles.sample(min(args.limit, len(singles)), random_state=SEED)
        reals = pd.concat(
            [
                reals[reals.has_bleed].head(1),
                reals[~reals.has_bleed].sample(min(args.limit, (~reals.has_bleed).sum()), random_state=SEED),
            ]
        )
    print(f"Sources: {len(singles)} isolated takes, {len(reals)} real-double segments")

    rows, region_rows = [], []
    jobs = [("single", r) for r in singles.itertuples()] + [("real", r) for r in reals.itertuples()]
    for kind, r in tqdm(jobs):
        fn = gen_from_single if kind == "single" else gen_real
        for row, regions in fn(r, split_of[r.song_id], out_root, SEED):
            rows.append(row)
            region_rows += [
                {
                    "example_id": row["example_id"],
                    "split": row["split"],
                    "condition": row["condition"],
                    "method": row["method"],
                    "heldout": row["heldout"],
                    "start_s": round(g.start_s, 3),
                    "end_s": round(g.end_s, 3),
                    "label": g.label,
                    "l1": level1(g.label, g.params),
                    "l2": level2(g.label),
                    "params": json.dumps(g.params, sort_keys=True),
                }
                for g in regions
            ]

    index = pd.DataFrame(rows)
    regions = pd.DataFrame(region_rows)
    index.to_csv(data / f"{args.version}_index.csv", index=False)
    regions.to_csv(data / f"{args.version}_regions.csv", index=False)
    constants = lambda mod: {k.lower(): v for k, v in vars(mod).items() if k.isupper()}
    settings = {
        "version": args.version,
        "seed": SEED,
        "splits": SPLITS_CSV.name,
        "min_duration_s": MIN_DURATION_S,
        "target_active_db": TARGET_ACTIVE_DB,
        "peak_max": PEAK_MAX,
        "tape_share": TAPE_SHARE,
        "conditions": constants(C),
        "pitch": constants(P),
    }
    (data / f"{args.version}_settings.json").write_text(json.dumps(settings, indent=2))

    regions["dur_min"] = (regions.end_s - regions.start_s) / 60
    print(f"\nWrote {len(index)} examples to {out_root}")
    print(index.groupby(["split", "condition", "method"]).size().unstack([1, 2], fill_value=0).to_string())
    print("\nMinutes per label:")
    print(
        regions.pivot_table(index="label", columns="split", values="dur_min", aggfunc="sum", fill_value=0)
        .round(2)
        .to_string()
    )
    print("\nMinutes per level-1 label (held-out tape excluded):")
    print(
        regions[~regions.heldout]
        .pivot_table(index="l1", columns="split", values="dur_min", aggfunc="sum", fill_value=0)
        .round(2)
        .to_string()
    )


if __name__ == "__main__":
    main()
