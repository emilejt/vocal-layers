"""Listening previews and a checklist for a generated set (run after generate_medleyvox.py).

Run:
  uv run scripts/2_generate/make_previews.py          # --n 6 for more random examples per kind
Outputs in outputs/previews/<version>/:
  random/<kind>/<example_id>.wav + .txt   random generated examples per kind; the .txt is an Audacity label track
                                          (open the wav, then File > Import > Labels). ADT pairs are rendered in stereo.
  ranges/<voice>/NN_<name>.wav            one female and one male take with the layer always on, at the middle of
                                          each setting range, at both edges of each setting (one changed at a time),
                                          in the borderline band, and beyond what is ever drawn
  previews.csv                            every file with its settings and an empty 'verdict' column
An existing checklist with verdicts filled in is never overwritten unless --overwrite is given.
"""

import argparse
import json
import shutil

import numpy as np
import pandas as pd

from vocal_layers import conditions as C
from vocal_layers.audio import load_audio, pan_mono, peak_normalize, save_audio, to_mono
from vocal_layers.config import SEED, VERSION, load_paths
from vocal_layers.render import pan_rng, render_stereo
from vocal_layers.timeline import HOP_S, activity, read_regions_csv, shift_frames, write_audacity_labels

LEVEL_LO, LEVEL_HI = C.DOUBLE_LEVEL_DB
QUIET_LO, QUIET_HI = C.DOUBLE_QUIET_DB
ADT_DELAY_BEYOND_MS, ADT_CENTS_BEYOND = 70.0, 30.0  # never drawn


def adt_variants() -> list:
    """(name, changes from the middle setting, position) for the pitchshift ADT."""
    d, c, dr = (C.ADT_RANGE[k] for k in ("delay_ms", "cents_abs", "drift_ms"))
    return [
        ("mid", {}, "mid"),
        ("delay_min", {"delay_ms": d[0]}, "edge"),
        ("delay_max", {"delay_ms": d[1]}, "edge"),
        ("delay_beyond", {"delay_ms": ADT_DELAY_BEYOND_MS}, "beyond"),
        ("cents_plus_max", {"cents": c[1]}, "edge"),
        ("cents_minus_max", {"cents": -c[1]}, "edge"),
        ("cents_beyond_30", {"cents": ADT_CENTS_BEYOND}, "beyond"),
        ("cents_min", {"cents": c[0]}, "edge"),
        ("drift_min_none", {"drift_ms": dr[0]}, "edge"),
        ("drift_max", {"drift_ms": dr[1]}, "edge"),
        ("level_loudest", {"level_db": LEVEL_HI}, "edge"),
        ("level_quietest_labelled", {"level_db": LEVEL_LO}, "edge"),
        ("level_quiet_band", {"level_db": (QUIET_LO + QUIET_HI) / 2}, "borderline"),
        ("level_quiet_band_min", {"level_db": QUIET_LO}, "borderline"),
        ("all_edges", {"delay_ms": d[1], "cents": c[1], "drift_ms": dr[1], "level_db": LEVEL_HI}, "edge"),
        ("all_min_gentlest", {"delay_ms": d[0], "cents": c[0], "drift_ms": dr[0]}, "edge"),
    ]


def tape_variants() -> list:
    d, m, per, lp = (C.TAPE_RANGE[k] for k in ("delay_ms", "mod_ms", "mod_period_s", "lowpass_hz"))
    return [
        ("mid", {}, "mid"),
        ("delay_min", {"delay_ms": d[0]}, "edge"),
        ("delay_max", {"delay_ms": d[1]}, "edge"),
        ("mod_min", {"mod_ms": m[0]}, "edge"),
        ("mod_max", {"mod_ms": m[1]}, "edge"),
        ("mod_slowest", {"mod_period_s": per[1]}, "edge"),
        ("mod_fastest", {"mod_period_s": per[0]}, "edge"),
        ("lowpass_brightest", {"lowpass_hz": lp[1]}, "edge"),
        ("lowpass_darkest", {"lowpass_hz": lp[0]}, "edge"),
        ("all_edges", {"mod_ms": m[1], "mod_period_s": per[0], "lowpass_hz": lp[0], "level_db": LEVEL_HI}, "edge"),
        ("all_min_gentlest", {"mod_ms": m[0], "mod_period_s": per[1], "lowpass_hz": lp[1]}, "edge"),
    ]


def chorus_variants() -> list:
    r, b = C.CHORUS_RANGE, C.CHORUS_BORDERLINE
    lo = {k: v[0] for k, v in r.items()}
    hi = {k: v[1] for k, v in r.items()}
    return [
        ("mid", {}, "mid"),
        ("rate_min", {"rate_hz": lo["rate_hz"]}, "edge"),
        ("rate_max", {"rate_hz": hi["rate_hz"]}, "edge"),
        ("rate_borderline", {"rate_hz": b["rate_hz"][1]}, "borderline"),
        ("depth_min", {"depth": lo["depth"]}, "edge"),
        ("depth_max", {"depth": hi["depth"]}, "edge"),
        ("depth_borderline", {"depth": b["depth"][1]}, "borderline"),
        ("delay_min", {"centre_delay_ms": lo["centre_delay_ms"]}, "edge"),
        ("delay_max", {"centre_delay_ms": hi["centre_delay_ms"]}, "edge"),
        ("feedback_none", {"feedback": lo["feedback"]}, "edge"),
        ("feedback_max", {"feedback": hi["feedback"]}, "edge"),
        ("level_quietest", {"level_db": lo["level_db"]}, "edge"),
        ("level_loudest", {"level_db": hi["level_db"]}, "edge"),
        ("level_borderline", {"level_db": b["level_db"][1]}, "borderline"),
        ("all_edges", hi, "edge"),
        ("all_borderline", {k: v[1] for k, v in b.items()}, "borderline"),
        ("all_min_gentlest", lo, "edge"),
    ]


# middle settings (rounded, not the exact centre of each range)
ADT_MID = {"method": "pitchshift", "delay_ms": 30.0, "cents": 10.0, "drift_ms": 1.0, "level_db": -5.0}
TAPE_MID = {
    "method": "tape",
    "delay_ms": 30.0,
    "mod_ms": 2.5,
    "mod_period_s": 1.5,
    "lowpass_hz": 9500.0,
    "level_db": -5.0,
}
CHORUS_MID = {"rate_hz": 0.7, "depth": 0.22, "centre_delay_ms": 13.5, "feedback": 0.15, "level_db": -5.0}


def l1_ids(regions: pd.DataFrame, label: str, l1: str | None = None) -> set:
    sel = regions.label == label
    if l1 is not None:
        sel &= regions.l1 == l1
    return set(regions[sel].example_id)


def pick_kinds(index: pd.DataFrame, regions: pd.DataFrame) -> dict[str, pd.DataFrame]:
    clean = index[~index.has_bleed]
    real = clean[clean.condition == "double_real"]
    adt = clean[clean.condition == "double_artificial"]
    switching = clean[(clean.condition != "single") & clean.doubled_frac.between(0.25, 0.65)]
    quiet = l1_ids(regions, "double_artificial", "ignore") | l1_ids(regions, "double_real", "ignore")
    return {
        "single": clean[clean.condition == "single"],
        "double_artificial": adt[(adt.method == "pitchshift") & ~adt.pair],
        "double_artificial_pair": adt[adt.pair],
        "double_artificial_tape_heldout": adt[adt.method == "tape"],
        "quiet_doubles_borderline": clean[clean.example_id.isin(quiet)],
        "chorus": clean[(clean.condition == "chorus") & clean.example_id.isin(l1_ids(regions, "chorus", "no"))],
        "chorus_borderline": clean[clean.example_id.isin(l1_ids(regions, "chorus", "ignore"))],
        "switching_on_off": switching,
        "double_real_same_singer": real[
            (real.singer_setup == "same_singer") & real.example_id.isin(l1_ids(regions, "double_real"))
        ],
        "double_real_different_singers": real[real.singer_setup == "different_singers"],
        "double_octave": real[real.example_id.isin(l1_ids(regions, "double_octave"))],
        "double_unclear": real[real.example_id.isin(l1_ids(regions, "double_unclear"))],
        "bleed_ignore": index[index.has_bleed],
    }


def reference_takes(index: pd.DataFrame) -> dict[str, str]:
    """One female and one male isolated take, 8-15 s, mostly singing (from the 'single' examples)."""
    s = index[(index.condition == "single") & ~index.has_bleed].copy()
    s["preferred"] = s.duration_s.between(8, 15)
    s = s[s.duration_s >= 5].sort_values(
        ["preferred", "not_doubled_frac", "example_id"], ascending=[False, False, True]
    )
    out = {}
    for voice in ("female", "male"):
        rows = s[s.main_type.str.startswith(voice)]
        if len(rows):
            out[voice] = rows.iloc[0].main_path
    return out


def render_always_on(x: np.ndarray, sr: int, kind: str, p: dict, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    act = activity(x, sr)
    if kind in ("adt", "tape"):
        raw, info = C.adt_layer(x, sr, p, rng)
        lact = shift_frames(act, round(p["delay_ms"] / 1000 / HOP_S))
    else:
        raw, info = C.chorus_layer(x, sr, p), {}
        lact = shift_frames(act, round(p["centre_delay_ms"] / 1000 / HOP_S))
    return x + C.match_level(x, raw, sr, act, lact, p["level_db"]), info


def render_pair(x: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Lead centred + two independent ADT copies panned to -0.8 / +0.8 (stereo)."""
    act = activity(x, sr)
    out = pan_mono(x, 0.0)
    for side, p in ((-0.8, ADT_MID), (0.8, {**ADT_MID, "delay_ms": 37.0, "cents": -8.0})):
        raw, _ = C.adt_layer(x, sr, p, rng)
        lact = shift_frames(act, round(p["delay_ms"] / 1000 / HOP_S))
        out = out + pan_mono(C.match_level(x, raw, sr, act, lact, p["level_db"]), side)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default=VERSION)
    parser.add_argument("--n", type=int, default=4, help="random examples per kind")
    parser.add_argument("--overwrite", action="store_true", help="replace a checklist that already has verdicts")
    args = parser.parse_args()

    paths = load_paths()
    data = paths["data_dir"]
    out = paths["outputs_dir"] / "previews" / args.version
    checklist = out / "previews.csv"
    if checklist.exists() and not args.overwrite:
        verdicts = pd.read_csv(checklist, keep_default_na=False, encoding_errors="replace").verdict
        if (verdicts.astype(str).str.strip() != "").any():
            raise SystemExit(f"{checklist} has verdicts filled in; pass --overwrite to replace it")
    index = pd.read_csv(data / f"{args.version}_index.csv", keep_default_na=False)
    for c in ("has_bleed", "pair", "heldout"):
        index[c] = index[c].astype(str).eq("True")
    for c in ("doubled_frac", "not_doubled_frac", "duration_s"):
        index[c] = pd.to_numeric(index[c])
    regions = pd.read_csv(data / f"{args.version}_regions.csv", keep_default_na=False)
    if out.exists():
        shutil.rmtree(out)

    rows = []
    root = str(paths["generated_root"])

    def add(dst, group, kind, setting, position, params, source):
        rows.append(
            {
                "file": str(dst.relative_to(out)),
                "group": group,
                "kind": kind,
                "setting": setting,
                "position": position,
                "params": params,
                "source": source.replace(root, "<generated_root>"),
                "verdict": "",
            }
        )

    for kind, pool in pick_kinds(index, regions).items():
        picked = pool.sample(min(args.n, len(pool)), random_state=SEED) if len(pool) else pool
        for r in picked.itertuples():
            if r.pair:
                rendered = render_stereo(r, pan_rng(r))
                audio, sr = rendered.audio, rendered.sr
            else:
                audio, sr = load_audio(r.mix_path)
            dst = out / "random" / kind / f"{r.example_id}.wav"
            save_audio(dst, audio, sr)
            write_audacity_labels(dst.with_suffix(".txt"), read_regions_csv(r.labels_path))
            add(dst, "random", kind, "", "", r.params, r.example_id)

    for voice, path in reference_takes(index).items():
        x, sr = load_audio(path)
        x = to_mono(x)
        vdir = out / "ranges" / voice
        save_audio(vdir / "00_dry_reference.wav", peak_normalize(x, 0.5), sr)
        add(vdir / "00_dry_reference.wav", "ranges", "dry", "dry_reference", "", "{}", path)
        k = 1
        for fx, mid, variants in (
            ("adt", ADT_MID, adt_variants()),
            ("tape", TAPE_MID, tape_variants()),
            ("chorus", CHORUS_MID, chorus_variants()),
        ):
            for name, change, position in variants:
                p = {**mid, **change}
                mix, info = render_always_on(x, sr, fx, p, np.random.default_rng(SEED))
                dst = vdir / f"{k:02d}_{fx}_{name}.wav"
                save_audio(dst, peak_normalize(mix, 0.5), sr)
                add(dst, "ranges", fx, name, position, json.dumps({**p, **info}, sort_keys=True), path)
                k += 1
        dst = vdir / f"{k:02d}_adt_pair_stereo.wav"
        save_audio(dst, peak_normalize(render_pair(x, sr, np.random.default_rng(SEED)), 0.5), sr)
        add(dst, "ranges", "adt_pair", "pair", "mid", json.dumps(ADT_MID), path)

    pd.DataFrame(rows).to_csv(checklist, index=False, encoding="utf-8-sig")
    print(f"Wrote {len(rows)} previews -> {out}; fill in the 'verdict' column of {checklist.name}")


if __name__ == "__main__":
    main()
