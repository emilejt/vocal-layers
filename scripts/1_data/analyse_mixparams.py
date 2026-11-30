"""What real mixes do with vocal layers: level and pan of each vocal track relative to the lead, from MixParams.

MixParams (huggingface.co/datasets/mclemcrew/MixParams) lists, for several engineers' mixes of the same multitracks,
each track's fader gain, pan, EQ, compression and reverb, plus the raw track's loudness (LUFS); no audio. Only the
VOCALS rows are used. Roles come from track names (the dataset only says LEAD / BACKGROUND):
  lead          LEAD subtype, not named as a double (reference = the loudest lead of the mix)
  lead_double   named as a double (dbl, doub, 2x, double, ...) of a lead part
  bg_double     named as a double of a backing part (e.g. BkV1D, BGD1)
  gang          gang vocals;  bg   any other backing vocal
Level relative to the lead = (track LUFS + fader gain) - (lead LUFS + lead fader gain): it ignores EQ, compression
gain reduction, automation and pan law, so it is approximate. A mix = (song_name, mix_name): mix_name is the
engineer's id and is reused across songs.

Run:
  uv run scripts/1_data/analyse_mixparams.py          (input: mixparams_csv in configs/paths.yaml)
Outputs in outputs/baselines/mixparams/: mixparams.md (the calibration summary the generator and the reports use),
vocal_tracks.csv (one row per track: role, level, pan; not frozen)
Freeze: uv run scripts/freeze_results.py --run mixparams
"""

import json
import re

import numpy as np
import pandas as pd

from vocal_layers.config import load_paths
from vocal_layers.report import md_table

DOUBLE_RE = re.compile(r"(dbl|doub|double|2x|\bdub\b)", re.IGNORECASE)
D_SUFFIX_RE = re.compile(r"^(BkV\dD|LdV\dD|VoxA?D\d|BGD\d)", re.IGNORECASE)  # BkV1D = backing vox 1 double, etc.
LEAD_NAME_RE = re.compile(r"(lead|ld|lvox|ldv|leadvo)", re.IGNORECASE)
GANG_RE = re.compile(r"gang", re.IGNORECASE)
PAN_BUCKETS = ["centre (0)", "1-29", "30-69", "70-99", "hard (100)"]


def role(row) -> str:
    name, sub = row.track_name, row.track_instrument_subtype
    is_double = bool(DOUBLE_RE.search(name) or D_SUFFIX_RE.search(name))
    if GANG_RE.search(name):
        return "gang"
    if is_double:
        return (
            "lead_double"
            if (sub == "LEAD" or LEAD_NAME_RE.search(name)) and not name.lower().startswith(("bk", "bg"))
            else "bg_double"
        )
    return "lead" if sub == "LEAD" else "bg"


def parse(params: str) -> dict:
    p = json.loads(params)
    pan = p.get("pan", [0])
    comp = p.get("compression", [])
    return {
        "fader_db": float(p.get("gain", 0) or 0),
        "pan": float(np.mean(pan)) if len(pan) else 0.0,
        "pan_lr": json.dumps(pan),
        "has_eq": bool(p.get("eq")),
        "has_comp": bool(comp),
        "comp_makeup_db": float(sum(float(c.get("gain", 0) or 0) for c in comp)),
        "has_reverb": bool(p.get("reverb")),
        "has_delay": bool(p.get("delay")),
        "other_fx": ",".join(sorted(set(p) - {"gain", "pan", "eq", "compression", "reverb", "delay", "gate"})),
    }


def pan_bucket(p: float) -> str:
    a = abs(p)
    return "centre (0)" if a == 0 else "1-29" if a < 30 else "30-69" if a < 70 else "70-99" if a < 100 else "hard (100)"


def base_name(name: str) -> str:
    """Backing double -> its source track name (BGD3 -> BG3, BkV1D -> BkV1)."""
    n = re.sub(r"\s*CONS$|\.\d+\*?(\.dup1)?$", "", name)
    return re.sub(r"^(BG)D(\d)", r"\1\2", re.sub(r"^(BkV\d)D", r"\1", n))


def main() -> None:
    paths = load_paths()
    if not paths.get("mixparams_csv"):
        raise SystemExit("set mixparams_csv in configs/paths.yaml")
    v = pd.read_csv(paths["mixparams_csv"])
    v = pd.concat([v.reset_index(drop=True), pd.DataFrame([parse(p) for p in v.parameters])], axis=1)
    v["role"] = v.apply(role, axis=1)
    v["level_db"] = v.track_audio_lufs + v.fader_db
    v["mix_id"] = v.song_name + " | " + v.mix_name

    # reference lead per mix: the loudest 'lead' track
    rows = []
    for _, g in v.groupby("mix_id"):
        leads = g[g.role == "lead"]
        if leads.empty:
            continue
        ref = leads.loc[leads.level_db.idxmax()]
        rows.append(
            g.assign(
                rel_db=g.level_db - ref.level_db,
                lead_pan=ref.pan,
                is_ref=g.index == ref.name,
                rel_db_with_makeup=(g.level_db + g.comp_makeup_db) - (ref.level_db + ref.comp_makeup_db),
            )
        )
    t = pd.concat(rows)
    t["pan_bucket"] = t.pan.map(pan_bucket)
    out = paths["outputs_dir"] / "baselines" / "mixparams"
    out.mkdir(parents=True, exist_ok=True)
    t.drop(columns=["parameters"]).to_csv(out / "vocal_tracks.csv", index=False)

    roles = (
        t.groupby("role")
        .agg(tracks=("track_name", "size"), songs=("song_name", "nunique"), mixes=("mix_id", "nunique"))
        .reset_index()
    )
    pans = pd.crosstab(t.role, t.pan_bucket, normalize="index").reindex(columns=PAN_BUCKETS, fill_value=0)
    pans = pans.assign(n=t.role.value_counts()).reset_index()
    nonref = t[~t.is_ref]
    levels = nonref.groupby("role").rel_db.describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9])
    levels["median_with_makeup"] = nonref.groupby("role").rel_db_with_makeup.median()
    levels = levels.reset_index()

    ld = t[t.role == "lead_double"]
    ref_by_mix = t[t.is_ref].set_index("mix_id")
    raw_db = (ld.track_audio_lufs - ld.mix_id.map(ref_by_mix.track_audio_lufs)).median()  # recorded level
    fader_db = (ld.fader_db - ld.mix_id.map(ref_by_mix.fader_db)).median()  # fader
    per_song = (
        ld.groupby("song_name")
        .agg(tracks=("track_name", "size"), mixes=("mix_id", "nunique"), median_rel_db=("rel_db", "median"))
        .reset_index()
    )
    per_mix = ld.groupby("mix_id").agg(
        n=("track_name", "size"),
        mirrored=("pan", lambda p: any(abs(a) >= 20 and -a in set(p) for a in p)),
        all_centre=("pan", lambda p: (p == 0).all()),
    )
    ref = t[t.is_ref]
    mirror_mixes = sum(
        any(p >= 30 and -p in set(g.pan.round()) for p in set(g.pan.round()))
        for _, g in t[t.role != "lead"].groupby("mix_id")
    )
    bd = t[t.role == "bg_double"].assign(base=lambda d: d.track_name.map(base_name))
    src = t[t.role == "bg"].assign(base=lambda d: d.track_name.map(base_name))
    m = bd.merge(src, on=["mix_id", "base"], suffixes=("_dbl", "_src"))
    opposite = (np.sign(m.pan_dbl) == -np.sign(m.pan_src)).mean()
    bg_gap = (m.level_db_dbl - m.level_db_src).median()

    L = [
        "# MixParams: vocal layers in real mixes",
        "",
        (
            f"{len(v)} vocal tracks, {v.mix_id.nunique()} mixes, {v.song_name.nunique()} songs; {len(t)} tracks in "
            f"{t.mix_id.nunique()} mixes with a lead reference. Levels in dB relative to the mix's reference lead "
            "(raw LUFS + fader; approximate)."
        ),
        "",
        "## Calibration",
        "",
        f"- Reference lead centred in {(ref.pan == 0).mean():.0%} of {len(ref)} mixes.",
        (
            f"- Mixes with a named lead double: {len(per_mix)} of {t.mix_id.nunique()} ({ld.song_name.nunique()} songs); "
            f"doubles per mix: {per_mix.n.value_counts().sort_index().to_dict()}."
        ),
        (
            f"- Lead-double level vs the lead: median {ld.rel_db.median():.1f} dB over {len(ld)} tracks; median of the "
            f"per-song medians {per_song.median_rel_db.median():.1f} dB (per song below). Split into the recorded "
            f"level (raw LUFS vs the lead's, median {raw_db:.1f} dB) and the fader (median {fader_db:.1f} dB)."
        ),
        (
            f"- A single lead double is centred in {per_mix[per_mix.n == 1].all_centre.mean():.0%} of the "
            f"{(per_mix.n == 1).sum()} mixes with one; with 2+ doubles, a mirrored L/R pair in "
            f"{per_mix[per_mix.n >= 2].mirrored.mean():.0%} of {(per_mix.n >= 2).sum()}."
        ),
        f"- Mixes with a mirror-panned pair of layers (pan p and -p, |p| >= 30): {mirror_mixes} of {t.mix_id.nunique()}.",
        (
            f"- Backing doubles matched to their source track: {len(m)} pairs in {m.mix_id.nunique()} mixes; opposite "
            f"sides {opposite:.0%}; level vs the source: median {bg_gap:.1f} dB."
        ),
        "",
        "## Lead doubles per song",
        "",
        md_table(per_song, fmt="{:.1f}"),
        "",
        "## Roles",
        "",
        md_table(roles),
        "",
        "## Pan buckets (|pan|, share of tracks per role)",
        "",
        md_table(pans),
        "",
        "## Level relative to the lead (dB, non-reference tracks)",
        "",
        md_table(levels, fmt="{:.1f}"),
        "",
    ]
    (out / "mixparams.md").write_text("\n".join(L), encoding="utf-8")
    print(f"Wrote {out / 'mixparams.md'} and {out / 'vocal_tracks.csv'}")


if __name__ == "__main__":
    main()
