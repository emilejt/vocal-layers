"""Listening previews for the realistic-scene ladder: the same example on every rung (A, B, C, D_*).

One test-split example per kind (single, chorus, ADT, tape ADT, real double; 8-20 s, mostly active). Rung A is
rendered as extract_features.py renders it (same pan rng); B, C and D are copied from <generated_root>/<version>_scene/.

Run:
  uv run scripts/3_scene/scene_previews.py
Outputs: outputs/scene_previews/<kind>/<rung>.flac and outputs/scene_previews/README.md (what was picked)
"""

import argparse
import json
import shutil

import pandas as pd
import soundfile as sf

from vocal_layers.config import SCENE_RUNGS, SEED, VERSION, load_paths
from vocal_layers.render import pan_rng, render_stereo

KINDS = {"pitchshift": "adt", "tape": "adt_tape_heldout", "real": "double_real", "chorus": "chorus"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default=VERSION)
    args = parser.parse_args()

    paths = load_paths()
    index = pd.read_csv(paths["data_dir"] / f"{args.version}_index.csv", keep_default_na=False)
    scene = pd.read_csv(paths["data_dir"] / f"{args.version}_scene.csv", keep_default_na=False)
    df = index.merge(scene.drop(columns=["song_id", "split", "condition"]), on="example_id")
    df["kind"] = df.method.map(KINDS).where(df.method != "", df.condition)
    df["level_db"] = [json.loads(q or "{}").get("level_db", float("nan")) for q in df.params]
    pool = df[(df.split == "test") & df.duration_s.between(8, 20) & (df.silence_frac <= 0.4)]
    pool = pool[pool.kind.isin(["single", "chorus"]) | (pool.doubled_frac >= 0.4)]
    picks = pool.groupby("kind").sample(1, random_state=SEED)

    out = paths["outputs_dir"] / "scene_previews"
    gen = paths["generated_root"] / f"{args.version}_scene"
    lines = [
        "# Scene ladder previews (same example on every rung)",
        "",
        (
            "A = clean v1 | B = + DiffVox vocal chain (inserts per track, shared delay/reverb) | "
            "C = B + MoisesDB accompaniment | D_* = C, then vocal stem from HT-Demucs / Mel-Band RoFormer."
        ),
        "",
        "| kind | example | pan mode | layer level dB | doubled % | preset | accompaniment | lead vs acc. dB |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in picks.itertuples():
        d = out / row.kind
        d.mkdir(parents=True, exist_ok=True)
        r = render_stereo(row, pan_rng(row))
        sf.write(d / "A.flac", r.audio.T, r.sr, subtype="PCM_24")
        for rung in SCENE_RUNGS:
            shutil.copy(gen / rung / f"{row.example_id}.flac", d / f"{rung}.flac")
        lines.append(
            f"| {row.kind} | {row.example_id} | {row.pan_mode} | {row.level_db:.1f} | "
            f"{100 * row.doubled_frac:.0f} | {row.preset_id} | {row.accomp_genre} | {row.var_db:.1f} |"
        )
    lines += [
        "",
        (
            "Listen for: does the double stay audible after processing (B), under the band (C), and in the "
            "separated stem (D)? Does either separator drop or smear the second voice?"
        ),
    ]
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(picks)} examples x {1 + len(SCENE_RUNGS)} rungs -> {out}")


if __name__ == "__main__":
    main()
