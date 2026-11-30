"""The realistic-scene ladder: every rung's baseline.py results side by side (WavLM, hand_mono, wavlm_stereo).

Reads outputs/baselines/<version>_v1 (rung A) and <version>_scene_<rung>[_trainedA] (written by
`baseline.py --loso --rung <rung> [--train-rung A]`). Leave-one-song-out pooled; the level table is the test split.

Run:
  uv run scripts/5_evaluate/ladder.py
Outputs: outputs/baselines/<version>_ladder/ladder.md, ladder_loso.csv, ladder_level.csv
"""

import argparse

import pandas as pd

from vocal_layers.config import SCENE_RUNGS, VERSION, load_paths
from vocal_layers.report import md_table

L1 = [
    "macro",
    "single",
    "chorus",
    "adt",
    "adt_pair",
    "real_unison",
    "real_octave",
    "adt_tape",
    "chorus_borderline",
    "quiet_adt",
    "quiet_real",
    "silence_fa",
]
L2 = ["macro", "adt", "adt_pair", "real_unison", "adt_tape"]


def runs(base, version):
    yield "A", "-", base / f"{version}_v1"
    for r in SCENE_RUNGS:
        yield r, "clean-trained", base / f"{version}_scene_{r}_trainedA"
        yield r, "retrained", base / f"{version}_scene_{r}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default=VERSION)
    args = parser.parse_args()
    base = load_paths()["outputs_dir"] / "baselines"
    out = base / f"{args.version}_ladder"
    out.mkdir(parents=True, exist_ok=True)

    loso, lvl = [], []
    for rung, train, d in runs(base, args.version):
        m = pd.read_csv(d / "metrics_loso.csv")
        m = m[m.song_id == "ALL (pooled)"].assign(rung=rung, train=train)
        loso.append(m)
        q = pd.read_csv(d / "metrics_l1_level_test.csv").melt(["level_bin", "group"], var_name="features")
        lvl.append(q.assign(rung=rung, train=train))
    loso = pd.concat(loso, ignore_index=True)
    lvl = pd.concat(lvl, ignore_index=True)
    loso.to_csv(out / "ladder_loso.csv", index=False)
    lvl.to_csv(out / "ladder_level.csv", index=False)

    L = [
        f"# Realistic-scene ladder ({args.version})",
        "",
        (
            "A = clean v1 | B = + DiffVox vocal chain | C = B + MoisesDB accompaniment | D_* = C, then the vocal stem "
            "(Mel-Band RoFormer / HT-Demucs). Same examples, windows and labels on every rung."
        ),
        "clean-trained = the rung A detector tested on the rung; retrained = trained and tested on the rung.",
        (
            "Level 1 = share called 'sounds doubled' (single / chorus / silence_fa: lower is better). "
            "Level 2 = share called '2+ takes' on truly doubled windows (adt: lower is better)."
        ),
        "",
    ]
    for fs in ("wavlm", "wavlm_stereo", "hand_mono"):
        a = loso[loso.features == fs]
        L += [
            f"## {fs}: Level 1, leave-one-song-out pooled",
            "",
            md_table(a[a.level == "L1"][["rung", "train"] + L1]),
            "",
            f"## {fs}: Level 2, leave-one-song-out pooled",
            "",
            md_table(a[a.level == "L2"][["rung", "train"] + L2]),
            "",
        ]
    w = lvl[lvl.features == "wavlm"].copy()
    w["col"] = w.rung + " " + w.train.replace({"-": "", "clean-trained": "clean", "retrained": "re"})
    piv = w.pivot_table(index=["group", "level_bin"], columns="col", values="value", sort=False).reset_index()
    order = ["group", "level_bin", "A "] + [f"{r} {t}" for r in SCENE_RUNGS for t in ("clean", "re")]
    L += ["## wavlm: Level 1 detection vs layer level (test split, 4 songs)", "", md_table(piv[order]), ""]
    (out / "ladder.md").write_text("\n".join(L), encoding="utf-8")
    print(f"Wrote {out / 'ladder.md'}")


if __name__ == "__main__":
    main()
