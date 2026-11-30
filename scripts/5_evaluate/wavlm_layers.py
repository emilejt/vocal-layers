"""Which WavLM layer each frozen run used, recomputed for the runs frozen before baseline.py recorded it.

Re-runs only the layer selection of baseline.py (vocal_layers.detector.select_wavlm_layer) on every training rung and
checks it against the frozen runs: the selected layer's val macro and C must equal the 'wavlm' row of the run's
results.md (Selected settings). A clean-trained run (_trainedA) was selected on rung A, so it uses rung A's layer.

Run (about 10 min per rung, CPU):
  uv run scripts/5_evaluate/wavlm_layers.py                  # all training rungs
  uv run scripts/5_evaluate/wavlm_layers.py --rungs A B      # some rungs (each is cached in parts/; the tables are
                                                             # rebuilt from every cached rung)
Outputs in outputs/baselines/<version>_wavlm_layers/: wavlm_layers.csv (training rung x layer: best C, val macro,
selected), wavlm_layer_per_run.csv (frozen run: layer, frozen vs recomputed val macro and C, match), wavlm_layers.md
Freeze: uv run scripts/freeze_results.py --run medleyvox_v2_wavlm_layers
"""

import argparse
import datetime as dt

import pandas as pd

from vocal_layers.config import FADER_RUNGS, PROJECT_ROOT, SCENE_RUNGS, VERSION, load_paths
from vocal_layers.detector import load_features, select_wavlm_layer, trainable_masks
from vocal_layers.features import WAVLM_LAYERS
from vocal_layers.report import md_table

RUNGS = ("A", *SCENE_RUNGS, *FADER_RUNGS)  # training rungs


def frozen_selection(results_md) -> dict:
    """The 'wavlm' row of the Selected settings table in a frozen results.md."""
    lines = results_md.read_text(encoding="utf-8").splitlines()
    start = lines.index("## Selected settings")
    rows = [line.strip("|").split("|") for line in lines[start + 1 :] if line.startswith("|")]
    header = [c.strip() for c in rows[0]]
    for r in rows[2:]:
        cells = dict(zip(header, (c.strip() for c in r)))
        if cells["features"] == "wavlm":
            return {"C": float(cells["C_L1"]), "val_macro": float(cells["val_macro_L1"])}
    raise SystemExit(f"no wavlm row in {results_md}")


def train_rung_of(run: str, version: str) -> str:
    if run == f"{version}_v1" or run.endswith("_trainedA"):
        return "A"
    return run.removeprefix(f"{version}_scene_")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rungs", nargs="*", default=list(RUNGS), help="training rungs to (re)compute")
    args = parser.parse_args()

    paths = load_paths()
    out = paths["outputs_dir"] / "baselines" / f"{VERSION}_wavlm_layers"
    (out / "parts").mkdir(parents=True, exist_ok=True)
    feat_dir = paths["generated_root"] / f"{VERSION}_features"

    for rung in args.rungs:
        sets, meta = load_features(feat_dir, rung)
        split = meta.split.to_numpy()
        trainable1, _ = trainable_masks(meta)
        l1y = (meta.l1 == "yes").to_numpy().astype(int)
        layer, rows = select_wavlm_layer(
            sets, trainable1 & (split == "train"), trainable1 & (split == "val"), l1y, meta
        )
        print(f"rung {rung}: WavLM layer {layer}")
        part = pd.DataFrame(rows).assign(train_rung=rung)
        part["selected"] = part.layer == layer
        part.to_csv(out / "parts" / f"{rung}.csv", index=False)
        del sets

    parts = [pd.read_csv(out / "parts" / f"{r}.csv") for r in RUNGS if (out / "parts" / f"{r}.csv").exists()]
    table = pd.concat(parts, ignore_index=True)[["train_rung", "layer", "C", "val_macro", "selected"]]
    table.to_csv(out / "wavlm_layers.csv", index=False)
    chosen = table[table.selected].set_index("train_rung")

    runs = []
    for d in sorted((PROJECT_ROOT / "results").iterdir()):
        if not (d / "results.md").exists() or not (d.name == f"{VERSION}_v1" or "_scene_" in d.name):
            continue
        rung = train_rung_of(d.name, VERSION)
        f = frozen_selection(d / "results.md")
        row = {"run": d.name, "train_rung": rung, "frozen_val_macro": f["val_macro"], "frozen_C": f["C"]}
        if rung in chosen.index:
            c = chosen.loc[rung]
            row |= {
                "wavlm_layer": int(c.layer),
                "val_macro": round(float(c.val_macro), 3),
                "C": float(c.C),
                "match": bool(round(float(c.val_macro), 3) == f["val_macro"] and float(c.C) == f["C"]),
            }
        runs.append(row)
    per_run = pd.DataFrame(runs)
    per_run.to_csv(out / "wavlm_layer_per_run.csv", index=False)

    grid = table.pivot(index="train_rung", columns="layer", values="val_macro").reindex(
        [r for r in RUNGS if r in set(table.train_rung)]
    )
    grid = grid.map(lambda v: f"{v:.3f}").reset_index()
    grid.columns = ["training rung"] + [f"layer {l}" for l in WAVLM_LAYERS]
    grid.insert(1, "selected", [int(chosen.loc[r].layer) for r in grid["training rung"]])
    L = [
        f"# WavLM layer per rung ({VERSION})",
        "",
        (
            f"Written {dt.date.today().isoformat()} by scripts/5_evaluate/wavlm_layers.py. The layer is picked on "
            "the val split (Level 1 macro, each layer at its best C); a clean-trained run (_trainedA) uses rung A's "
            "layer. match = the recomputed val macro and C equal the frozen results.md (Selected settings, wavlm)."
        ),
        "",
        "## Val macro (Level 1) per layer",
        "",
        md_table(grid, fmt="{:g}"),
        "",
        "## Frozen runs",
        "",
        md_table(per_run, fmt="{:g}"),
        "",
    ]
    (out / "wavlm_layers.md").write_text("\n".join(L), encoding="utf-8")
    print(f"Wrote {out / 'wavlm_layers.md'}")


if __name__ == "__main__":
    main()
