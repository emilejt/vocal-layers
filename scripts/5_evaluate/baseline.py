"""Train and evaluate the window detectors on one rung: Level 1, Level 2 and their cascade, per feature set.

Labels: vocal_layers.labels; model, metrics and model selection (C and the WavLM layer, on the val split):
vocal_layers.detector. Feature sets: cosacorr, hand_mono (Cosacorr, spectral, echo), hand_stereo (+ stereo), wavlm
(one layer), wavlm_echo (+ echo features), wavlm_stereo (+ stereo features). Evaluated on the val and test splits
and, with --loso, leave-one-song-out over the songs without bleed (wavlm, hand_mono, wavlm_stereo). silence_fa = share
of vocal-silent windows called 'doubled'.
--rung = the features evaluated on; --train-rung = the features trained and selected on (default: the same rung;
--train-rung A = the clean-trained detector).

Run:
  uv run scripts/5_evaluate/baseline.py --loso
  uv run scripts/5_evaluate/baseline.py --loso --rung C                 # retrained on C
  uv run scripts/5_evaluate/baseline.py --loso --rung C --train-rung A  # clean-trained detector tested on C
Outputs in outputs/baselines/<version>_v1/ (rung A) or <version>_scene_<rung>[_trained<train>]/: results.md (every
table), metrics_*.csv, predictions_test_<features>.csv, timelines/*.png, wavlm_layers.csv (val macro per layer)
"""

import argparse

import matplotlib
import numpy as np
import pandas as pd
from tqdm import tqdm

from vocal_layers.config import SPLITS_CSV, VERSION, load_paths
from vocal_layers.detector import (
    EXTRA_GROUPS,
    L1_GROUPS,
    L2_GROUPS,
    LEVEL_BINS,
    LEVEL_GROUPS,
    fit,
    l1_macro,
    l2_macro,
    load_features,
    pick_C,
    rates,
    select_wavlm_layer,
    smooth,
    trainable_masks,
)
from vocal_layers.report import md_table

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------- report


# ---------------------------------------------------------------------------- plots

COLORS = {
    "silence": "#dddddd",
    "single": "#4c78a8",
    "chorus": "#f58518",
    "double_artificial": "#54a24b",
    "double_real": "#e45756",
    "double_octave": "#b279a2",
    "double_unclear": "#9d755d",
    "ignore": "#bab0ac",
}


def plot_timeline(path, m: pd.DataFrame, p1: np.ndarray, p2: np.ndarray, title: str):
    o = np.argsort(m.centre_s.to_numpy())
    m, p1, p2 = m.iloc[o], p1[o], p2[o]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 3.4), sharex=True, gridspec_kw={"height_ratios": [1, 2]})
    for c, lab in zip(m.centre_s, m.label):
        a1.axvspan(c - 0.125, c + 0.125, color=COLORS.get(lab, "#000"), lw=0)
    present = [k for k in COLORS if k in set(m.label)]
    a1.legend(
        [plt.Rectangle((0, 0), 1, 1, color=COLORS[k]) for k in present],
        present,
        ncol=6,
        fontsize=7,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        frameon=False,
    )
    a1.set_yticks([])
    v = (m.l1 != "silence").to_numpy()
    a2.plot(m.centre_s[v], p1[v], "o-", ms=3, color="#333", label="P(sounds doubled)")
    a2.plot(m.centre_s[v], p2[v], "s--", ms=3, color="#e45756", label="P(2+ takes)")
    a2.axhline(0.5, color="#999", ls=":", lw=1)
    a2.set_ylim(-0.05, 1.05)
    a2.set_xlabel("time (s)")
    a2.legend(fontsize=7, loc="lower right")
    fig.suptitle(title, fontsize=8, y=0.01, va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default=VERSION)
    parser.add_argument("--loso", action="store_true")
    parser.add_argument("--rung", default="A", help="evaluate on: A | B | C | D_htdemucs | D_melroformer")
    parser.add_argument("--train-rung", default=None, help="train + select models on this rung (default: --rung)")
    args = parser.parse_args()
    train_rung = args.train_rung or args.rung

    paths = load_paths()
    name = f"{args.version}_v1" if args.rung == "A" else f"{args.version}_scene_{args.rung}"
    if train_rung != args.rung:
        name += f"_trained{train_rung}"
    out = paths["outputs_dir"] / "baselines" / name
    out.mkdir(parents=True, exist_ok=True)
    feat_dir = paths["generated_root"] / f"{args.version}_features"
    sets, meta = load_features(feat_dir, train_rung)  # training + model selection
    if args.rung == train_rung:
        sets_ev = sets
    else:
        sets_ev, meta_ev = load_features(feat_dir, args.rung)  # evaluation
        for c in ("example_id", "centre_s", "label", "l1"):
            if not (meta[c].to_numpy() == meta_ev[c].to_numpy()).all():
                raise SystemExit(f"rung {train_rung} and {args.rung} windows do not line up ({c}); re-extract")
    print(f"evaluate on rung {args.rung}, train on rung {train_rung} -> {out}")
    split, grp = meta.split.to_numpy(), meta.group.to_numpy()
    l1y = (meta.l1 == "yes").to_numpy().astype(int)
    l2y = (meta.l2 == "takes").to_numpy().astype(int)

    trainable1, trainable2 = trainable_masks(meta)
    evalable = grp != ""
    silent = (meta.l1 == "silence").to_numpy()

    def silence_fa(model, X, mask) -> float:
        m = meta[mask].reset_index(drop=True)
        return float((smooth(m, model.predict_proba(X[mask])[:, 1]) >= 0.5).mean()) if mask.any() else np.nan

    tr1, tr2 = trainable1 & (split == "train"), trainable2 & (split == "train")
    va1, va2 = trainable1 & (split == "val"), trainable2 & (split == "val")
    print(f"L1 windows train {tr1.sum()} val {va1.sum()}; L2 windows train {tr2.sum()} val {va2.sum()}")

    # assemble feature sets; WavLM layer picked on val (L1 macro)
    layer, layer_rows = select_wavlm_layer(sets, tr1, va1, l1y, meta)
    for S in {id(sets): sets, id(sets_ev): sets_ev}.values():
        S["wavlm"] = S[f"wavlm_L{layer}"]
        S["wavlm_echo"] = np.concatenate([S["wavlm"], S["_echo"]], 1)
        S["wavlm_stereo"] = np.concatenate([S["wavlm"], S["_stereo"]], 1)
    pd.DataFrame(layer_rows).assign(selected=lambda d: d.layer == layer, train_rung=train_rung).to_csv(
        out / "wavlm_layers.csv", index=False
    )
    print(
        f"WavLM layer {layer} (val macro: " + ", ".join(f"{r['layer']} {r['val_macro']:.3f}" for r in layer_rows) + ")"
    )

    models = {}
    for fs in ["cosacorr", "hand_mono", "hand_stereo", "wavlm", "wavlm_echo", "wavlm_stereo"]:
        X = sets[fs]
        s1, C1, m1 = pick_C(X, tr1, va1, l1y, l1_macro, meta)
        s2, C2, m2 = pick_C(X, tr2, va2, l2y, l2_macro, meta)
        lay = layer if fs.startswith("wavlm") else None
        models[fs] = {"C1": C1, "C2": C2, "m1": m1, "m2": m2, "val_l1": s1, "val_l2": s2, "layer": lay}
        print(f"{fs}: L1 C={C1} val macro {s1:.3f}; L2 C={C2} val macro {s2:.3f}")

    # ---- train/val/test evaluation
    rows1, rows2, casc, pan_rows, lvl_rows, leak_rows = [], [], [], [], [], []
    for fs, md in models.items():
        X = sets_ev[fs]
        for sp in ("val", "test"):
            mask = evalable & (split == sp)
            m = meta[mask].reset_index(drop=True)
            g = grp[mask]
            p1 = smooth(m, md["m1"].predict_proba(X[mask])[:, 1])
            d1 = (p1 >= 0.5).astype(int)
            p2 = smooth(m, md["m2"].predict_proba(X[mask])[:, 1])
            d2 = (p2 >= 0.5).astype(int)
            rows1.append(
                {
                    "features": fs,
                    "split": sp,
                    "macro": l1_macro(g, d1),
                    **rates(g, d1, L1_GROUPS + EXTRA_GROUPS),
                    "silence_fa": silence_fa(md["m1"], X, silent & (split == sp)),
                }
            )
            y1 = m.l1.to_numpy() == "yes"
            rows2.append(
                {"features": fs, "split": sp, "macro": l2_macro(g[y1], d2[y1]), **rates(g[y1], d2[y1], L2_GROUPS)}
            )
            if sp == "test":
                truth = np.where(m.l1 == "no", "not doubled", np.where(m.l2 == "takes", "2+ takes", "1 take + plugin"))
                pred = np.where(d1 == 0, "not doubled", np.where(d2 == 1, "2+ takes", "1 take + plugin"))
                sel = np.isin(m.l1, ["yes", "no"]) & ~m.heldout.to_numpy()
                ct = pd.crosstab(
                    pd.Series(truth[sel], name="truth"), pd.Series(pred[sel], name="predicted"), normalize="index"
                )
                casc.append((fs, ct))
                pan_rows.append(m.assign(pred=d1).groupby(["pan_mode", "group"]).pred.mean().rename(fs))
                q = m[np.isin(g, LEVEL_GROUPS)].assign(pred=d1[np.isin(g, LEVEL_GROUPS)])
                q["level_bin"] = pd.cut(q.level_db, LEVEL_BINS, right=False)  # split_backing: up to +1 dB
                lvl_rows.append(
                    q.groupby(
                        ["level_bin", q.group.str.contains("real").map({True: "real", False: "adt"})], observed=True
                    )
                    .pred.mean()
                    .rename(fs)
                )
                s = m[g == "single"].assign(pred=d1[g == "single"])
                s["leak_bin"] = pd.cut(s.main_leak_db, [-100, -40, -30, -25, -20, 0])
                leak_rows.append(s.groupby("leak_bin", observed=True).pred.agg(["mean", "size"]).assign(features=fs))
                pd.DataFrame(
                    {
                        "example_id": m.example_id,
                        "centre_s": m.centre_s,
                        "label": m.label,
                        "group": g,
                        "l1": m.l1,
                        "l2": m.l2,
                        "pan_mode": m.pan_mode,
                        "p_doubled": p1.round(4),
                        "p_takes": p2.round(4),
                    }
                ).to_csv(out / f"predictions_test_{fs}.csv", index=False)
    r1, r2 = pd.DataFrame(rows1), pd.DataFrame(rows2)
    r1.to_csv(out / "metrics_l1.csv", index=False)
    r2.to_csv(out / "metrics_l2.csv", index=False)
    pans = pd.concat(pan_rows, axis=1).reset_index()
    pans.to_csv(out / "metrics_l1_pan_mode_test.csv", index=False)
    lvls = pd.concat(lvl_rows, axis=1).reset_index()
    lvls.to_csv(out / "metrics_l1_level_test.csv", index=False)
    leaks = pd.concat(leak_rows).reset_index()
    leaks.to_csv(out / "metrics_single_fa_vs_leak_test.csv", index=False)

    # ---- leave-one-song-out (headline)
    loso = None
    if args.loso:
        bleed = set(pd.read_csv(SPLITS_CSV).query("has_bleed").song_id)
        clean = sorted(set(meta.song_id) - bleed)
        lrows = []
        for fs in ("wavlm", "hand_mono", "wavlm_stereo"):
            Xtr, X, md = sets[fs], sets_ev[fs], models[fs]
            all_d1, all_d2, all_g, all_l1, all_sil = [], [], [], [], []
            for song in tqdm(clean, desc=f"leave-one-song-out {fs}"):
                hold = (meta.song_id == song).to_numpy()
                c1 = fit(Xtr[trainable1 & ~hold], l1y[trainable1 & ~hold], md["C1"])
                c2 = fit(Xtr[trainable2 & ~hold], l2y[trainable2 & ~hold], md["C2"])
                mask = evalable & hold
                m = meta[mask].reset_index(drop=True)
                d1 = (smooth(m, c1.predict_proba(X[mask])[:, 1]) >= 0.5).astype(int)
                d2 = (smooth(m, c2.predict_proba(X[mask])[:, 1]) >= 0.5).astype(int)
                g = grp[mask]
                ms = silent & hold
                ps = smooth(meta[ms].reset_index(drop=True), c1.predict_proba(X[ms])[:, 1]) >= 0.5
                all_sil.append(ps)
                lrows.append(
                    {
                        "features": fs,
                        "song_id": song,
                        "level": "L1",
                        **rates(g, d1, L1_GROUPS + EXTRA_GROUPS),
                        "silence_fa": float(ps.mean()) if len(ps) else np.nan,
                    }
                )
                y1 = m.l1.to_numpy() == "yes"
                lrows.append({"features": fs, "song_id": song, "level": "L2", **rates(g[y1], d2[y1], L2_GROUPS)})
                all_d1.append(d1)
                all_d2.append(d2)
                all_g.append(g)
                all_l1.append(y1)
            d1, d2, g, y1 = map(np.concatenate, (all_d1, all_d2, all_g, all_l1))
            lrows.append(
                {
                    "features": fs,
                    "song_id": "ALL (pooled)",
                    "level": "L1",
                    "macro": l1_macro(g, d1),
                    **rates(g, d1, L1_GROUPS + EXTRA_GROUPS),
                    "silence_fa": float(np.concatenate(all_sil).mean()),
                }
            )
            lrows.append(
                {
                    "features": fs,
                    "song_id": "ALL (pooled)",
                    "level": "L2",
                    "macro": l2_macro(g[y1], d2[y1]),
                    **rates(g[y1], d2[y1], L2_GROUPS),
                }
            )
        loso = pd.DataFrame(lrows)
        loso.to_csv(out / "metrics_loso.csv", index=False)

    # ---- timelines (headline model)
    head = "wavlm"
    index = pd.read_csv(paths["data_dir"] / f"{args.version}_index.csv", keep_default_na=False)
    tidx = index[(index.split == "test") & pd.to_numeric(index.doubled_frac).between(0.25, 0.75)]
    picks = [
        tidx[(tidx.condition == c) & (tidx.method == mth)].head(2)
        for c, mth in (
            ("double_real", "real"),
            ("double_artificial", "pitchshift"),
            ("double_artificial", "tape"),
            ("chorus", "chorus"),
        )
    ]
    for r in pd.concat(picks).itertuples():
        sel = (meta.example_id == r.example_id).to_numpy()
        m = meta[sel].reset_index(drop=True)
        p1 = smooth(m, models[head]["m1"].predict_proba(sets_ev[head][sel])[:, 1])
        p2 = smooth(m, models[head]["m2"].predict_proba(sets_ev[head][sel])[:, 1])
        plot_timeline(
            out / "timelines" / f"{r.condition}_{r.method}__{r.example_id[:55]}.png",
            m,
            p1,
            p2,
            f"{head}: {r.example_id}",
        )

    title = ("clean vocals" if args.rung == "A" else f"realistic scene, rung {args.rung}") + (
        "" if train_rung == args.rung else f", detector trained on rung {train_rung}"
    )
    write_report(out, r1, r2, casc, pans, lvls, leaks, loso, models, title)
    print(f"Wrote {out / 'results.md'}")


def write_report(out, r1, r2, casc, pans, lvls, leaks, loso, models, title="clean vocals"):
    L = [
        f"# Baselines with hierarchical labels ({title})",
        "",
        (
            "Level 1: does it sound doubled (ADT + real doubles) vs not (single + chorus). Level 2, on truly doubled "
            "windows: 2+ recorded takes vs 1 take + plugin. Numbers are shares of windows; for single / chorus "
            "(Level 1) and ADT (Level 2) lower is better, for the doubles higher is better. 'macro' = mean correct rate "
            "over the main conditions (single, chorus, adt, adt_pair, real_unison; octave/unclear are too small), so it "
            "does not depend on how much of each condition the data has. Tape-style ADT is never "
            "trained on. Borderline (intense chorus, quiet doubles) is never trained on."
        ),
        "",
    ]
    if loso is not None:
        pooled = loso[loso.song_id == "ALL (pooled)"]
        a = pooled[pooled.level == "L1"][["features", "macro"] + L1_GROUPS + EXTRA_GROUPS + ["silence_fa"]]
        b = pooled[pooled.level == "L2"][["features", "macro"] + L2_GROUPS]
        L += [
            "## Headline: leave-one-song-out, Level 1 = share predicted 'sounds doubled'",
            "",
            md_table(a),
            "",
            "## Leave-one-song-out, Level 2 = share predicted '2+ takes' (on truly doubled windows)",
            "",
            md_table(b),
            "",
        ]
        per = loso[(loso.song_id != "ALL (pooled)") & (loso.level == "L1")]
        spread = per.groupby("features")[["single", "chorus", "real_unison", "adt"]].agg(["mean", "std"]).round(2)
        spread.columns = [f"{a}_{b}" for a, b in spread.columns]
        L += ["Per-song spread (mean and sd over held-out songs, Level 1):", "", md_table(spread.reset_index()), ""]
    t1 = r1[r1.split == "test"][["features", "macro"] + L1_GROUPS + EXTRA_GROUPS + ["silence_fa"]]
    t2 = r2[r2.split == "test"][["features", "macro"] + L2_GROUPS]
    L += ["## Test split (4 songs), Level 1", "", md_table(t1), "", "## Test split, Level 2", "", md_table(t2), ""]
    L += [
        "## Val vs test macro",
        "",
        md_table(
            pd.concat(
                [
                    r1[["features", "split", "macro"]].assign(level="L1"),
                    r2[["features", "split", "macro"]].assign(level="L2"),
                ]
            )
        ),
        "",
    ]
    for fs, ct in casc:
        if fs in ("wavlm", "hand_mono", "wavlm_stereo"):
            L += [f"## Cascade, test, {fs} (rows = truth, row-normalised)", "", md_table(ct.reset_index()), ""]
    L += [
        "## Level 1 by stereo pan mode (test, share predicted 'sounds doubled')",
        "",
        md_table(pans),
        "",
        "## Level 1 detection vs layer level (test; -18..-12 dB is the borderline quiet band)",
        "",
        md_table(lvls),
        "",
        "## Single false alarms vs the take's leakage (test; leak = level while silent vs singing)",
        "",
        md_table(leaks),
        "",
        "## Selected settings",
        "",
        md_table(
            pd.DataFrame(
                [
                    {
                        "features": k,
                        "wavlm_layer": "" if v["layer"] is None else str(v["layer"]),
                        "C_L1": v["C1"],
                        "C_L2": v["C2"],
                        "val_macro_L1": v["val_l1"],
                        "val_macro_L2": v["val_l2"],
                    }
                    for k, v in models.items()
                ]
            ),
            fmt="{:.3f}",
        ),
        "",
    ]
    (out / "results.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
