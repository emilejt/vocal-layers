"""How many dB does the detection-vs-level curve move between two runs on the same windows?

For the level-placement check: each rung with the layer level before the inserts vs on the fader (PAIRS below). The
macro leaves out the quiet bands, so it can stay flat while the curve moves; this measures the move directly.
Data: the test-split WavLM predictions of both runs (predictions_test_wavlm.csv; outputs/, else the frozen copy in
results/), doubled windows only, level = the layer level as heard (window metadata of the features). Per family
(adt / real) and run, a logistic fit of "called doubled" against level gives
  L50, L80   the level (dB re the main take) at which 50% / 80% of windows are called doubled
  shift      new minus old (positive = the new run needs a louder double for the same detection rate)
with 95% CIs from a paired bootstrap over examples. L values outside -18..0 dB are extrapolated (marked *).

Run:
  uv run scripts/5_evaluate/level_shift.py
Outputs: outputs/baselines/<version>_level_shift/level_shift.md, level_shift.csv, level_bins.csv
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from vocal_layers.config import PROJECT_ROOT, VERSION, load_paths
from vocal_layers.detector import LEVEL_BINS, LEVEL_GROUPS
from vocal_layers.report import md_table

PAIRS = [  # old:new, retrained and clean-trained; D (Kaggle rerun) retrained only
    *(f"{VERSION}_scene_{r}{t}:{VERSION}_scene_{r}_fader{t}" for r in ("C", "B") for t in ("", "_trainedA")),
    f"{VERSION}_scene_D_melroformer:{VERSION}_scene_D_melroformer_fader",
]
N_BOOT = 1000


def predictions(run: str, base) -> pd.DataFrame:
    for d in (base / run, PROJECT_ROOT / "results" / run):
        if (d / "predictions_test_wavlm.csv").exists():
            return pd.read_csv(d / "predictions_test_wavlm.csv")
    raise SystemExit(f"no predictions_test_wavlm.csv for {run}")


def levels_at(p: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Levels where a logistic fit of y on x reaches each probability in p (NaN if all windows agree)."""
    if len(np.unique(y)) < 2:
        return np.full(len(p), np.nan)
    m = LogisticRegression(C=1e6).fit(x[:, None], y)
    b0, b1 = m.intercept_[0], m.coef_[0, 0]
    return (np.log(p / (1 - p)) - b0) / b1 if b1 > 0 else np.full(len(p), np.nan)


def fmt(v: float, ci, level: bool = True) -> str:
    star = "*" if level and not -18 <= v <= 0 else ""
    return f"{v:+.1f}{star} [{ci[0]:+.1f}, {ci[1]:+.1f}]"


def main() -> None:
    paths = load_paths()
    base = paths["outputs_dir"] / "baselines"
    out = base / f"{VERSION}_level_shift"
    out.mkdir(parents=True, exist_ok=True)

    hand = np.load(paths["generated_root"] / f"{VERSION}_features" / "hand.npz", allow_pickle=True)
    lv = pd.DataFrame(
        {
            "example_id": hand["meta_example_id"],
            "centre_s": hand["meta_centre_s"].astype(float),
            "level_db": pd.to_numeric(hand["meta_level_db"], errors="coerce"),
        }
    )  # incl. renderer gain
    rng = np.random.default_rng(0)
    probs = np.array([0.5, 0.8])
    rows, bins = [], []
    for pair in PAIRS:
        old, new = pair.split(":")
        a, b = predictions(old, base), predictions(new, base)
        if not (a[["example_id", "centre_s", "group"]].equals(b[["example_id", "centre_s", "group"]])):
            raise SystemExit(f"{old} and {new} windows do not line up")
        d = a[["example_id", "centre_s", "group"]].assign(
            old=(a.p_doubled >= 0.5).astype(int), new=(b.p_doubled >= 0.5).astype(int)
        )
        d = (
            d[d.group.isin(LEVEL_GROUPS)]
            .merge(lv, on=["example_id", "centre_s"], how="left")
            .dropna(subset=["level_db"])
        )
        d["family"] = np.where(d.group.str.contains("real"), "real", "adt")
        d["level_bin"] = pd.cut(d.level_db, LEVEL_BINS, right=False)
        bins.append(
            d.groupby(["family", "level_bin"], observed=True)[["old", "new"]].agg(["mean", "size"]).assign(pair=pair)
        )
        for fam, g in d.groupby("family"):
            ex = g.example_id.unique()
            by_ex = {e: i for e, i in g.groupby("example_id").indices.items()}
            x = g.level_db.to_numpy()
            est = {k: levels_at(probs, x, g[k].to_numpy()) for k in ("old", "new")}
            boot = []
            for _ in range(N_BOOT):
                idx = np.concatenate([by_ex[e] for e in rng.choice(ex, len(ex))])
                lo, ln = (levels_at(probs, x[idx], g[k].to_numpy()[idx]) for k in ("old", "new"))
                boot.append(np.concatenate([lo, ln, ln - lo]))
            boot = np.array(boot)
            ci = np.nanpercentile(boot, [2.5, 97.5], axis=0).T
            vals = np.concatenate([est["old"], est["new"], est["new"] - est["old"]])
            rows.append(
                {
                    "pair": pair,
                    "family": fam,
                    "n_windows": len(g),
                    "n_examples": len(ex),
                    **{
                        f"{k}_{q}": v
                        for (k, q), v in zip([(k, q) for k in ("old", "new", "shift") for q in ("L50", "L80")], vals)
                    },
                    **{f"ci_{i}": tuple(np.round(c, 2)) for i, c in enumerate(ci)},
                }
            )

    res = pd.DataFrame(rows)
    res.to_csv(out / "level_shift.csv", index=False)
    pd.concat(bins).to_csv(out / "level_bins.csv")
    L = [
        "# Detection-vs-level curve: shift between runs (test split, WavLM)",
        "",
        (
            "L50 / L80 = layer level (dB re main) at which 50% / 80% of windows are called doubled (logistic fit). "
            "shift = new - old; positive = the new run needs a louder double. [95% CI, paired bootstrap over examples]; "
            "* = level outside -18..0 dB (extrapolated)."
        ),
        "",
    ]
    cis = [[getattr(r, f"ci_{i}") for i in range(6)] for r in res.itertuples()]
    shifts = pd.DataFrame(
        {
            "old -> new": res.pair.str.replace(":", " -> "),
            "family": res.family,
            "windows": res.n_windows,
            "old L50": [fmt(v, c[0]) for v, c in zip(res.old_L50, cis)],
            "new L50": [fmt(v, c[2]) for v, c in zip(res.new_L50, cis)],
            "shift L50": [fmt(v, c[4], False) for v, c in zip(res.shift_L50, cis)],
            "old L80": [fmt(v, c[1]) for v, c in zip(res.old_L80, cis)],
            "new L80": [fmt(v, c[3]) for v, c in zip(res.new_L80, cis)],
            "shift L80": [fmt(v, c[5], False) for v, c in zip(res.shift_L80, cis)],
        }
    )
    L += [md_table(shifts), "", "## Binned (share called doubled; old vs new)", ""]
    for pair, g in pd.concat(bins).groupby("pair", sort=False):
        t = g.drop(columns="pair")
        t.columns = [f"{a}_{b}" for a, b in t.columns]
        t = t.reset_index()[["family", "level_bin", "old_mean", "new_mean", "old_size"]]
        t.columns = ["family", "level", "old", "new", "windows"]
        L += [f"**{pair.replace(':', ' -> ')}**", "", md_table(t), ""]
    (out / "level_shift.md").write_text("\n".join(L), encoding="utf-8")
    print(f"Wrote {out / 'level_shift.md'}")


if __name__ == "__main__":
    main()
