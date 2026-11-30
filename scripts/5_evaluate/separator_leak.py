"""Did the separators gain more on songs they may have been trained on?

5 of the 16 leave-one-song-out songs are in MUSDB18 (its MedleyDB part, all in the train split; LEAKED below, from the
MUSDB18 track list). If a separator had memorised their vocals, separation (rung C -> D) would help them more than
the others. Compares the C -> D gain in per-song macro (WavLM, Level 1) between the two groups, for both separators
and both detectors, with a bootstrap CI (songs resampled within each group). Reads only frozen results, so it
writes straight into results/.

Run:
  uv run scripts/5_evaluate/separator_leak.py
Outputs: results/<version>_separator_leak/leak_check.csv (one row per separator x detector), leak_songs.csv
         (per-song macro on C and D, gain), leak_check.md
"""

import datetime as dt

import numpy as np
import pandas as pd

from vocal_layers.config import PROJECT_ROOT, SEED, VERSION
from vocal_layers.detector import L1_POSITIVE, MACRO_L1
from vocal_layers.report import md_table

LEAKED = [
    "CelestialShore_DieForUs",
    "FacesOnFilm_WaitingForGa",
    "HeladoNegro_MitadDelMundo",
    "Meaxic_TakeAStep",
    "NightPanther_Fire",
]
DETECTORS = {"": "retrained", "_trainedA": "clean-trained"}
SEPARATORS = {"melroformer": "RoFormer", "htdemucs": "HT-Demucs"}
N_BOOT = 5000


def per_song_macro(run_dir) -> pd.Series:
    d = pd.read_csv(run_dir / "metrics_loso.csv")
    d = d[(d.features == "wavlm") & (d.level == "L1") & ~d.song_id.str.startswith("ALL")].set_index("song_id")
    return pd.concat([d[g] if g in L1_POSITIVE else 1 - d[g] for g in MACRO_L1], axis=1).mean(axis=1)


def main() -> None:
    res = PROJECT_ROOT / "results"
    out = res / f"{VERSION}_separator_leak"
    out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)
    rows, songs = [], []
    for suf, det in DETECTORS.items():
        c = per_song_macro(res / f"{VERSION}_scene_C{suf}")
        for sep, sep_name in SEPARATORS.items():
            d = per_song_macro(res / f"{VERSION}_scene_D_{sep}{suf}")
            gain = (d - c).dropna()
            missing = set(LEAKED) - set(gain.index)
            assert not missing, f"leaked songs missing from the results: {missing}"
            leak, other = gain[gain.index.isin(LEAKED)], gain[~gain.index.isin(LEAKED)]
            boot = [
                rng.choice(leak.values, len(leak)).mean() - rng.choice(other.values, len(other)).mean()
                for _ in range(N_BOOT)
            ]
            rows.append(
                {
                    "separator": sep_name,
                    "detector": det,
                    "n_leaked": len(leak),
                    "n_other": len(other),
                    "gain_leaked": leak.mean(),
                    "gain_other": other.mean(),
                    "diff": leak.mean() - other.mean(),
                    "ci_low": np.percentile(boot, 2.5),
                    "ci_high": np.percentile(boot, 97.5),
                    "D_macro_leaked": d[d.index.isin(LEAKED)].mean(),
                    "D_macro_other": d[~d.index.isin(LEAKED)].mean(),
                    "D_macro_all": d.mean(),
                }
            )
            songs.append(
                pd.DataFrame(
                    {
                        "separator": sep_name,
                        "detector": det,
                        "song_id": gain.index,
                        "leaked": gain.index.isin(LEAKED),
                        "macro_C": c.loc[gain.index].values,
                        "macro_D": d.loc[gain.index].values,
                        "gain": gain.values,
                    }
                )
            )
    t = pd.DataFrame(rows)
    t.to_csv(out / "leak_check.csv", index=False)
    pd.concat(songs).to_csv(out / "leak_songs.csv", index=False)

    r = t[(t.separator == "RoFormer") & (t.detector == "retrained")].iloc[0]
    worst = r.ci_high * r.n_leaked / (r.n_leaked + r.n_other)
    L = [
        f"# Separator training-data check ({VERSION})",
        "",
        f"Written {dt.date.today().isoformat()} by scripts/5_evaluate/separator_leak.py from the frozen results in results/.",
        "",
        f"Leaked = in MUSDB18 (train split, MedleyDB part): {', '.join(LEAKED)}.",
        (
            f"Other = the remaining {int(t.n_other.iloc[0])} leave-one-song-out songs, not in MUSDB18 (not "
            "necessarily unheard: HT-Demucs was also trained on unidentified songs, and RoFormer's training data is "
            "unknown)."
        ),
        "",
        (
            "C -> D gain in per-song macro (WavLM, Level 1, leave-one-song-out); difference = leaked - other "
            f"[95% CI, {N_BOOT} bootstrap resamples within each group]."
        ),
        "",
        md_table(
            pd.DataFrame(
                {
                    "separator": t.separator,
                    "detector": t.detector,
                    "leaked songs": [f"{v:+.3f}" for v in t.gain_leaked],
                    "other songs": [f"{v:+.3f}" for v in t.gain_other],
                    "difference [95% CI]": [
                        f"{x.diff:+.3f} [{x.ci_low:+.3f}, {x.ci_high:+.3f}]" for x in t.itertuples()
                    ],
                    "D macro: other / all": [f"{x.D_macro_other:.3f} / {x.D_macro_all:.3f}" for x in t.itertuples()],
                }
            )
        ),
    ]
    L += [
        "",
        (
            f"Bound (RoFormer, retrained): if the leaked songs gained the CI's upper end ({r.ci_high:+.3f}) more "
            f"than clean songs, the {r.n_leaked + r.n_other}-song mean is lifted by at most "
            f"{r.n_leaked}/{r.n_leaked + r.n_other} x {r.ci_high:.3f} = {worst:.3f}."
        ),
    ]
    (out / "leak_check.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"Wrote {out / 'leak_check.md'}")


if __name__ == "__main__":
    main()
