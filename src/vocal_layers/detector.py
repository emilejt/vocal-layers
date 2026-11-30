"""Window-level detector shared by the evaluation scripts: feature sets, condition groups, model, model selection.

Model: QuantileTransformer(normal) + class-balanced logistic regression, probabilities median-smoothed over 3
windows, threshold 0.5. Model selection uses a macro score (mean of the per-condition correct rates), so it does not
depend on how much chorus or ADT the data has. The WavLM layer and C are picked on the val split (not nested in
leave-one-song-out).
"""

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer

from vocal_layers.features import WAVLM_LAYERS

C_GRID = (0.001, 0.01, 0.1, 1.0)
STEREO_PREFIX = ("icc_", "ild_", "side_mid", "lr_xcorr")
ECHO_PREFIX = ("echo_",)
L1_GROUPS = ["single", "chorus", "adt", "adt_pair", "real_unison", "real_octave", "real_unclear"]
L1_POSITIVE = {"adt", "adt_pair", "real_unison", "real_octave", "real_unclear", "adt_tape"}
EXTRA_GROUPS = ["adt_tape", "chorus_borderline", "quiet_adt", "quiet_real"]
L2_GROUPS = ["adt", "adt_pair", "real_unison", "real_octave", "real_unclear", "adt_tape"]
MACRO_L1 = ["single", "chorus", "adt", "adt_pair", "real_unison"]  # octave/unclear are too small to weigh equally
MACRO_L2 = ["adt", "adt_pair", "real_unison"]
LEVEL_GROUPS = ["adt", "adt_pair", "real_unison", "quiet_adt", "quiet_real"]  # doubles in the level table
LEVEL_BINS = [-18, -15, -12, -9, -6, -3, 1.5]  # dB re the main take; split_backing doubles reach +1 dB


# ---------------------------------------------------------------------------- data


def group_of(meta: pd.DataFrame) -> np.ndarray:
    lab, l1, method = meta.label.to_numpy(), meta.l1.to_numpy(), meta.method.to_numpy()
    pair = meta.pair.astype(str).eq("True").to_numpy()
    g = np.full(len(meta), "", dtype=object)
    g[lab == "single"] = "single"
    g[(lab == "chorus") & (l1 == "no")] = "chorus"
    g[(lab == "chorus") & (l1 == "ignore")] = "chorus_borderline"
    adt = lab == "double_artificial"
    g[adt & (method == "pitchshift") & ~pair] = "adt"
    g[adt & (method == "pitchshift") & pair] = "adt_pair"
    g[adt & (method == "tape")] = "adt_tape"
    g[adt & (l1 == "ignore")] = "quiet_adt"
    g[lab == "double_real"] = "real_unison"
    g[lab == "double_octave"] = "real_octave"
    g[lab == "double_unclear"] = "real_unclear"
    g[np.isin(lab, ["double_real", "double_octave", "double_unclear"]) & (l1 == "ignore")] = "quiet_real"
    g[np.isin(l1, ["silence"]) | (lab == "ignore")] = ""
    return g


def load_features(features_dir, rung: str = "A"):
    """Feature sets of a rung (hand-crafted subsets + one entry per WavLM layer) and the window table."""
    suffix = "" if rung == "A" else f"_{rung}"
    hand = np.load(features_dir / f"hand{suffix}.npz", allow_pickle=True)
    meta = pd.DataFrame({k[5:]: hand[k] for k in hand.files if k.startswith("meta_")})
    names = list(hand["names"])
    X = hand["X"].astype(np.float32)
    idx = lambda pred: [i for i, n in enumerate(names) if pred(n)]
    stereo = idx(lambda n: n.startswith(STEREO_PREFIX))
    echo = idx(lambda n: n.startswith(ECHO_PREFIX))
    mono = [i for i in range(len(names)) if i not in stereo]
    cosa = idx(lambda n: n.startswith(("cosa_", "acf_peak", "voiced_frac")))
    sets = {
        "cosacorr": X[:, cosa],
        "hand_mono": X[:, mono],
        "hand_stereo": X,
        "_stereo": X[:, stereo],
        "_echo": X[:, echo],
    }
    w = np.load(features_dir / f"wavlm{suffix}.npz", allow_pickle=True)
    if not (w["meta_example_id"] == hand["meta_example_id"]).all():
        raise SystemExit("hand.npz and wavlm.npz windows do not line up; re-extract")
    for l in WAVLM_LAYERS:
        sets[f"wavlm_L{l}"] = np.concatenate([w[f"L{l}_mean"], w[f"L{l}_std"]], 1).astype(np.float32)
    for c in ("centre_s", "label_frac", "level_db", "layer_gain_db", "main_leak_db"):
        meta[c] = pd.to_numeric(meta[c], errors="coerce")
    meta["heldout"] = meta.heldout.astype(str).eq("True")
    meta["group"] = group_of(meta)
    return sets, meta


def trainable_masks(meta: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Windows Level 1 and Level 2 are trained on: labelled, not held out (tape ADT), not borderline/silence."""
    grp, heldout = meta.group.to_numpy(), meta.heldout.to_numpy()
    trainable1 = np.isin(meta.l1, ["yes", "no"]) & ~heldout & (grp != "")
    trainable2 = (meta.l1 == "yes").to_numpy() & ~heldout & (grp != "")
    return trainable1, trainable2


# ---------------------------------------------------------------------------- model + metrics


def fit(X, y, C):
    clf = make_pipeline(
        QuantileTransformer(output_distribution="normal", subsample=200_000, random_state=0),
        LogisticRegression(C=C, class_weight="balanced", max_iter=3000),
    )
    return clf.fit(X, y)


def smooth(meta: pd.DataFrame, prob: np.ndarray) -> np.ndarray:
    out = prob.copy()
    for idx in meta.groupby("example_id").indices.values():
        order = idx[np.argsort(meta.centre_s.to_numpy()[idx])]
        out[order] = median_filter(prob[order], size=3, mode="nearest")
    return out


def rates(groups: np.ndarray, pred: np.ndarray, names) -> dict:
    return {g: (float(pred[groups == g].mean()) if (groups == g).any() else np.nan) for g in names}


def l1_macro(groups, pred) -> float:
    r = rates(groups, pred, MACRO_L1)
    correct = [(v if g in L1_POSITIVE else 1 - v) for g, v in r.items() if not np.isnan(v)]
    return float(np.mean(correct))


def l2_macro(groups, pred_takes) -> float:
    r = rates(groups, pred_takes, MACRO_L2)
    correct = [(v if g.startswith("real") else 1 - v) for g, v in r.items() if not np.isnan(v)]
    return float(np.mean(correct))


# ---------------------------------------------------------------------------- model selection


def pick_C(X, tr, va, y, score, meta: pd.DataFrame):
    """Best (val score, C, fitted model) over C_GRID; ties keep the smaller C."""
    grp = meta.group.to_numpy()
    m = meta[va].reset_index(drop=True)
    best = None
    for C in C_GRID:
        clf = fit(X[tr], y[tr], C)
        s = score(grp[va], (smooth(m, clf.predict_proba(X[va])[:, 1]) >= 0.5).astype(int))
        if best is None or s > best[0]:
            best = (s, C, clf)
    return best


def select_wavlm_layer(sets: dict, tr, va, y, meta: pd.DataFrame) -> tuple[int, list[dict]]:
    """WavLM layer with the best Level 1 val macro (each layer at its best C); ties keep the earlier layer.
    Returns the layer and one row per layer (layer, C, val_macro)."""
    rows, best = [], None
    for l in WAVLM_LAYERS:
        s, C, _ = pick_C(sets[f"wavlm_L{l}"], tr, va, y, l1_macro, meta)
        rows.append({"layer": l, "C": C, "val_macro": s})
        if best is None or s > best[0]:
            best = (s, l)
    return best[1], rows
