"""Analysis windows and their labels.

Windows: 1 s long, every 0.25 s (centre c = 0.125 + 0.25 k). A window's labels come from the majority of its
central 0.25 s, so the predicted timeline has 0.25 s resolution. Pauses shorter than BRIDGE_S between two regions
with the same level-1 label are bridged (a short breath inside a doubled passage counts as doubled).
"""

import numpy as np

from vocal_layers.labels import level1, level2
from vocal_layers.timeline import HOP_S, read_regions_csv, runs

WIN_S, WIN_HOP_S, LABEL_S = 1.0, 0.25, 0.25
BRIDGE_S = 0.5


def window_centres(duration_s: float) -> np.ndarray:
    n = int(np.ceil(duration_s / WIN_HOP_S))
    return WIN_HOP_S / 2 + WIN_HOP_S * np.arange(n)


def frame_labels(labels_path: str, duration_s: float, layer_gain_db: float = 0.0):
    """Per-frame condition label, level-1 label and layer level (dB as heard in the rendered mix, NaN if none),
    per HOP_S frame, with short pauses bridged. The level-1 label keeps the generated level (quiet-band doubles are
    never re-levelled)."""
    hop_s = HOP_S
    regions = read_regions_csv(labels_path)
    n = int(np.ceil(duration_s / hop_s))
    lab = np.full(n, "silence", dtype=object)
    l1 = np.full(n, "silence", dtype=object)
    lvl = np.full(n, np.nan)
    centres = (np.arange(n) + 0.5) * hop_s
    for r in regions:
        sel = (centres >= r.start_s) & (centres < r.end_s)
        lab[sel], l1[sel] = r.label, level1(r.label, r.params)
        if r.params.get("level_db") is not None and r.label != "chorus":
            lvl[sel] = r.params["level_db"] + layer_gain_db
    max_gap = int(round(BRIDGE_S / hop_s))
    for a, b in runs(l1 == "silence"):
        if a > 0 and b < n and b - a <= max_gap and l1[a - 1] == l1[b] and l1[a - 1] in ("yes", "no"):
            lab[a:b], l1[a:b], lvl[a:b] = lab[a - 1], l1[a - 1], lvl[a - 1]
    return lab, l1, lvl


def window_labels(labels_path: str, duration_s: float, centres: np.ndarray, layer_gain_db: float = 0.0) -> dict:
    """Per window: majority condition label and level-1 label of the central LABEL_S, their share, level-2 label,
    and the layer level (dB, as heard in the rendered mix) where the window is a double."""
    lab, l1, lvl = frame_labels(labels_path, duration_s, layer_gain_db=layer_gain_db)
    out = {"label": [], "l1": [], "l2": [], "label_frac": [], "level_db": []}
    for c in centres:
        a, b = int(round((c - LABEL_S / 2) / HOP_S)), int(round((c + LABEL_S / 2) / HOP_S))
        sl = slice(max(a, 0), min(b, len(lab)))
        seg, seg1 = lab[sl], l1[sl]
        if len(seg) == 0:
            for k, v in (
                ("label", "silence"),
                ("l1", "silence"),
                ("l2", "na"),
                ("label_frac", 1.0),
                ("level_db", np.nan),
            ):
                out[k].append(v)
            continue
        v1, c1 = np.unique(seg1, return_counts=True)
        maj1 = str(v1[np.argmax(c1)])
        in1 = seg[seg1 == maj1]
        v, cnt = np.unique(in1, return_counts=True)
        maj = str(v[np.argmax(cnt)])
        out["label"].append(maj)
        out["l1"].append(maj1)
        out["l2"].append(level2(maj) if maj1 == "yes" else "na")
        out["label_frac"].append(c1.max() / len(seg1))
        lv = lvl[sl][seg1 == maj1]
        out["level_db"].append(float(np.nanmedian(lv)) if np.isfinite(lv).any() else np.nan)
    return {k: np.array(v) for k, v in out.items()}
