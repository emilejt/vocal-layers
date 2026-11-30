"""Voice activity per frame and timeline labels (lists of time regions).

A timeline is a list of Region(start_s, end_s, label, params). It does not depend on a frame rate:
frame labels at any resolution are derived from it later (windows.frame_labels).
"""

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HOP_S = 0.01  # activity frame hop (10 ms)
RMS_WIN_S = 0.04  # RMS window of frame_db
MIN_GAP_S = 0.15  # pauses shorter than this inside a phrase are filled
MIN_BLIP_S = 0.08  # active bits shorter than this are dropped
MIN_REGION_S = 0.10  # timeline regions shorter than this are merged into a neighbour


@dataclass
class Region:
    start_s: float
    end_s: float
    label: str
    params: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------- activity


def frame_db(x: np.ndarray, sr: int, hop_s: float = HOP_S) -> np.ndarray:
    """RMS level (dBFS) of centred windows, one value per hop."""
    hop, half = round(sr * hop_s), round(sr * RMS_WIN_S) // 2
    n = int(np.ceil(len(x) / hop))
    sq = np.concatenate([np.zeros(half), x.astype(np.float64) ** 2, np.zeros(half + hop)])
    c = np.concatenate([[0.0], np.cumsum(sq)])
    centres = np.arange(n) * hop + half
    ms = (c[centres + half] - c[centres - half]) / (2 * half)
    return 10 * np.log10(ms + 1e-12)


def loud_frames(db: np.ndarray, range_db: float = 35.0) -> np.ndarray:
    """Frames within range_db of the loud level (95th percentile) of the same signal."""
    return db > np.percentile(db, 95) - range_db


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, end) frame indices of the True runs, end exclusive."""
    m = np.concatenate([[False], mask.astype(bool), [False]])
    d = np.diff(m.astype(int))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def fill_gaps(mask: np.ndarray, max_frames: int) -> np.ndarray:
    """Fill False runs of at most max_frames that lie between two True runs."""
    out = mask.copy()
    for a, b in runs(~mask):
        if a > 0 and b < len(mask) and b - a <= max_frames:
            out[a:b] = True
    return out


def remove_short(mask: np.ndarray, min_frames: int) -> np.ndarray:
    out = mask.copy()
    for a, b in runs(mask):
        if b - a < min_frames:
            out[a:b] = False
    return out


def activity(x: np.ndarray, sr: int) -> np.ndarray:
    """Is the voice singing in each HOP_S frame? Threshold relative to the take's own levels.

    RAW takes have a noise floor around -45..-60 dBFS, so a fixed 'peak - 40 dB' marks noise as singing.
    Threshold = the higher of (peak - 30 dB) and (noise floor + 12 dB), never above peak - 15 dB.
    """
    db = frame_db(x, sr)
    peak = np.percentile(db, 99)
    floor = max(np.percentile(db, 5), -90.0)
    thr = min(max(peak - 30, floor + 12), peak - 15)
    act = db > thr
    act = fill_gaps(act, round(MIN_GAP_S / HOP_S))
    return remove_short(act, round(MIN_BLIP_S / HOP_S))


def shift_frames(mask: np.ndarray, n: int) -> np.ndarray:
    """Delay a frame mask by n frames (n >= 0)."""
    if n <= 0:
        return mask.copy()
    return np.concatenate([np.zeros(n, bool), mask[:-n]])


# ---------------------------------------------------------------------------- regions


def frames_to_regions(labels: np.ndarray) -> list[Region]:
    """Turn per-HOP_S-frame labels into merged regions; regions shorter than MIN_REGION_S join a neighbour."""
    hop_s, min_s = HOP_S, MIN_REGION_S
    regions: list[Region] = []
    start = 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            regions.append(Region(start * hop_s, i * hop_s, str(labels[start])))
            start = i
    changed = True
    while changed and len(regions) > 1:
        changed = False
        for k, r in enumerate(regions):
            if r.end_s - r.start_s < min_s - 1e-9:
                # absorb into the longer neighbour
                if k == 0:
                    nb = 1
                elif k == len(regions) - 1:
                    nb = k - 1
                else:
                    left, right = regions[k - 1], regions[k + 1]
                    nb = k - 1 if left.end_s - left.start_s >= right.end_s - right.start_s else k + 1
                o = regions[nb]
                o.start_s, o.end_s = min(o.start_s, r.start_s), max(o.end_s, r.end_s)
                del regions[k]
                changed = True
                break
    # merge equal neighbours created by the absorption
    merged: list[Region] = []
    for r in regions:
        if merged and merged[-1].label == r.label:
            merged[-1].end_s = r.end_s
        else:
            merged.append(r)
    return merged


# ---------------------------------------------------------------------------- files


def write_regions_csv(path: Path, regions: list[Region]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["start_s", "end_s", "label", "params"])
        for r in regions:
            w.writerow([f"{r.start_s:.3f}", f"{r.end_s:.3f}", r.label, json.dumps(r.params, sort_keys=True)])


def read_regions_csv(path: Path) -> list[Region]:
    with open(path, encoding="utf-8") as f:
        return [
            Region(float(r["start_s"]), float(r["end_s"]), r["label"], json.loads(r["params"] or "{}"))
            for r in csv.DictReader(f)
        ]


def write_audacity_labels(path: Path, regions: list[Region]) -> None:
    """Audacity label track (File > Import > Labels). Silence regions are left out to keep it readable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in regions:
            if r.label != "silence":
                f.write(f"{r.start_s:.3f}\t{r.end_s:.3f}\t{r.label}\n")
