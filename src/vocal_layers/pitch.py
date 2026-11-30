"""Is a real double unison or an octave? Pitch of both takes (CREPE tiny), compared region by region."""

import librosa
import numpy as np

from vocal_layers.timeline import frame_db, loud_frames

PITCH_SR = 16000
PITCH_HOP_S = 0.02
UNISON_TOL_CENTS = 150
OCTAVE_TOL_CENTS = 150
MIN_PITCH_FRAMES = 10
PERIODICITY_MIN = 0.5
CREPE_MODEL = "tiny"


def f0(x: np.ndarray, sr: int) -> np.ndarray:
    """Pitch per PITCH_HOP_S frame (Hz), NaN where unvoiced/unsure: CREPE; frames with periodicity < PERIODICITY_MIN
    or near-silent are dropped."""
    import torch
    import torchcrepe

    y = librosa.resample(x, orig_sr=sr, target_sr=PITCH_SR).astype(np.float32)
    hop = int(PITCH_SR * PITCH_HOP_S)
    f, per = torchcrepe.predict(
        torch.from_numpy(y)[None],
        PITCH_SR,
        hop_length=hop,
        fmin=60,
        fmax=1000,
        model=CREPE_MODEL,
        return_periodicity=True,
        batch_size=1024,
        device="cpu",
    )
    f, per = f[0].numpy(), per[0].numpy()
    db = frame_db(y, PITCH_SR, hop_s=PITCH_HOP_S)[: len(f)]
    loud = loud_frames(db)
    n = min(len(f), len(loud))
    return np.where((per[:n] >= PERIODICITY_MIN) & loud[:n], f[:n], np.nan)


def interval_stats(f_main: np.ndarray, f_layer: np.ndarray, start_s: float, end_s: float) -> dict:
    """Share of co-voiced frames in [start_s, end_s) that are unison / octave / other."""
    a, b = int(start_s / PITCH_HOP_S), int(np.ceil(end_s / PITCH_HOP_S))
    fm, fl = f_main[a:b], f_layer[a:b]
    n = min(len(fm), len(fl))
    fm, fl = fm[:n], fl[:n]
    both = ~np.isnan(fm) & ~np.isnan(fl)
    if both.sum() == 0:
        return {"pitch_frames": 0, "unison_frac": None, "octave_frac": None, "median_interval_cents": None}
    cents = 1200 * np.log2(fl[both] / fm[both])
    return {
        "pitch_frames": int(both.sum()),
        "unison_frac": round(float(np.mean(np.abs(cents) < UNISON_TOL_CENTS)), 3),
        "octave_frac": round(float(np.mean(np.abs(np.abs(cents) - 1200) < OCTAVE_TOL_CENTS)), 3),
        "median_interval_cents": round(float(np.median(cents)), 1),
    }


def real_double_label(stats: dict) -> str:
    """double_real (unison), double_octave, or double_unclear (too little pitch or mostly other intervals)."""
    if stats["pitch_frames"] < MIN_PITCH_FRAMES:
        return "double_unclear"
    if stats["octave_frac"] >= 0.5:
        return "double_octave"
    if stats["unison_frac"] >= 0.5:
        return "double_real"
    return "double_unclear"
