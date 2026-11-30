"""Window-level features for the baseline detectors (windows: src/vocal_layers/windows.py).

Level: every hand-crafted feature is level-invariant (ratios, normalised correlations, MFCCs without c0, Cosacorr
power ratios), so no absolute loudness reaches the classifier (loudness alone predicts voice count, CountNet).
The embedding path uses a slow AGC.
Mono features use the mid channel (L+R)/2 of the stereo rendering (src/vocal_layers/render.py), stereo features L/R.
"""

import librosa
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import butter, sosfilt

from vocal_layers.timeline import loud_frames
from vocal_layers.windows import WIN_S

ANALYSIS_SR = 16000  # every feature is computed at 16 kHz
HOP = 160  # 10 ms analysis frames
WAVLM_LAYERS = (3, 6, 9, 12)  # hidden layers kept from WavLM Base+ (of 12)


def _frame_index(centres: np.ndarray, n_frames: int) -> list[np.ndarray]:
    """10 ms frame indices inside each 1 s window."""
    out = []
    for c in centres:
        a, b = int(round((c - WIN_S / 2) * ANALYSIS_SR / HOP)), int(round((c + WIN_S / 2) * ANALYSIS_SR / HOP))
        out.append(np.arange(max(a, 0), min(b, n_frames)))
    return out


# ---------------------------------------------------------------------------- Cosacorr (Suda et al. 2022)

COSA_ORDER = 8
COSA_FRAME = 1600  # 100 ms at 16 kHz: room for ~9 periods down to ~90 Hz


def cosacorr_frames(x: np.ndarray, voiced: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per 10 ms frame: the 8 Cosacorr scores (Suda et al., eq. 2-3) and the normalised autocorrelation peak.

    Autocorrelation of a Hann-windowed 100 ms frame; periods start at the autocorrelation peaks (p1 = lag 0,
    p2 = strongest peak for f0 in 70-1000 Hz, later peaks searched near the previous one + T0). Score n =
    (P_{n+1} / P_1) * cosine distance between period 1 and period n+1 resampled to period 1's length.
    Frames that are unvoiced or have no clear period get 0 (as in the paper)."""
    n = len(voiced)
    xp = np.pad(x, (COSA_FRAME // 2, COSA_FRAME))
    frames = sliding_window_view(xp, COSA_FRAME)[::HOP][:n] * np.hanning(COSA_FRAME).astype(np.float32)
    scores = np.zeros((n, COSA_ORDER), np.float32)
    peak = np.zeros(n, np.float32)
    idx = np.flatnonzero(voiced)
    if len(idx) == 0:
        return scores, peak
    spec = np.fft.rfft(frames[idx], 2 * COSA_FRAME)
    ac = np.fft.irfft(np.abs(spec) ** 2)[:, :COSA_FRAME]
    ac /= np.maximum(ac[:, :1], 1e-12)
    lo, hi = ANALYSIS_SR // 1000, ANALYSIS_SR // 70
    t0s = lo + np.argmax(ac[:, lo:hi], axis=1)
    for j, i in enumerate(idx):
        a, t0 = ac[j], int(t0s[j])
        if a[t0] < 0.3:
            continue
        peak[i] = a[t0]
        peaks = [0, t0]
        tol = max(t0 // 5, 1)
        while len(peaks) < COSA_ORDER + 2:
            g = peaks[-1] + t0
            s, e = g - tol, g + tol + 1
            if e >= COSA_FRAME:
                break
            peaks.append(s + int(np.argmax(a[s:e])))
        first = a[: peaks[1]]
        p1 = np.mean(first**2)
        nf = np.linalg.norm(first)
        grid = np.linspace(0, 1, len(first))
        for k in range(1, len(peaks) - 1):
            seg = a[peaks[k] : peaks[k + 1]]
            if len(seg) < 2:
                break
            y = np.interp(grid, np.linspace(0, 1, len(seg)), seg)
            cos = float(first @ y) / max(nf * np.linalg.norm(y), 1e-12)
            scores[i, k - 1] = np.mean(seg**2) / p1 * (1 - cos)
    return scores, peak


# ---------------------------------------------------------------------------- mono features


def _voiced_frames(x: np.ndarray, n: int) -> np.ndarray:
    xp = np.pad(x, (200, 200 + HOP))
    e = sliding_window_view(xp, 400)[::HOP][:n]
    db = 10 * np.log10(np.mean(e**2, axis=1) + 1e-12)
    return loud_frames(db)


def _pool(v: np.ndarray, sel: np.ndarray, fn) -> np.ndarray:
    return fn(v[sel], axis=0) if len(sel) else np.zeros(v.shape[1:], np.float32)


def mono_features(x: np.ndarray, centres: np.ndarray) -> tuple[np.ndarray, list[str]]:
    n = int(np.ceil(len(x) / HOP)) + 1
    voiced = _voiced_frames(x, n)
    cosa, peak = cosacorr_frames(x, voiced)
    cosa_sum = cosa.sum(1)
    mfcc = librosa.feature.mfcc(y=x, sr=ANALYSIS_SR, n_mfcc=21, n_fft=512, hop_length=HOP)[1:].T[:n]  # no c0 (level)
    S = np.abs(librosa.stft(x, n_fft=512, hop_length=HOP)) ** 2
    flat = librosa.feature.spectral_flatness(S=S)[0][:n]
    contrast = librosa.feature.spectral_contrast(S=np.sqrt(S), sr=ANALYSIS_SR).T[:n]
    env = 10 * np.log10(S.sum(0)[:n] + 1e-12)
    mfcc, flat, contrast, env = (
        np.pad(a, [(0, n - len(a))] + [(0, 0)] * (a.ndim - 1), mode="edge") for a in (mfcc, flat, contrast, env)
    )

    rows = []
    for fr in _frame_index(centres, n):
        v = fr[voiced[fr]]
        cs = cosa_sum[v]
        e = env[fr] - env[fr].mean() if len(fr) else np.zeros(1)
        spec = np.abs(np.fft.rfft(e, 100)) ** 2  # 1 Hz bins over the 1 s window
        tot = spec[1:50].sum() + 1e-12
        rows.append(
            np.concatenate(
                [
                    [cs.mean() if len(v) else 0, cs.var() if len(v) else 0],
                    _pool(cosa, v, np.mean),
                    [peak[v].mean() if len(v) else 0, peak[v].std() if len(v) else 0, len(v) / max(len(fr), 1)],
                    _pool(mfcc, v, np.mean),
                    _pool(mfcc, v, np.std),
                    [flat[v].mean() if len(v) else 0, flat[v].std() if len(v) else 0],
                    _pool(contrast, v, np.mean),
                    [spec[2:9].sum() / tot, spec[9:21].sum() / tot],
                ]
            )
        )
    names = (
        ["cosa_sum_mean", "cosa_sum_var"]
        + [f"cosa_{k + 1}" for k in range(COSA_ORDER)]
        + ["acf_peak_mean", "acf_peak_std", "voiced_frac"]
        + [f"mfcc{k + 1}_mean" for k in range(20)]
        + [f"mfcc{k + 1}_std" for k in range(20)]
        + ["flatness_mean", "flatness_std"]
        + [f"contrast{k}" for k in range(7)]
        + ["envmod_2_8hz", "envmod_9_20hz"]
    )
    return np.array(rows, np.float32), names


# ---------------------------------------------------------------------------- stereo features

BANDS_HZ = ((0, 500), (500, 2000), (2000, 5000), (5000, 8000))
MAX_LAG = int(0.05 * ANALYSIS_SR)
MIN_LAG = int(0.002 * ANALYSIS_SR)


def stereo_features(L: np.ndarray, R: np.ndarray, centres: np.ndarray) -> tuple[np.ndarray, list[str]]:
    mid = (L + R) / 2
    n = int(np.ceil(len(L) / HOP)) + 1
    voiced = _voiced_frames(mid, n)
    SL = librosa.stft(L, n_fft=1024, hop_length=HOP)[:, :n]
    SR_ = librosa.stft(R, n_fft=1024, hop_length=HOP)[:, :n]
    freqs = librosa.fft_frequencies(sr=ANALYSIS_SR, n_fft=1024)
    pad = n - SL.shape[1]
    if pad > 0:
        SL, SR_ = np.pad(SL, ((0, 0), (0, pad))), np.pad(SR_, ((0, 0), (0, pad)))
    band_idx = [(freqs >= lo) & (freqs < hi) for lo, hi in BANDS_HZ]
    eL = np.stack([np.sum(np.abs(SL[b]) ** 2, 0) for b in band_idx], 1)
    eR = np.stack([np.sum(np.abs(SR_[b]) ** 2, 0) for b in band_idx], 1)
    cross = np.stack([np.sum(SL[b] * np.conj(SR_[b]), 0) for b in band_idx], 1)
    ild = 10 * np.log10((eL + 1e-10) / (eR + 1e-10))
    em, es = np.abs(SL + SR_) ** 2, np.abs(SL - SR_) ** 2
    sm = np.maximum(10 * np.log10(es.sum(0) / (em.sum(0) + 1e-12) + 1e-12), -60)

    rows = []
    for c, fr in zip(centres, _frame_index(centres, n)):
        v = fr[voiced[fr]]
        if len(v):
            icc = np.abs(cross[v].sum(0)) / np.sqrt(eL[v].sum(0) * eR[v].sum(0) + 1e-20)
            ild_m, ild_s = ild[v].mean(0), ild[v].std(0)
            sm_m, sm_s = sm[v].mean(), sm[v].std()
        else:
            icc, ild_m, ild_s, sm_m, sm_s = np.ones(4), np.zeros(4), np.zeros(4), -60.0, 0.0
        a, b = int(max((c - WIN_S / 2) * ANALYSIS_SR, 0)), int(min((c + WIN_S / 2) * ANALYSIS_SR, len(L)))
        l, r = L[a:b], R[a:b]
        xc0, xcmax, lag_ms = 1.0, 1.0, 0.0
        if b - a > 2 * MAX_LAG and np.any(l) and np.any(r):
            nfft = 1 << int(np.ceil(np.log2(2 * len(l))))
            xc = np.fft.irfft(np.fft.rfft(l, nfft) * np.conj(np.fft.rfft(r, nfft)), nfft)
            xc /= np.sqrt(np.sum(l**2) * np.sum(r**2)) + 1e-12
            # A voice's own periodicity gives symmetric peaks (same at +lag and -lag); a delayed copy panned
            # off-centre gives a one-sided peak. So measure the asymmetry, not the raw peak.
            lags = np.arange(MIN_LAG, MAX_LAG + 1)
            asym = np.abs(xc[lags % nfft] - xc[-lags % nfft])
            k = int(np.argmax(asym))
            xc0, xcmax, lag_ms = xc[0], asym[k], lags[k] / ANALYSIS_SR * 1000
        rows.append(np.concatenate([icc, ild_m, ild_s, [sm_m, sm_s, xc0, xcmax, lag_ms]]))
    names = (
        [f"icc_b{k}" for k in range(4)]
        + [f"ild_mean_b{k}" for k in range(4)]
        + [f"ild_std_b{k}" for k in range(4)]
        + ["side_mid_db_mean", "side_mid_db_std", "lr_xcorr0", "lr_xcorr_asym_2_50ms", "lr_xcorr_asym_lag_ms"]
    )
    return np.array(rows, np.float32), names


# ---------------------------------------------------------------------------- echo / delay tracking

ECHO_N, ECHO_H = 2048, 512  # 128 ms frames every 32 ms (16 kHz)
ECHO_CONTEXT_S = 2.0  # context per window (centred)
ECHO_LAGS_MS = (8, 60)  # delayed-copy search range
ECHO_BAND_HZ = (2500, 7500)


def echo_frames(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per 128 ms frame of the 2.5-7.5 kHz band: autocorrelation over 8-60 ms lags of the spectrally whitened
    signal, and a weight favouring loud, noise-like frames (consonants, breaths).

    A copy made by delaying the waveform (tape-style ADT, chorus) shares its noise with the original, so it shows
    as an autocorrelation peak at the delay. Two real takes have independent noise: no peak. A phase-vocoder
    pitch shift (the pitchshift ADT) re-synthesises the noise and removes the peak too (scripts/4_features/echo_test.py:
    0.31 at a pure 30 ms delay, 0.13-0.16 with drift only, 0.03 with a 10-cent pitch shift, same as a single voice)."""
    from scipy.ndimage import uniform_filter1d

    sos = butter(4, list(ECHO_BAND_HZ), btype="band", fs=ANALYSIS_SR, output="sos")
    bnd = sosfilt(sos, x).astype(np.float32)
    fr = sliding_window_view(np.pad(bnd, (0, ECHO_N)), ECHO_N)[::ECHO_H] * np.hanning(ECHO_N).astype(np.float32)
    P = np.abs(np.fft.rfft(fr, 2 * ECHO_N)) ** 2
    W = P / (uniform_filter1d(P, size=41, axis=1) + 1e-12)  # keep echo ripple, drop the spectral envelope
    W[:, : int(ECHO_BAND_HZ[0] / (ANALYSIS_SR / (2 * ECHO_N)))] = 0
    lags = np.arange(ECHO_LAGS_MS[0] * ANALYSIS_SR // 1000, ECHO_LAGS_MS[1] * ANALYSIS_SR // 1000 + 1)
    ac = np.fft.irfft(W, axis=1)
    ac = (ac[:, lags] / np.maximum(ac[:, :1], 1e-12)).astype(np.float32)
    band = slice(320, 960)
    e = P.sum(1)
    flat = np.exp(np.mean(np.log(P[:, band] + 1e-12), 1)) / (np.mean(P[:, band], 1) + 1e-12)
    w = e * flat * (e > np.percentile(e, 50))
    t = (np.arange(len(fr)) * ECHO_H + ECHO_N / 2) / ANALYSIS_SR
    return ac, w.astype(np.float32), t


def echo_curves(x: np.ndarray, centres: np.ndarray) -> tuple[np.ndarray, list]:
    """lags_ms, and per window (2 s context) either None (no usable frame) or (weighted autocorrelation curve over
    lags_ms, per-frame autocorrelation, frame weights)."""
    ac, w, t = echo_frames(x)
    lags_ms = np.arange(ECHO_LAGS_MS[0], ECHO_LAGS_MS[1] + 1 / 16, 1 / 16)[: ac.shape[1]]
    out = []
    for c in centres:
        sel = (t >= c - ECHO_CONTEXT_S / 2) & (t < c + ECHO_CONTEXT_S / 2) & (w > 0)
        if not sel.any():
            out.append(None)
            continue
        ww = w[sel] / w[sel].sum()
        out.append(((ac[sel] * ww[:, None]).sum(0), ac[sel], ww))
    return lags_ms, out


def delay_features(x: np.ndarray, centres: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Per window (2 s context): strength, lag and sharpness of a shared-noise echo, the strongest echo in the
    chorus zone (8-20 ms), and how much the per-frame echo lag moves (stable = ADT, swinging = chorus)."""
    lags_ms, windows = echo_curves(x, centres)
    short = lags_ms <= 20
    rows = []
    for win in windows:
        if win is None:
            rows.append(np.zeros(5, np.float32))
            continue
        curve, ac_sel, ww = win
        k = int(np.argmax(curve))
        per_frame = lags_ms[np.argmax(ac_sel, 1)]
        rows.append(
            np.array(
                [
                    curve[k],
                    lags_ms[k],
                    curve[k] - np.median(curve),
                    curve[short].max(),
                    np.sqrt(np.sum(ww * (per_frame - np.sum(ww * per_frame)) ** 2)),
                ],
                np.float32,
            )
        )
    names = ["echo_peak", "echo_lag_ms", "echo_sharpness", "echo_peak_8_20ms", "echo_lag_spread_ms"]
    return np.array(rows, np.float32), names


# ---------------------------------------------------------------------------- embedding input


def agc(x: np.ndarray, sr: int = ANALYSIS_SR, win_s: float = 1.0, max_boost_db: float = 30.0) -> np.ndarray:
    """Slow automatic gain: divide by a 1 s moving RMS so sections differ less in level; silence is not boosted
    beyond max_boost_db above the loud parts."""
    w = int(win_s * sr)
    c = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    i = np.arange(len(x))
    a, b = np.clip(i - w // 2, 0, len(x)), np.clip(i + w // 2, 0, len(x))
    rms = np.sqrt((c[b] - c[a]) / np.maximum(b - a, 1))
    floor = np.percentile(rms, 95) * 10 ** (-max_boost_db / 20)
    return (x / np.maximum(rms, floor + 1e-9)).astype(np.float32)
