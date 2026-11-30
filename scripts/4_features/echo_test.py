"""Shared-noise echo, controlled test: which kinds of copy leave an echo that the echo_* features can find?

Each case adds one copy at the same level (0 dB) to a dry take, at a 30 ms delay (CASES below). Takes: 20 single
examples and 20 same-singer real doubles from songs without bleed (with bleed, each microphone hears the other take,
and the shared leakage would fake an echo), drawn at random from data/<version>_index.csv. The echo is measured with
vocal_layers.features.echo_curves (2.5-7.5 kHz whitened autocorrelation, as in the features), per 1 s window:
  at_delay   strongest value within 30 +- 5 ms (drift and tape modulation move the echo off exactly 30 ms)
  peak       maximum over 8-60 ms (the echo_peak feature; without an echo it is the noise floor, near 10 ms)
Per take: median over windows; summary: median and IQR over takes.

Run:
  uv run scripts/4_features/echo_test.py
Outputs: outputs/baselines/<version>_echo_test/echo_test.md, echo_test_summary.csv (per case), echo_test.csv (per take
         x case), audio/<case>.flac (the first take, for listening; not frozen)
Freeze: uv run scripts/freeze_results.py --run medleyvox_v2_echo_test
"""

import datetime as dt
from math import gcd

import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from tqdm import tqdm

from vocal_layers.audio import load_audio, save_audio, to_mono
from vocal_layers.conditions import adt_layer, variable_delay
from vocal_layers.config import SEED, VERSION, load_paths
from vocal_layers.features import ANALYSIS_SR, echo_curves
from vocal_layers.report import md_table
from vocal_layers.windows import window_centres

DELAY_MS = 30.0
NEAR_MS = 5.0
N_TAKES = 20
CASES = {
    "single": "the take alone",
    "delay": "pure 30 ms delay",
    "delay_drift_1ms": "30 ms +- 1 ms slow drift, no pitch shift",
    "delay_drift_2ms": "30 ms +- 2 ms drift, no pitch shift",
    "delay_pitch_10c": "30 ms + 10-cent pitch shift, no drift",
    "adt_ours": "the generator's ADT: 30 ms + 10-cent pitch shift + 1 ms drift",
    "tape_adt": "tape-style ADT: 30 ms, +-2.5 ms varispeed modulation, 10 kHz low-pass",
    "two_real_takes": "a same-singer real double, layer re-levelled to the main take",
}
ADT = {  # pitchshift-method parameters per case (conditions.adt_layer)
    "delay_drift_1ms": {"cents": 0.0, "drift_ms": 1.0},
    "delay_drift_2ms": {"cents": 0.0, "drift_ms": 2.0},
    "delay_pitch_10c": {"cents": 10.0, "drift_ms": 0.0},
    "adt_ours": {"cents": 10.0, "drift_ms": 1.0},
}
TAPE = {"method": "tape", "delay_ms": DELAY_MS, "mod_ms": 2.5, "mod_period_s": 1.5, "lowpass_hz": 10000.0}


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12)


def copy_of(x: np.ndarray, sr: int, case: str, rng: np.random.Generator) -> np.ndarray:
    if case == "delay":
        return variable_delay(x, np.full(len(x), DELAY_MS * sr / 1000))
    if case == "tape_adt":
        return adt_layer(x, sr, TAPE, rng)[0]
    return adt_layer(x, sr, {"method": "pitchshift", "delay_ms": DELAY_MS, **ADT[case]}, rng)[0]


def measure(x: np.ndarray, sr: int) -> dict:
    g = gcd(sr, ANALYSIS_SR)
    y = resample_poly(x, ANALYSIS_SR // g, sr // g).astype(np.float32)
    lags_ms, windows = echo_curves(y, window_centres(len(y) / ANALYSIS_SR))
    near = np.abs(lags_ms - DELAY_MS) <= NEAR_MS
    curves = [win[0] for win in windows if win is not None]
    rows = [(c[near].max(), c.max(), lags_ms[int(np.argmax(c))]) for c in curves]
    at, peak, lag = np.median(np.array(rows), axis=0)
    return {"at_delay": float(at), "peak": float(peak), "peak_lag_ms": float(lag), "windows": len(rows)}


def main() -> None:
    paths = load_paths()
    out = paths["outputs_dir"] / "baselines" / f"{VERSION}_echo_test"
    ix = pd.read_csv(paths["data_dir"] / f"{VERSION}_index.csv", keep_default_na=False)
    singles = ix[ix.condition == "single"].sample(N_TAKES, random_state=SEED)
    reals = ix[
        (ix.condition == "double_real") & (ix.singer_setup == "same_singer") & ~ix.has_bleed.astype(str).eq("True")
    ].sample(N_TAKES, random_state=SEED)

    def save_example(case, mix, sr):
        save_audio(out / "audio" / f"{case}.flac", mix / max(1.0, float(np.abs(mix).max())), sr)

    rows = []
    for i, r in enumerate(tqdm(list(singles.itertuples()), desc="single takes")):
        audio, sr = load_audio(r.main_path)
        x = to_mono(audio)
        for case in list(CASES)[:-1]:
            mix = x if case == "single" else x + copy_of(x, sr, case, np.random.default_rng([SEED, i]))
            rows.append({"case": case, "example_id": r.example_id, **measure(mix, sr)})
            if i == 0:
                save_example(case, mix, sr)
    for i, r in enumerate(tqdm(list(reals.itertuples()), desc="real doubles")):
        (m, sr), (layer, sr2) = load_audio(r.main_path), load_audio(r.layer_path)
        if sr2 != sr:
            raise SystemExit(f"sample rates differ in {r.example_id}")
        m, layer = to_mono(m), to_mono(layer)
        n = min(len(m), len(layer))
        mix = m[:n] + layer[:n] * (rms(m[:n]) / rms(layer[:n]))
        rows.append({"case": "two_real_takes", "example_id": r.example_id, **measure(mix, sr)})
        if i == 0:
            save_example("two_real_takes", mix, sr)
    per = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    per.to_csv(out / "echo_test.csv", index=False)

    q = lambda p: lambda s: s.quantile(p)
    summary = (
        per.groupby("case", sort=False)
        .agg(
            takes=("at_delay", "size"),
            at_delay=("at_delay", "median"),
            at_delay_q25=("at_delay", q(0.25)),
            at_delay_q75=("at_delay", q(0.75)),
            peak=("peak", "median"),
            peak_q25=("peak", q(0.25)),
            peak_q75=("peak", q(0.75)),
            peak_lag_ms=("peak_lag_ms", "median"),
        )
        .reset_index()
    )
    summary.to_csv(out / "echo_test_summary.csv", index=False)

    table = pd.DataFrame(
        {
            "copy (30 ms)": summary.case,
            "what": summary.case.map(CASES),
            "takes": summary.takes,
            "echo at the delay (25-35 ms): median [IQR]": [
                f"{s.at_delay:.3f} [{s.at_delay_q25:.3f}, {s.at_delay_q75:.3f}]" for s in summary.itertuples()
            ],
            "echo peak, 8-60 ms: median [IQR]": [
                f"{s.peak:.3f} [{s.peak_q25:.3f}, {s.peak_q75:.3f}]" for s in summary.itertuples()
            ],
            "peak lag (ms)": [f"{v:.1f}" for v in summary.peak_lag_ms],
        }
    )
    L = [
        f"# Shared-noise echo, controlled test ({VERSION})",
        "",
        (
            f"Written {dt.date.today().isoformat()} by scripts/4_features/echo_test.py. Each copy is added at 0 dB to "
            "a dry take; values are per-take medians over 1 s windows, then the median and IQR over takes. 'at the "
            "delay' = strongest whitened 2.5-7.5 kHz autocorrelation within 30 +- 5 ms; 'peak' = its maximum over "
            "8-60 ms (the echo_peak feature)."
        ),
        "",
        md_table(table),
        "",
    ]
    (out / "echo_test.md").write_text("\n".join(L), encoding="utf-8")
    print(f"Wrote {out / 'echo_test.md'}")


if __name__ == "__main__":
    main()
