"""Building blocks for the generated conditions: every example = main take + an added layer (or a mirrored pair of
layers) that is switched on and off between phrases.

  single              no layer
  double_artificial   ADT copy of the main take. method 'pitchshift' (static detune + slowly drifting delay, used
                      for training); method 'tape' (no pitch shifter: pitch wobble comes from a varispeed-style
                      modulated delay, plus tape-like low-pass; HELD OUT from training to test generalisation);
                      'pair' = two independent ADT copies meant to be panned left/right around the lead
  chorus              wet signal of a chorus effect
  double_real         a second real take (same-singer or different-singer unison); octave unison is labelled
                      double_octave by pitch analysis (src/vocal_layers/pitch.py), double_unclear when pitch cannot
                      decide

Borderline bands: CHORUS_BORDERLINE (settings that sounded close to two voices) and DOUBLE_QUIET_DB (a layer
barely audible on a dry voice); how they are labelled: labels.py.

All ranges live here so the generator and the listening previews use the same numbers.
"""

import numpy as np
import pedalboard

from vocal_layers.timeline import HOP_S, fill_gaps, frame_db, runs

# ---------------------------------------------------------------------------- setting ranges

# Artificial double (pitchshift method). 'cents' is a static detune with random sign; the slow delay drift adds a
# small pitch wobble on top. |cents| + wobble stays within MAX_SPREAD_CENTS.
ADT_RANGE = {
    "delay_ms": (18.0, 45.0),
    "cents_abs": (3.0, 18.0),
    "drift_ms": (0.0, 2.0),  # +- around delay_ms
}
DRIFT_PERIOD_S = 4.0
MAX_SPREAD_CENTS = 20.0

# Tape-style ADT (held out): base delay plus a varispeed-like modulation; the changing delay alone bends pitch.
TAPE_RANGE = {
    "delay_ms": (20.0, 40.0),
    "mod_ms": (1.5, 4.0),  # +- delay modulation
    "mod_period_s": (0.8, 2.5),  # time between random modulation targets (wobble typically 5-15 cents)
    "lowpass_hz": (7000.0, 12000.0),
}

# Level of a double's layer relative to the main take. Main band is labelled; quiet band is borderline.
DOUBLE_LEVEL_DB = (-12.0, 0.0)
DOUBLE_QUIET_DB = (-18.0, -12.0)
P_QUIET = 0.2

CHORUS_RANGE = {  # main range: clearly 'one voice with an effect'
    "rate_hz": (0.25, 1.2),
    "depth": (0.1, 0.35),
    "centre_delay_ms": (7.0, 20.0),
    "feedback": (0.0, 0.3),
    "level_db": (-8.0, -2.5),
}
CHORUS_BORDERLINE = {  # 1-2 of these replace the main draw in a borderline example
    "rate_hz": (1.2, 1.6),
    "depth": (0.35, 0.45),
    "level_db": (-2.5, -1.5),
}
P_CHORUS_BORDERLINE = 0.2

P_PAIR = 0.25  # share of pitchshift ADT examples that are a mirrored pair

# Switching the layer on/off: only in pauses >= MIN_SWITCH_GAP_S, and every on/off stretch lasts >= MIN_STRETCH_S.
MIN_SWITCH_GAP_S = 0.20
MIN_STRETCH_S = 1.0
FADE_S = 0.02
P_ALL_ON = 0.20


def _u(rng: np.random.Generator, lo_hi: tuple[float, float]) -> float:
    return float(rng.uniform(*lo_hi))


def sample_level(rng: np.random.Generator) -> tuple[float, bool]:
    """Layer level for a double, and whether it falls in the quiet (borderline) band."""
    if rng.random() < P_QUIET:
        return round(_u(rng, DOUBLE_QUIET_DB), 2), True
    return round(_u(rng, DOUBLE_LEVEL_DB), 2), False


def sample_adt(rng: np.random.Generator) -> dict:
    return {
        "method": "pitchshift",
        "delay_ms": round(_u(rng, ADT_RANGE["delay_ms"]), 2),
        "cents": round(_u(rng, ADT_RANGE["cents_abs"]) * rng.choice([-1, 1]), 2),
        "drift_ms": round(_u(rng, ADT_RANGE["drift_ms"]), 2),
    }


def sample_tape(rng: np.random.Generator) -> dict:
    return {"method": "tape", **{k: round(_u(rng, v), 2) for k, v in TAPE_RANGE.items()}}


def sample_chorus(rng: np.random.Generator) -> dict:
    p = {k: round(_u(rng, v), 3) for k, v in CHORUS_RANGE.items()}
    p["borderline"] = bool(rng.random() < P_CHORUS_BORDERLINE)
    if p["borderline"]:
        keys = list(CHORUS_BORDERLINE)
        for k in rng.choice(keys, size=int(rng.integers(1, 3)), replace=False):
            p[k] = round(_u(rng, CHORUS_BORDERLINE[k]), 3)
    return p


# ---------------------------------------------------------------------------- effects


def smooth_noise(n: int, sr: int, period_s: float, rng: np.random.Generator) -> np.ndarray:
    """Slow random curve in [-1, 1]: random knots every period_s, cosine-interpolated."""
    step = max(int(period_s * sr), 1)
    knots = rng.uniform(-1, 1, n // step + 2)
    t = np.arange(n) / step
    i = t.astype(int)
    frac = (1 - np.cos(np.pi * (t - i))) / 2
    return knots[i] * (1 - frac) + knots[i + 1] * frac


def variable_delay(x: np.ndarray, delay_samples: np.ndarray) -> np.ndarray:
    """y[t] = x[t - d[t]] with linear interpolation (zeros before the start)."""
    t = np.arange(len(x)) - delay_samples
    return np.interp(t, np.arange(len(x)), x, left=0.0, right=0.0).astype(np.float32)


def _wobble_cents(d_ms: np.ndarray, sr: int) -> float:
    """Largest pitch deviation caused by a changing delay (pitch ratio = 1 - d'(t))."""
    slope = np.max(np.abs(np.diff(d_ms))) * sr / 1000 if len(d_ms) > 1 else 0.0  # seconds per second
    return float(1200 * np.log2(1 + slope))


def adt_layer(x: np.ndarray, sr: int, p: dict, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    """Artificial double of x (before level scaling), pitchshift or tape method. Returns (layer, extra info)."""
    if p.get("method") == "tape":
        dev = p["mod_ms"] * smooth_noise(len(x), sr, p["mod_period_s"], rng)
        w = _wobble_cents(p["delay_ms"] + dev, sr)
        if w > MAX_SPREAD_CENTS:  # keep the pitch wobble inside the same cap as the pitchshift method
            dev *= MAX_SPREAD_CENTS / w
        d_ms = p["delay_ms"] + dev
        y = variable_delay(x, d_ms * sr / 1000)
        y = pedalboard.LowpassFilter(cutoff_frequency_hz=p["lowpass_hz"])(y[None, :], sr)[0]
        w = _wobble_cents(d_ms, sr)
        return y, {"wobble_cents": round(w, 2), "max_spread_cents": round(w, 2)}
    y = x
    if p["cents"] != 0:
        y = pedalboard.PitchShift(semitones=p["cents"] / 100)(x[None, :], sr)[0]  # latency-compensated
    d_ms = p["delay_ms"] + p["drift_ms"] * smooth_noise(len(x), sr, DRIFT_PERIOD_S, rng)
    y = variable_delay(y, d_ms * sr / 1000)
    w = _wobble_cents(d_ms, sr)
    return y, {"wobble_cents": round(w, 2), "max_spread_cents": round(abs(p["cents"]) + w, 2)}


def chorus_layer(x: np.ndarray, sr: int, p: dict) -> np.ndarray:
    """Wet-only chorus signal (before level scaling)."""
    fx = pedalboard.Chorus(
        rate_hz=p["rate_hz"], depth=p["depth"], centre_delay_ms=p["centre_delay_ms"], feedback=p["feedback"], mix=1.0
    )
    return fx(x[None, :], sr)[0]


# ---------------------------------------------------------------------------- levels


def active_rms_db(x: np.ndarray, sr: int, act: np.ndarray) -> float:
    db = frame_db(x, sr)[: len(act)]
    sel = db[act[: len(db)]] if act.any() else db
    return float(10 * np.log10(np.mean(10 ** (sel / 10)) + 1e-12))


def match_level(
    main: np.ndarray, layer: np.ndarray, sr: int, main_act: np.ndarray, layer_act: np.ndarray, level_db: float
) -> np.ndarray:
    """Scale layer so its active loudness is level_db relative to the main take's."""
    diff = active_rms_db(main, sr, main_act) + level_db - active_rms_db(layer, sr, layer_act)
    return (layer * 10 ** (diff / 20)).astype(np.float32)


# ---------------------------------------------------------------------------- switching


def switch_plan(joint_act: np.ndarray, rng: np.random.Generator, always_on: bool = False) -> np.ndarray:
    """Per-frame bool: is the layer switched on? Changes only in the middle of pauses >= MIN_SWITCH_GAP_S, and
    consecutive phrases are grouped into blocks of at least MIN_STRETCH_S so no on/off stretch is tiny."""
    n = len(joint_act)
    phrases = runs(fill_gaps(joint_act, round(MIN_SWITCH_GAP_S / HOP_S) - 1))
    if not phrases:
        return np.ones(n, bool)
    min_len = round(MIN_STRETCH_S / HOP_S)
    blocks = [[phrases[0][0], phrases[0][1]]]
    for a, b in phrases[1:]:
        if blocks[-1][1] - blocks[-1][0] < min_len:
            blocks[-1][1] = b
        else:
            blocks.append([a, b])
    if len(blocks) > 1 and blocks[-1][1] - blocks[-1][0] < min_len:  # short tail joins the previous block
        blocks[-2][1] = blocks[-1][1]
        blocks.pop()
    k = len(blocks)
    if always_on or k == 1 or rng.random() < P_ALL_ON:
        on = np.ones(k, bool)
    else:
        on = rng.random(k) < 0.5
        while on.all() or not on.any():
            on = rng.random(k) < 0.5
    bounds = [0] + [(blocks[i][1] + blocks[i + 1][0]) // 2 for i in range(k - 1)] + [n]
    mask = np.zeros(n, bool)
    for i in range(k):
        mask[bounds[i] : bounds[i + 1]] = on[i]
    return mask


def gate_envelope(on: np.ndarray, n_samples: int, sr: int) -> np.ndarray:
    """Sample-level gain 0..1 from a frame mask, with FADE_S raised-cosine fades centred on each change."""
    hop = round(sr * HOP_S)
    g = np.repeat(on.astype(np.float32), hop)[:n_samples]
    if len(g) < n_samples:
        g = np.concatenate([g, np.full(n_samples - len(g), g[-1] if len(g) else 1.0, np.float32)])
    w = np.hanning(max(int(FADE_S * sr), 3)).astype(np.float32)
    w /= w.sum()
    pad = len(w) // 2
    gp = np.concatenate([np.full(pad, g[0]), g, np.full(pad, g[-1])])
    return np.convolve(gp, w, mode="same")[pad : pad + n_samples]
