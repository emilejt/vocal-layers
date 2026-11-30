"""Stereo rendering of one generated example (rung A of the scene ladder, src/vocal_layers/scene.py).

The generated set is mono (main + layers kept apart); a stereo version is rendered on the fly, deterministic per
example, with pan modes calibrated on MixParams (real engineer mixes; shares in the constants below):
  doubles   stacked (both centred), main_center (layer to one side), split_backing (main and layer on opposite
            sides at about equal level, how backing doubles are mixed); quiet-band doubles are never split
  pairs     lead centred, the two copies mirrored left/right
  chorus    stacked (mono chorus) or wide (two differently modulated wet signals on L and R)
  singles   centred
"""

import json
from typing import NamedTuple

import numpy as np
import soundfile as sf

from vocal_layers import conditions as C
from vocal_layers.audio import pan_mono
from vocal_layers.config import SEED

PAN_MODES = (("stacked", 0.60), ("main_center", 0.25), ("split_backing", 0.15))  # doubles
P_CHORUS_STACKED = 1 / 3  # else wide
WIDE_CHORUS_RATE, WIDE_CHORUS_DELAY = 1.31, 1.17  # second wet signal: rate and centre delay x these
PAIR_WIDTH = (0.3, 1.0)  # |pan| of the two copies of a pair
MAIN_CENTER_WIDTH = (0.2, 1.0)  # |pan| of the layer
SPLIT_WIDTH = (0.4, 1.0)  # |pan| of main and layer, opposite sides
SPLIT_LEVEL_JITTER_DB = 1.0  # split_backing layer level: about equal to the main, +- this


def pan_rng(row) -> np.random.Generator:
    """The pan-mode random stream of an example: every rung (A, B, C, D) uses it, so pan modes match across rungs."""
    return np.random.default_rng([SEED, int(row.seed), 7])


def _gate_from_stored(stored: np.ndarray, recomputed: np.ndarray, block: int = 441) -> np.ndarray:
    """Recover gain*gate(t) of the stored chorus layer by block-wise least squares against a recomputation."""
    n = len(stored) // block * block
    s, r = stored[:n].reshape(-1, block), recomputed[:n].reshape(-1, block)
    k = (s * r).sum(1) / np.maximum((r * r).sum(1), 1e-12)
    g = np.repeat(np.clip(k, 0, None), block)
    return np.concatenate([g, np.full(len(stored) - n, g[-1] if len(g) else 0.0)]).astype(np.float32)


class Rendered(NamedTuple):
    audio: np.ndarray  # (2, n) stereo mix at the original sample rate
    sr: int
    mode: str  # pan mode used
    layer_gain_db: float  # gain applied to the stored layer (non-zero only for split_backing), so the layer level
    # heard in the mix is the labelled level_db + layer_gain_db


class Track(NamedTuple):
    x: np.ndarray  # mono signal (samples,)
    pan: float  # constant-power pan in [-1 (left), 1 (right)]
    gain: float = 1.0  # fader gain, applied after any insert processing (scene rungs, src/vocal_layers/scene.py)


def stereo_tracks(row, rng: np.random.Generator) -> tuple[list[Track], int, str, float]:
    """Tracks of one generated example with their pan and fader (main take first), the sample rate, the pan mode
    and the layer gain in dB (see module docstring for the pan modes). Random draws are in a fixed order, so a
    given rng gives the same pan mode whatever is done with the tracks afterwards (rung A = v1 rendering)."""
    main, sr = sf.read(row.main_path, dtype="float32")
    if not row.layer_path:
        return [Track(main, 0.0)], sr, "center", 0.0
    layer, _ = sf.read(row.layer_path, dtype="float32")
    p = json.loads(row.params)
    if row.condition == "chorus":
        if rng.random() < P_CHORUS_STACKED:
            return [Track(main, 0.0), Track(layer, 0.0)], sr, "stacked", 0.0
        gate = _gate_from_stored(layer, C.chorus_layer(main, sr, p))
        p2 = {
            **p,
            "rate_hz": p["rate_hz"] * WIDE_CHORUS_RATE,
            "centre_delay_ms": p["centre_delay_ms"] * WIDE_CHORUS_DELAY,
        }
        wet_r = C.chorus_layer(main, sr, p2) * gate
        return [Track(main, 0.0), Track(layer, -1.0, np.sqrt(0.5)), Track(wet_r, 1.0, np.sqrt(0.5))], sr, "wide", 0.0
    side = rng.choice([-1.0, 1.0])
    if row.layer2_path:
        layer2, _ = sf.read(row.layer2_path, dtype="float32")
        w = rng.uniform(*PAIR_WIDTH)
        return [Track(main, 0.0), Track(layer, -side * w), Track(layer2, side * w)], sr, "pair", 0.0
    names, probs = zip(*PAN_MODES)
    mode = str(rng.choice(names, p=probs))
    if mode == "split_backing" and p.get("quiet"):
        mode = "main_center"
    if mode == "stacked":
        return [Track(main, 0.0), Track(layer, 0.0)], sr, mode, 0.0
    if mode == "main_center":
        return [Track(main, 0.0), Track(layer, side * rng.uniform(*MAIN_CENTER_WIDTH))], sr, mode, 0.0
    w = rng.uniform(*SPLIT_WIDTH)
    gain_db = -p.get("level_db", 0.0) + rng.uniform(-SPLIT_LEVEL_JITTER_DB, SPLIT_LEVEL_JITTER_DB)
    return [Track(main, -side * w), Track(layer, side * w, 10 ** (gain_db / 20))], sr, mode, gain_db


def mix_tracks(tracks: list[Track]) -> np.ndarray:
    n = min(len(t.x) for t in tracks)
    return sum(pan_mono(t.x[:n] * t.gain, t.pan) for t in tracks)


def render_stereo(row, rng: np.random.Generator) -> Rendered:
    """Stereo mix of one generated example, no processing (rung A)."""
    tracks, sr, mode, gain_db = stereo_tracks(row, rng)
    return Rendered(mix_tracks(tracks), sr, mode, gain_db)
