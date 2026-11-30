"""Realistic-scene rungs B (vocal processing) and C (B + accompaniment) for one generated example.

Ladder (each rung adds one factor, same examples / windows / labels / pan modes, so each drop can be attributed):
  A  clean vocals, stereo (v1; render.render_stereo)
  B  A + vocal processing: one real DiffVox preset per example (src/vocal_layers/vocalfx.py), drawn independently of
     the label (same probability = always, same preset distribution for every condition), never a preset fitted on
     the same song. EQ + compressor per track, the generator's pan modes, shared delay + reverb fed post-fader.
  C  B + accompaniment: an excerpt of a MoisesDB song from this song's own pool (scripts/3_scene/prepare_accompaniment.py),
     at a vocal-to-accompaniment level drawn from the measured MoisesDB lead-vocal levels. The level is set against
     the processed MAIN take only, so it does not depend on whether a layer is present.
  D  C -> source separation -> vocal stem (scripts/3_scene/separate.py)

Layer level placement (`level_at`): the generated layer level (params level_db, baked into the layer file by generate_medleyvox.py)
  input  (default) the whole level sits on the layer BEFORE the inserts; faders at unity
  fader  the layer enters the inserts at the main take's level and the level is applied on its fader, AFTER the
         inserts (the opposite extreme; real mixes split the level between the two, see results/mixparams/)
  The per-track compressor squeezes a loud input more than a quiet one, so `input` makes doubles louder as heard.
  All random draws are identical for both, so the two renders differ only in this.

Random streams: the pan rng is render.pan_rng, the one rung A uses, so rung B/C examples have the same pan mode
as rung A; processing and accompaniment draws use a separate stream (fx_rng).
"""

import json

import numpy as np
import pandas as pd
import pyloudnorm as pyln
import soundfile as sf

from vocal_layers.audio import SR, pan_mono
from vocal_layers.config import SEED
from vocal_layers.render import pan_rng, stereo_tracks
from vocal_layers.vocalfx import VocalFX, lufs_gain

PEAK = 0.99
ACTIVE_DB = -30.0  # accompaniment 1 s frames within 30 dB of the song's loud level count as active
MIN_ACTIVE = 0.9  # an excerpt needs >= 90% active frames (falls back to the most active excerpt)


def fx_rng(row) -> np.random.Generator:
    """Random stream of the processing and accompaniment draws of an example (separate from the pan stream)."""
    return np.random.default_rng([SEED, int(row.seed), 11])


def _lufs(x: np.ndarray) -> float:
    v = pyln.Meter(SR).integrated_loudness(np.atleast_2d(x).T.astype(np.float64))
    return float(v) if np.isfinite(v) else np.nan


def accomp_excerpt(path: str, n: int, rng: np.random.Generator) -> tuple[np.ndarray, int]:
    acc, sr = sf.read(path, dtype="float32", always_2d=True)
    assert sr == SR
    acc = acc.T
    hop = SR
    frames = np.sqrt((acc.mean(0)[: acc.shape[1] // hop * hop].reshape(-1, hop) ** 2).mean(1)) + 1e-9
    db = 20 * np.log10(frames / np.percentile(frames, 95))
    active = db > ACTIVE_DB
    k = int(np.ceil(n / hop))
    starts = np.arange(0, max(len(active) - k, 0) + 1)
    share = np.array([active[s : s + k].mean() for s in starts])
    good = starts[share >= MIN_ACTIVE]
    s = int(rng.choice(good)) if len(good) else int(starts[np.argmax(share)])
    out = acc[:, s * hop : s * hop + n]
    return np.pad(out, [(0, 0), (0, n - out.shape[1])]), s * hop


def layer_levels_db(row, n_tracks: int) -> list[float]:
    """Generated level (dB re the main take) of each track, main first: what generate_medleyvox.py baked into each layer file."""
    p = json.loads(row.params or "{}")
    lvl = float(p.get("level_db", 0.0))
    if n_tracks == 1:
        return [0.0]
    if row.layer2_path:  # ADT pair: second copy has its own level
        return [0.0, lvl, float(p["b"]["level_db"])]
    return [0.0] + [lvl] * (n_tracks - 1)  # one layer, or wide chorus (both sides at the layer level)


def render_scene(row, fx: VocalFX, accomp: pd.DataFrame, var_db: np.ndarray, level_at: str = "input") -> dict:
    """Returns {"B": (2, n) audio, "C": (2, n) audio, "info": dict}, both at 44.1 kHz, each peak-limited to PEAK
    by a plain gain (features are level-invariant / AGC'd, so the absolute level does not matter)."""
    tracks, sr, mode, layer_gain_db = stereo_tracks(row, pan_rng(row))
    assert sr == SR, sr
    n = min(len(t.x) for t in tracks)
    r = fx_rng(row)

    # ---- B: vocal processing
    k = int(r.choice(fx.allowed(row.song_id)))
    fx.set_preset(k)
    g = lufs_gain(tracks[0].x[:n])
    assert level_at in ("input", "fader"), level_at
    lv = layer_levels_db(row, len(tracks)) if level_at == "fader" else [0.0] * len(tracks)
    proc = [
        fx.insert(t.x[:n] * g * 10 ** (-l / 20)) * t.gain * 10 ** (l / 20)  # inserts, then fader
        for t, l in zip(tracks, lv)
    ]
    dry = sum(pan_mono(p, t.pan) for p, t in zip(proc, tracks))
    vocals = dry + fx.wet(sum(proc))  # shared aux, post-fader send

    # ---- C: + accompaniment from this song's pool, level relative to the processed main take
    pool = accomp[accomp.pool_song == row.song_id]
    a = pool.iloc[int(r.integers(len(pool)))]
    acc, offset = accomp_excerpt(a.path, n, r)
    var = float(r.choice(var_db))
    l_main, l_acc = _lufs(pan_mono(proc[0], tracks[0].pan)), _lufs(acc)
    acc_gain_db = (l_main - var - l_acc) if np.isfinite(l_main) and np.isfinite(l_acc) else 0.0
    mix = vocals + acc * 10 ** (acc_gain_db / 20)

    info = {
        "level_at": level_at,
        "pan_mode": mode,
        "layer_gain_db": layer_gain_db,
        "preset_id": fx.presets[k].preset_id,
        "preset_song": fx.presets[k].song,
        "lufs_gain_db": 20 * np.log10(g),
        "accomp_song": a.song_id,
        "accomp_genre": a.genre,
        "accomp_offset_s": offset / SR,
        "var_db": var,
        "acc_gain_db": acc_gain_db,
        "lufs_vocals": _lufs(vocals),
        "lufs_mix": _lufs(mix),
    }
    out = {"info": info}
    for name, x in (("B", vocals), ("C", mix)):
        peak = float(np.abs(x).max())
        scale = PEAK / peak if peak > PEAK else 1.0
        out[name] = (x * scale).astype(np.float32)
        info[f"scale_db_{name}"] = 20 * np.log10(scale)
    return out


def load_accomp(data_dir) -> tuple[pd.DataFrame, np.ndarray]:
    accomp = pd.read_csv(data_dir / "moisesdb_accomp.csv", keep_default_na=False)
    var = pd.to_numeric(accomp.var_lead_db, errors="coerce").dropna().to_numpy()
    return accomp, var
