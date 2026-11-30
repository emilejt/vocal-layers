"""How much does the per-track insert chain (EQ + compressor) lift a layer relative to the main take?

For ADT and real doubles (<= 20 s) in two generated-level bands (quiet -18..-12 dB, loud -6..0 dB), each example's
own DiffVox preset (the same draw as render_scene.py) is run on the main take and on the layer, with the layer level
placed
  input  before the inserts (the scene default: the generated level is baked into the raw layer)
  fader  after them (the layer enters at the main take's level, the level is applied on the fader)
lift = change of the layer's level minus change of the main take's level, in dB (active frames only); 0 dB = the
level as heard equals the generated level.

Run:
  uv run scripts/5_evaluate/compressor_lift.py
Output: outputs/baselines/<version>_level_shift/compressor_lift.csv
"""

import json

import numpy as np
import pandas as pd

from vocal_layers.config import VERSION, load_paths
from vocal_layers.render import pan_rng, stereo_tracks
from vocal_layers.scene import fx_rng
from vocal_layers.vocalfx import VocalFX, lufs_gain

N_PER_BAND = 60  # examples per level band
SAMPLE_SEED = 1  # which examples are sampled


def active_rms(x: np.ndarray, ref: np.ndarray, frame: int = 2048) -> float:
    """RMS of x over frames where ref is within 40 dB of its loudest frame."""
    n = len(x) // frame
    X, R = x[: n * frame].reshape(n, frame), ref[: n * frame].reshape(n, frame)
    r = np.sqrt((R**2).mean(1))
    return float(np.sqrt((X[r > r.max() * 10 ** (-40 / 20)] ** 2).mean()))


def db(a: float, b: float) -> float:
    return 20 * np.log10(a / b)


def main() -> None:
    paths = load_paths()

    idx = pd.read_csv(paths["data_dir"] / f"{VERSION}_index.csv", keep_default_na=False)
    idx = idx[idx.method.isin(["pitchshift", "real"]) & (idx.duration_s <= 20)].copy()
    idx["level_db"] = [json.loads(p or "{}").get("level_db", np.nan) for p in idx.params]
    fx = VocalFX()
    rows = []
    for band, sel in (("quiet -18..-12", idx.level_db < -12), ("loud -6..0", idx.level_db >= -6)):
        for row in idx[sel].sample(N_PER_BAND, random_state=SAMPLE_SEED).itertuples():
            tracks, _, _, _ = stereo_tracks(row, pan_rng(row))
            n = min(len(t.x) for t in tracks)
            fx.set_preset(int(fx_rng(row).choice(fx.allowed(row.song_id))))  # same preset draw as render_scene.py
            g = lufs_gain(tracks[0].x[:n])
            m_in, l_in = tracks[0].x[:n] * g, tracks[1].x[:n] * g
            main = db(active_rms(fx.insert(m_in), m_in), active_rms(m_in, m_in))
            lf = 10 ** (-row.level_db / 20)
            out = {"input": fx.insert(l_in), "fader": fx.insert(l_in * lf) / lf}
            rows.append(
                {
                    "example_id": row.example_id,
                    "method": row.method,
                    "band": band,
                    "level_db": row.level_db,
                    **{f"lift_{k}_db": db(active_rms(v, l_in), active_rms(l_in, l_in)) - main for k, v in out.items()},
                }
            )
    d = pd.DataFrame(rows)
    out_dir = paths["outputs_dir"] / "baselines" / f"{VERSION}_level_shift"
    out_dir.mkdir(parents=True, exist_ok=True)
    d.to_csv(out_dir / "compressor_lift.csv", index=False)
    med = d.groupby("band")[["lift_input_db", "lift_fader_db"]].median().round(1)
    print(f"Wrote {out_dir / 'compressor_lift.csv'}; median lift (dB): {med.to_dict('index')}")


if __name__ == "__main__":
    main()
