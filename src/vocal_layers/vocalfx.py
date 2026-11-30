"""Vocal processing with real fitted presets from DiffVox (Yu et al., DAFx 2025; github.com/SonyResearch/diffvox).

The repo is cloned (not vendored) into external/diffvox (gitignored); its `modules/` package builds the effect
chain from presets/fx_config.yaml.

Chain per preset: 6-band EQ (2 peak, low/high shelf, low/high pass) -> compressor/expander -> [send block: panned dry
+ ping-pong delay + FDN reverb, both fed from the mono pre-pan signal, delay also sends into the reverb].
Everything after the compressor is linear, so the send block splits exactly into `dry = pan(x)` and
`wet = sends(x) - pan(x)`. That is used to build a realistic vocal bus:
  - inserts (EQ + compressor) run on each track separately, with the SAME preset on every track;
  - each track's dry signal is placed by the generator's pan modes (src/vocal_layers/render.py), not DiffVox's pan;
  - one shared delay + reverb (an aux bus) is fed by the mono sum of the processed tracks.
DiffVox's pan law gives 0 dB per channel at centre, audio.pan_mono's -3 dB, so the wet is scaled by 1/sqrt(2)
to keep each preset's fitted wet/dry balance. Inputs are normalised to -18 LUFS like DiffVox's training data
(the gain is measured on the main take and applied to every track, so relative layer levels are kept).
"""

import json
import sys
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import torch
import yaml

from vocal_layers.audio import SR
from vocal_layers.config import PROJECT_ROOT

DIFFVOX_DIR = PROJECT_ROOT / "external" / "diffvox"
LUFS = -18.0
N_INSERTS = 7  # Sequential modules before the send block: 6 EQ bands + compressor/expander


class _Functional:
    """torch.nn.functional for DiffVox's modules/fx.py, with one change: conv1d with a long kernel uses FFT
    convolution. DiffVox switches its delay / FDN convolutions (4-12 s impulse responses) to direct convolution for
    inputs longer than 20 s (`F.conv1d if x.size(-1) > 44100 * 20 else fft_conv1d`, probably a GPU-memory
    workaround); on CPU that costs ~3 minutes per 21 s example. Same result up to float rounding; short kernels
    (compressor lookahead, FDN setup) stay direct, as before."""

    def __getattr__(self, name):
        return getattr(torch.nn.functional, name)

    @staticmethod
    def conv1d(input, weight, *args, **kwargs):
        if weight.shape[-1] > 4096 and not input.is_complex():
            from torch_fftconv import fft_conv1d

            return fft_conv1d(input, weight, *args, **kwargs)
        return torch.nn.functional.conv1d(input, weight, *args, **kwargs)


@dataclass
class Preset:
    preset_id: str  # "<folder>:<row>"
    folder: str  # medleydb | internal
    song: str  # MedleyDB song id (medleydb) or anonymised name (internal)
    vec: torch.Tensor


class VocalFX:
    def __init__(self):
        diffvox_dir = DIFFVOX_DIR
        sys.path.insert(0, str(diffvox_dir))
        import modules.fx as fxmod
        from hydra.utils import instantiate
        from modules.utils import get_chunks, vec2statedict

        fxmod.F = _Functional()  # see _Functional

        with open(diffvox_dir / "presets" / "fx_config.yaml") as f:
            cfg = yaml.safe_load(f)
        assert cfg["sr"] == SR and cfg["lufs"] == LUFS
        self.fx = instantiate(cfg["model"]).eval()
        assert len(self.fx) == N_INSERTS + 1

        mask = np.load(diffvox_dir / "presets" / "internal" / "feature_mask.npy")  # as in ito.py
        self.presets: list[Preset] = []
        keys = None
        for folder in ("medleydb", "internal"):
            d = diffvox_dir / "presets" / folder
            info = json.loads((d / "info.json").read_text())
            raw = np.load(d / "raw_params.npy")[:, mask]
            # info["runs"] also lists discarded runs; "dry_files" has one entry per kept run (= row of raw_params),
            # e.g. /data/medley1/v1/Audio/<SongId>/<SongId>_RAW/<SongId>_RAW_08_01.wav or /data/internal/<anon>/x.wav
            dry = info["dry_files"]
            assert len(dry) == len(raw), (folder, len(dry), raw.shape)
            songs = [Path(f).parts[5] if folder == "medleydb" else Path(f).parts[3] for f in dry]
            if keys is None:
                keys = info["params_keys"]
                shapes = [s if len(s) else [1] for s in info["params_original_shapes"]]
            assert info["params_keys"] == keys
            for i, (song, v) in enumerate(zip(songs, raw)):
                self.presets.append(Preset(f"{folder}:{i}", folder, song, torch.tensor(v).float()))
        chunks, position, u_shape, _ = get_chunks(keys, shapes)
        self._vec2dict = partial(
            vec2statedict,
            keys=keys,
            original_shapes=shapes,
            selected_chunks=chunks,
            position=position,
            U_matrix_shape=u_shape,
        )
        self._ndim = {k: v.ndim for k, v in self.fx.state_dict().items()}

    def allowed(self, song_id: str) -> list[int]:
        """Preset indices usable for a song: never a preset fitted on that song."""
        return [i for i, p in enumerate(self.presets) if p.song != song_id]

    def set_preset(self, i: int) -> None:
        sd = {k: (v[0] if self._ndim[k] == 0 else v) for k, v in self._vec2dict(self.presets[i].vec).items()}
        self.fx.load_state_dict(sd, strict=False)

    @torch.no_grad()
    def insert(self, x: np.ndarray) -> np.ndarray:
        """EQ + compressor on one mono track (samples,) at 44.1 kHz."""
        y = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[None, None]
        for m in self.fx[:N_INSERTS]:
            y = m(y)
        return y[0, 0].numpy()

    @torch.no_grad()
    def wet(self, x: np.ndarray) -> np.ndarray:
        """Delay + reverb returns (2, samples) for a mono bus send, scaled to the -3 dB pan law of audio.pan_mono."""
        send = self.fx[N_INSERTS]
        t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[None, None]
        out = send(t)[0]
        dry = send.pan(t)[0]
        n = min(out.shape[-1], dry.shape[-1], len(x))
        w = (out[:, :n] - dry[:, :n]).numpy() / np.sqrt(2)
        return np.pad(w, [(0, 0), (0, len(x) - n)])


def lufs_gain(x: np.ndarray, sr: int = SR, target: float = LUFS) -> float:
    """Linear gain bringing mono x to the target integrated loudness (gated, so pauses don't count)."""
    import pyloudnorm as pyln

    loud = pyln.Meter(sr).integrated_loudness(x.astype(np.float64))
    return 1.0 if not np.isfinite(loud) else float(10 ** ((target - loud) / 20))
