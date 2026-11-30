"""Check that the environment and the dataset paths work.

Run:  uv run scripts/check_env.py
"""

import platform
import sys

import numpy as np


def main() -> None:
    print(f"Python        {sys.version.split()[0]} on {platform.system()}")

    import librosa
    import pedalboard
    import sklearn
    import torch
    import torchaudio
    import torchcrepe  # noqa: F401  (import check only)
    import transformers

    gpu = "CUDA" if torch.cuda.is_available() else "none (CPU only, fine for the prototype)"
    print(f"torch         {torch.__version__}  GPU: {gpu}")
    print(f"torchaudio    {torchaudio.__version__}  (must match torch, torchcrepe needs it)")
    print(f"transformers  {transformers.__version__}  (WavLM)")
    print(f"librosa       {librosa.__version__}")
    print(f"pedalboard    {pedalboard.__version__}")
    print(f"sklearn       {sklearn.__version__}")

    # effect smoke test: the pitch shift used for artificial doubles, on a 1 s tone
    sr = 44100
    tone = (0.3 * np.sin(2 * np.pi * 220 * np.arange(sr) / sr)).astype(np.float32)
    out = pedalboard.PitchShift(semitones=0.1)(tone[None, :], sr)[0]
    print(f"pedalboard    PitchShift OK ({len(out)} samples)")

    from vocal_layers.config import load_paths

    paths = load_paths()
    checks = [
        ("MedleyVox", paths.get("medleyvox_root"), lambda p: all((p / d).is_dir() for d in ("unison", "duet", "rest"))),
        ("generated", paths.get("generated_root"), lambda p: p.is_dir()),
        ("MixParams", paths.get("mixparams_csv"), lambda p: p.is_file()),
        ("MoisesDB", paths["moisesdb_root"] / paths["moisesdb_provider"], lambda p: p.is_dir()),
        ("Cambridge-MT", paths.get("cambridge_root"), lambda p: p.is_dir()),
    ]
    for name, path, ok in checks:
        status = "not set" if path is None else ("OK" if ok(path) else "NOT FOUND")
        print(f"{name:13s} {status:10s} {path or ''}")


if __name__ == "__main__":
    main()
