# vocal-layers

Research prototype: detect vocal layering decisions in finished songs, starting with **doubled vocals** (a second
take, or a doubling plugin, sung in unison with the lead). The detector outputs a timeline at 0.25 s resolution with
two questions per window: *does it sound doubled?* (Level 1) and *one take + a plugin, or two real takes?* (Level 2).

Labels come from multitracks: isolated takes from MedleyVox are combined into examples whose layers switch on and off
between phrases, with levels and panning calibrated on real engineer mixes (MixParams). Evaluation is
leave-one-song-out over 16 songs.

## Results

WavLM features + logistic regression, Level 1, leave-one-song-out (details and caveats in the reports):

| setting | macro | doubles found (ADT / real) | singles called doubled | chorus called doubled |
|---|---|---|---|---|
| clean, dry, isolated vocals ([v1](docs/v1_report.md)) | 0.79 | 0.83 / 0.79 | 0.08 | 0.46 |
| + vocal processing (real DiffVox presets) | 0.78 | 0.79 / 0.78 | 0.07 | 0.41 |
| + accompaniment, detected on the mix | 0.65 | 0.64 / 0.64 | 0.20 | 0.50 |
| + accompaniment, detected on the separated vocal stem | 0.76 | 0.79 / 0.75 | 0.08 | 0.52 |

The last three rows are the realistic-scene ladder ([v2](docs/v2_report.md)): separating the vocals first recovers
most of what the accompaniment costs. Level 2 (plugin vs real takes) stays an open problem. Quiet doubles (below
about -10 dB relative to the lead) and chorus effects are the main confusions.

Write-ups: [v0](docs/v0_report.md) (dataset and first baselines), [v1](docs/v1_report.md) (two-level labels, data
calibrated on real mixes), [v2](docs/v2_report.md) (realistic scene: processing, accompaniment, separation).
Frozen result files: [`results/`](results/README.md).

## Layout

```
src/vocal_layers/   library code
  conditions.py       generator recipe: setting ranges, ADT / chorus effects, on/off switching
  pitch.py            unison vs octave for real doubles (CREPE)
  timeline.py         voice activity and timeline regions
  labels.py           Level 1 / Level 2 labels derived from a region
  render.py           stereo rendering with pan modes calibrated on MixParams
  scene.py, vocalfx.py  realistic scene: DiffVox vocal processing + accompaniment
  windows.py          1 s analysis windows and their labels
  detector.py         logistic-regression detector, macro metrics, model selection (C, WavLM layer)
  features.py         hand-crafted features (Cosacorr, spectral, shared-noise echo, stereo)
  config.py           paths (configs/paths.yaml), dataset version, seed, split, rung names
  audio.py, report.py audio I/O helpers; markdown tables for the results files
  cambridge.py        track-name rules for Cambridge-MT multitracks (next stage: real songs)
scripts/            entry points, one folder per pipeline stage (run in this order)
  1_data/  2_generate/  3_scene/  4_features/  5_evaluate/
results/            frozen results (no audio), docs/  write-ups
```

## Setup

1. Install uv (once per machine):
   - macOS / Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`
   - Windows (PowerShell): `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
2. In the project folder: `uv python pin 3.12` then `uv sync`
   (creates `.venv/` and installs everything; Windows + NVIDIA GPU: see the comment at the bottom of `pyproject.toml` first).
3. Copy `configs/paths.example.yaml` to `configs/paths.yaml` and set the dataset paths.
4. Check: `uv run scripts/check_env.py`

The realistic scene (stage 3) also needs a clone of [DiffVox](https://github.com/SonyResearch/diffvox) in
`external/diffvox`; RoFormer separation runs in a separate environment (see `scripts/3_scene/separate.py`).

## Pipeline

```
# 1. data: manifests and real-mix calibration
uv run scripts/1_data/build_manifest_medleyvox.py     # MedleyVox files + official segment labels (needs internet once)
uv run scripts/1_data/build_manifest_moisesdb.py      # MoisesDB track list (accompaniment for the realistic scene)
uv run scripts/1_data/analyse_mixparams.py            # level / pan calibration from real mixes (MixParams)
uv run scripts/1_data/build_manifest_cambridge.py     # optional: Cambridge-MT songs downloaded by hand

# 2. labelled examples
uv run scripts/2_generate/generate_medleyvox.py       # timeline-labelled single / ADT / chorus / real doubles
uv run scripts/2_generate/make_previews.py            # listening previews + checklist in outputs/previews/

# 3. realistic scene (optional): rungs B (processing), C (+ accompaniment), D (separated)
uv run scripts/3_scene/prepare_accompaniment.py
uv run scripts/3_scene/render_scene.py
uv run scripts/3_scene/kaggle_separate.py push|status|fetch   # or separate.py locally

# 4. features (add --rung B|C|D_htdemucs|D_melroformer for the scene)
uv run scripts/4_features/extract_features.py --what hand
uv run scripts/4_features/extract_features.py --what wavlm

# 5. detectors and analyses
uv run scripts/5_evaluate/baseline.py --loso          # -> outputs/baselines/medleyvox_v2_v1/
uv run scripts/5_evaluate/ladder.py                   # all rungs side by side (after baseline.py --rung ...)
uv run scripts/freeze_results.py --run medleyvox_v2_v1   # confirmed results -> results/ (committed)
```

Each script's docstring lists its options and outputs.

## Data licenses

Audio data is never committed to this repository.

MedleyVox (Zenodo 7984549, from MedleyDB v1/v2): CC BY-NC-SA 4.0, non-commercial research only.

MoisesDB: CC BY-NC-SA 4.0, non-commercial research only.

DiffVox presets: no license stated in the DiffVox repository (code: MIT).

Cambridge-MT ('Mixing Secrets' library): free for educational use. Per the site FAQ, research use is within
that spirit but not specifically agreed with contributors: ask Mike Senior / the contributors before publishing.
