# Frozen results

Confirmed runs copied from `outputs/` (untracked) by `scripts/freeze_results.py`. No audio is ever stored here.
Every folder (except `medleyvox_v2_separator_leak`, written here directly from frozen results) has a `FROZEN.json`
(date, git commit at freeze, file list). The commit hashes refer to the
development history, archived separately; the published code was checked to reproduce these results.

**Start here:** [`medleyvox_v2_ladder/ladder.md`](medleyvox_v2_ladder/ladder.md) (all rungs side by side) and the
write-ups in [`docs/`](../docs).

## Naming

`<dataset version>_<run>`: the dataset version comes first, then the report or rung. Dataset `medleyvox_v1` was used
for the v0 report and dataset `medleyvox_v2` for the v1 and v2 reports, so `medleyvox_v2_v1` = dataset v2, v1 report.

Scene runs: `medleyvox_v2_scene_<rung>[_fader][_trainedA]`
- rung: `B` = + vocal processing, `C` = B + accompaniment, `D_htdemucs` / `D_melroformer` = C, then source separation
- `_fader`: layer level applied after the insert chain instead of before it (level placement check, v2 report 3.5)
- `_trainedA`: the detector trained on clean vocals (rung A) and tested on this rung; without it, retrained on the rung

## Runs

| folder | what | report |
|---|---|---|
| `medleyvox_v1_v0` | first baselines, 4 classes (not reproducible: dataset v1 was deleted) | [v0](../docs/v0_report.md) |
| `medleyvox_v2_v1` | rung A: clean vocals, two-level labels, leave-one-song-out headline | [v1](../docs/v1_report.md) |
| `medleyvox_v2_scene_*` (13 runs) | rungs B, C, D: one run per rung x detector (x level placement) | [v2](../docs/v2_report.md) section 3 |
| `medleyvox_v2_ladder` | the ladder table built from the runs above, listening notes | [v2](../docs/v2_report.md) sections 3-4 |
| `medleyvox_v2_level_shift` | how far the detection-vs-level curve moves with the level placement; compressor lift | [v2](../docs/v2_report.md) section 3.5 |
| `medleyvox_v2_separator_leak` | do separators gain more on songs from their training set (MUSDB18)? | [v2](../docs/v2_report.md) section 6 |
| `medleyvox_v2_wavlm_layers` | which WavLM layer each run used (picked on val per training rung), checked against the frozen runs | [v1](../docs/v1_report.md) 4.7 |
| `mixparams` | real-mix calibration: level and pan of vocal layers in engineer mixes (MixParams) | [v1](../docs/v1_report.md) 1 |
| `medleyvox_v2_echo_test` | shared-noise echo, controlled test: delay-based vs pitch-shifted copy vs two real takes | [v1](../docs/v1_report.md) 4.6 |

## Files in a run folder

`scripts/freeze_results.py` copies these (never audio), plus a `FROZEN.json`.

Detector runs (`baseline.py`):

| file | content |
|---|---|
| `results.md` | readable summary of the run (all tables below) |
| `metrics_loso.csv` | leave-one-song-out rates per song and pooled (the headline numbers) |
| `metrics_l1.csv`, `metrics_l2.csv` | val / test split rates for Level 1 (sounds doubled?) and Level 2 (how many takes?) |
| `metrics_l1_level_test.csv`, `metrics_l1_pan_mode_test.csv`, `metrics_single_fa_vs_leak_test.csv` | Level 1 by layer level, pan mode, and take leakage (test split) |
| `predictions_test_wavlm.csv` | per-window test predictions of the WavLM detector (input to `level_shift`) |
| `timelines/*.png` | predicted vs true timeline for a few test examples |
| `wavlm_layers.csv` | val macro per WavLM layer, the selected one flagged (runs from 2026-11-30 on) |
| `dataset_settings.json` | the generator settings of the dataset version |
| `previews_checklist.csv` | listening checklist of the dataset previews (`v1`, `v0` and the ladder; not the scene runs or analyses) |

Analyses:

| run | files |
|---|---|
| `<version>_ladder` | `ladder.md`, `ladder_loso.csv`, `ladder_level.csv`; `scene_table.csv` and `moisesdb_accomp.csv` (preset, accompaniment and levels per example, paths dropped) |
| `<version>_level_shift` | `level_shift.md`, `level_shift.csv`, `level_bins.csv`, `compressor_lift.csv` |
| `<version>_wavlm_layers` | `wavlm_layers.md`, `wavlm_layers.csv`, `wavlm_layer_per_run.csv` |
| `<version>_echo_test` | `echo_test.md`, `echo_test_summary.csv`, `echo_test.csv` |
| `mixparams` | `mixparams.md` (the per-track table stays local) |
| `<version>_separator_leak` | `leak_check.md`, `leak_check.csv`, `leak_songs.csv` (written here directly, from frozen results; no `FROZEN.json`) |
