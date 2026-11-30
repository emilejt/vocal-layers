# Baselines with hierarchical labels (realistic scene, rung D_melroformer_fader)

Level 1: does it sound doubled (ADT + real doubles) vs not (single + chorus). Level 2, on truly doubled windows: 2+ recorded takes vs 1 take + plugin. Numbers are shares of windows; for single / chorus (Level 1) and ADT (Level 2) lower is better, for the doubles higher is better. 'macro' = mean correct rate over the main conditions (single, chorus, adt, adt_pair, real_unison; octave/unclear are too small), so it does not depend on how much of each condition the data has. Tape-style ADT is never trained on. Borderline (intense chorus, quiet doubles) is never trained on.

## Headline: leave-one-song-out, Level 1 = share predicted 'sounds doubled'

| features | macro | single | chorus | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape | chorus_borderline | quiet_adt | quiet_real | silence_fa |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wavlm | 0.73 | 0.11 | 0.45 | 0.72 | 0.78 | 0.70 | 0.50 | 0.04 | 0.68 | 0.71 | 0.15 | 0.15 | 0.31 |
| hand_mono | 0.62 | 0.30 | 0.48 | 0.62 | 0.65 | 0.62 | 0.50 | 0.35 | 0.59 | 0.62 | 0.38 | 0.38 | 0.44 |
| wavlm_stereo | 0.73 | 0.12 | 0.41 | 0.73 | 0.75 | 0.71 | 0.52 | 0.04 | 0.68 | 0.67 | 0.16 | 0.18 | 0.30 |

## Leave-one-song-out, Level 2 = share predicted '2+ takes' (on truly doubled windows)

| features | macro | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape |
|---|---|---|---|---|---|---|---|
| wavlm | 0.66 | 0.26 | 0.23 | 0.46 | 0.47 | 0.25 | 0.31 |
| hand_mono | 0.59 | 0.39 | 0.32 | 0.49 | 0.46 | 0.81 | 0.28 |
| wavlm_stereo | 0.66 | 0.26 | 0.18 | 0.43 | 0.50 | 0.27 | 0.27 |

Per-song spread (mean and sd over held-out songs, Level 1):

| features | single_mean | single_std | chorus_mean | chorus_std | real_unison_mean | real_unison_std | adt_mean | adt_std |
|---|---|---|---|---|---|---|---|---|
| hand_mono | 0.30 | 0.10 | 0.47 | 0.15 | 0.62 | 0.23 | 0.62 | 0.17 |
| wavlm | 0.14 | 0.13 | 0.51 | 0.16 | 0.75 | 0.16 | 0.71 | 0.17 |
| wavlm_stereo | 0.14 | 0.13 | 0.46 | 0.14 | 0.75 | 0.15 | 0.71 | 0.17 |

## Test split (4 songs), Level 1

| features | macro | single | chorus | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape | chorus_borderline | quiet_adt | quiet_real | silence_fa |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cosacorr | 0.62 | 0.46 | 0.66 | 0.71 | 0.74 | 0.76 | 0.17 | 0.00 | 0.68 | 0.70 | 0.57 | 0.58 | 0.31 |
| hand_mono | 0.66 | 0.50 | 0.69 | 0.80 | 0.83 | 0.88 | 0.61 | 0.30 | 0.75 | 0.76 | 0.64 | 0.93 | 0.36 |
| hand_stereo | 0.66 | 0.47 | 0.68 | 0.79 | 0.82 | 0.83 | 0.61 | 0.20 | 0.72 | 0.80 | 0.63 | 0.56 | 0.37 |
| wavlm | 0.75 | 0.21 | 0.64 | 0.88 | 0.86 | 0.88 | 0.52 | 0.00 | 0.77 | 0.81 | 0.23 | 0.42 | 0.31 |
| wavlm_echo | 0.75 | 0.21 | 0.63 | 0.87 | 0.86 | 0.88 | 0.52 | 0.00 | 0.76 | 0.80 | 0.24 | 0.46 | 0.30 |
| wavlm_stereo | 0.76 | 0.21 | 0.61 | 0.88 | 0.84 | 0.88 | 0.52 | 0.00 | 0.76 | 0.81 | 0.26 | 0.49 | 0.27 |

## Test split, Level 2

| features | macro | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape |
|---|---|---|---|---|---|---|---|
| cosacorr | 0.46 | 0.69 | 0.70 | 0.78 | 0.61 | 1.00 | 0.62 |
| hand_mono | 0.54 | 0.58 | 0.48 | 0.67 | 0.43 | 1.00 | 0.41 |
| hand_stereo | 0.57 | 0.57 | 0.39 | 0.68 | 0.52 | 1.00 | 0.43 |
| wavlm | 0.59 | 0.46 | 0.45 | 0.67 | 0.52 | 1.00 | 0.44 |
| wavlm_echo | 0.59 | 0.45 | 0.43 | 0.64 | 0.52 | 1.00 | 0.42 |
| wavlm_stereo | 0.61 | 0.43 | 0.40 | 0.66 | 0.61 | 1.00 | 0.40 |

## Val vs test macro

| features | split | macro | level |
|---|---|---|---|
| cosacorr | val | 0.57 | L1 |
| cosacorr | test | 0.62 | L1 |
| hand_mono | val | 0.62 | L1 |
| hand_mono | test | 0.66 | L1 |
| hand_stereo | val | 0.62 | L1 |
| hand_stereo | test | 0.66 | L1 |
| wavlm | val | 0.74 | L1 |
| wavlm | test | 0.75 | L1 |
| wavlm_echo | val | 0.73 | L1 |
| wavlm_echo | test | 0.75 | L1 |
| wavlm_stereo | val | 0.73 | L1 |
| wavlm_stereo | test | 0.76 | L1 |
| cosacorr | val | 0.61 | L2 |
| cosacorr | test | 0.46 | L2 |
| hand_mono | val | 0.57 | L2 |
| hand_mono | test | 0.54 | L2 |
| hand_stereo | val | 0.60 | L2 |
| hand_stereo | test | 0.57 | L2 |
| wavlm | val | 0.61 | L2 |
| wavlm | test | 0.59 | L2 |
| wavlm_echo | val | 0.61 | L2 |
| wavlm_echo | test | 0.59 | L2 |
| wavlm_stereo | val | 0.63 | L2 |
| wavlm_stereo | test | 0.61 | L2 |

## Cascade, test, hand_mono (rows = truth, row-normalised)

| truth | 1 take + plugin | 2+ takes | not doubled |
|---|---|---|---|
| 1 take + plugin | 0.34 | 0.47 | 0.20 |
| 2+ takes | 0.28 | 0.59 | 0.13 |
| not doubled | 0.20 | 0.35 | 0.46 |

## Cascade, test, wavlm (rows = truth, row-normalised)

| truth | 1 take + plugin | 2+ takes | not doubled |
|---|---|---|---|
| 1 take + plugin | 0.48 | 0.39 | 0.13 |
| 2+ takes | 0.30 | 0.56 | 0.13 |
| not doubled | 0.15 | 0.17 | 0.68 |

## Cascade, test, wavlm_stereo (rows = truth, row-normalised)

| truth | 1 take + plugin | 2+ takes | not doubled |
|---|---|---|---|
| 1 take + plugin | 0.51 | 0.36 | 0.12 |
| 2+ takes | 0.30 | 0.56 | 0.14 |
| not doubled | 0.16 | 0.15 | 0.69 |

## Level 1 by stereo pan mode (test, share predicted 'sounds doubled')

| pan_mode | group | cosacorr | hand_mono | hand_stereo | wavlm | wavlm_echo | wavlm_stereo |
|---|---|---|---|---|---|---|---|
| center | single | 0.46 | 0.50 | 0.46 | 0.19 | 0.18 | 0.19 |
| main_center | adt | 0.63 | 0.79 | 0.83 | 0.87 | 0.88 | 0.87 |
| main_center | adt_tape | 0.49 | 0.52 | 0.59 | 0.53 | 0.52 | 0.50 |
| main_center | quiet_adt | 0.63 | 0.57 | 0.65 | 0.30 | 0.30 | 0.33 |
| main_center | quiet_real | 0.68 | 1.00 | 0.84 | 0.00 | 0.16 | 0.16 |
| main_center | real_unison | 0.64 | 0.87 | 0.94 | 0.90 | 0.88 | 0.90 |
| main_center | single | 0.43 | 0.43 | 0.42 | 0.32 | 0.30 | 0.34 |
| pair | adt_pair | 0.74 | 0.83 | 0.82 | 0.86 | 0.86 | 0.84 |
| pair | quiet_adt | 0.42 | 0.64 | 0.62 | 0.19 | 0.21 | 0.23 |
| pair | single | 0.48 | 0.44 | 0.50 | 0.33 | 0.34 | 0.36 |
| split_backing | adt | 0.66 | 0.80 | 0.97 | 0.99 | 0.99 | 1.00 |
| split_backing | adt_tape | 0.81 | 0.91 | 0.97 | 0.96 | 0.95 | 0.94 |
| split_backing | real_octave | 0.33 | 0.67 | 0.83 | 1.00 | 1.00 | 1.00 |
| split_backing | real_unison | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| split_backing | single | 0.40 | 0.59 | 0.61 | 0.31 | 0.32 | 0.35 |
| stacked | adt | 0.74 | 0.80 | 0.75 | 0.86 | 0.85 | 0.87 |
| stacked | adt_tape | 0.69 | 0.77 | 0.67 | 0.79 | 0.78 | 0.80 |
| stacked | chorus | 0.68 | 0.77 | 0.63 | 0.78 | 0.79 | 0.80 |
| stacked | chorus_borderline | 0.70 | 0.79 | 0.74 | 0.91 | 0.91 | 0.91 |
| stacked | quiet_adt | 0.58 | 0.66 | 0.62 | 0.22 | 0.23 | 0.25 |
| stacked | quiet_real | 0.56 | 0.92 | 0.52 | 0.47 | 0.50 | 0.54 |
| stacked | real_octave | 0.00 | 0.55 | 0.36 | 0.00 | 0.00 | 0.00 |
| stacked | real_unclear | 0.00 | 0.30 | 0.20 | 0.00 | 0.00 | 0.00 |
| stacked | real_unison | 0.78 | 0.87 | 0.78 | 0.87 | 0.86 | 0.85 |
| stacked | single | 0.51 | 0.54 | 0.49 | 0.26 | 0.26 | 0.26 |
| wide | chorus | 0.65 | 0.65 | 0.71 | 0.57 | 0.55 | 0.51 |
| wide | chorus_borderline | 0.70 | 0.75 | 0.82 | 0.77 | 0.75 | 0.77 |
| wide | single | 0.42 | 0.47 | 0.45 | 0.18 | 0.17 | 0.18 |

## Level 1 detection vs layer level (test; -18..-12 dB is the borderline quiet band)

| level_bin | group | cosacorr | hand_mono | hand_stereo | wavlm | wavlm_echo | wavlm_stereo |
|---|---|---|---|---|---|---|---|
| [-18.0, -15.0) | adt | 0.59 | 0.66 | 0.66 | 0.21 | 0.23 | 0.25 |
| [-18.0, -15.0) | real | 0.37 | 0.99 | 0.33 | 0.43 | 0.51 | 0.53 |
| [-15.0, -12.0) | adt | 0.53 | 0.62 | 0.58 | 0.25 | 0.24 | 0.28 |
| [-15.0, -12.0) | real | 0.77 | 0.88 | 0.77 | 0.41 | 0.42 | 0.46 |
| [-12.0, -9.0) | adt | 0.50 | 0.67 | 0.66 | 0.66 | 0.66 | 0.68 |
| [-12.0, -9.0) | real | 0.48 | 0.75 | 0.70 | 0.67 | 0.64 | 0.64 |
| [-9.0, -6.0) | adt | 0.71 | 0.74 | 0.70 | 0.81 | 0.79 | 0.81 |
| [-9.0, -6.0) | real | 0.73 | 0.85 | 0.81 | 0.81 | 0.81 | 0.81 |
| [-6.0, -3.0) | adt | 0.80 | 0.87 | 0.84 | 0.96 | 0.96 | 0.96 |
| [-6.0, -3.0) | real | 0.79 | 0.88 | 0.81 | 0.94 | 0.92 | 0.92 |
| [-3.0, 1.5) | adt | 0.79 | 0.89 | 0.92 | 0.99 | 0.99 | 0.98 |
| [-3.0, 1.5) | real | 0.89 | 0.97 | 0.95 | 0.99 | 1.00 | 1.00 |

## Single false alarms vs the take's leakage (test; leak = level while silent vs singing)

| leak_bin | mean | size | features |
|---|---|---|---|
| (-100, -40] | 0.69 | 657 | cosacorr |
| (-40, -30] | 0.52 | 3802 | cosacorr |
| (-30, -25] | 0.29 | 2018 | cosacorr |
| (-25, -20] | 0.47 | 1990 | cosacorr |
| (-20, 0] | 0.41 | 553 | cosacorr |
| (-100, -40] | 0.53 | 657 | hand_mono |
| (-40, -30] | 0.46 | 3802 | hand_mono |
| (-30, -25] | 0.46 | 2018 | hand_mono |
| (-25, -20] | 0.62 | 1990 | hand_mono |
| (-20, 0] | 0.46 | 553 | hand_mono |
| (-100, -40] | 0.49 | 657 | hand_stereo |
| (-40, -30] | 0.45 | 3802 | hand_stereo |
| (-30, -25] | 0.41 | 2018 | hand_stereo |
| (-25, -20] | 0.56 | 1990 | hand_stereo |
| (-20, 0] | 0.39 | 553 | hand_stereo |
| (-100, -40] | 0.24 | 657 | wavlm |
| (-40, -30] | 0.14 | 3802 | wavlm |
| (-30, -25] | 0.19 | 2018 | wavlm |
| (-25, -20] | 0.30 | 1990 | wavlm |
| (-20, 0] | 0.42 | 553 | wavlm |
| (-100, -40] | 0.24 | 657 | wavlm_echo |
| (-40, -30] | 0.14 | 3802 | wavlm_echo |
| (-30, -25] | 0.18 | 2018 | wavlm_echo |
| (-25, -20] | 0.30 | 1990 | wavlm_echo |
| (-20, 0] | 0.41 | 553 | wavlm_echo |
| (-100, -40] | 0.23 | 657 | wavlm_stereo |
| (-40, -30] | 0.14 | 3802 | wavlm_stereo |
| (-30, -25] | 0.19 | 2018 | wavlm_stereo |
| (-25, -20] | 0.31 | 1990 | wavlm_stereo |
| (-20, 0] | 0.43 | 553 | wavlm_stereo |

## Selected settings

| features | C_L1 | C_L2 | val_macro_L1 | val_macro_L2 |
|---|---|---|---|---|
| cosacorr | 0.100 | 0.010 | 0.575 | 0.610 |
| hand_mono | 1.000 | 0.001 | 0.622 | 0.570 |
| hand_stereo | 0.100 | 0.001 | 0.620 | 0.597 |
| wavlm | 0.001 | 0.100 | 0.735 | 0.612 |
| wavlm_echo | 0.001 | 0.100 | 0.733 | 0.613 |
| wavlm_stereo | 0.001 | 1.000 | 0.726 | 0.632 |
