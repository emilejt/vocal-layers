# Baselines with hierarchical labels (realistic scene, rung C)

Level 1: does it sound doubled (ADT + real doubles) vs not (single + chorus). Level 2, on truly doubled windows: 2+ recorded takes vs 1 take + plugin. Numbers are shares of windows; for single / chorus (Level 1) and ADT (Level 2) lower is better, for the doubles higher is better. 'macro' = mean correct rate over the main conditions (single, chorus, adt, adt_pair, real_unison; octave/unclear are too small), so it does not depend on how much of each condition the data has. Tape-style ADT is never trained on. Borderline (intense chorus, quiet doubles) is never trained on.

## Headline: leave-one-song-out, Level 1 = share predicted 'sounds doubled'

| features | macro | single | chorus | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape | chorus_borderline | quiet_adt | quiet_real | silence_fa |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wavlm | 0.65 | 0.20 | 0.50 | 0.64 | 0.66 | 0.64 | 0.43 | 0.63 | 0.54 | 0.53 | 0.35 | 0.48 | 0.24 |
| hand_mono | 0.54 | 0.41 | 0.48 | 0.54 | 0.57 | 0.50 | 0.38 | 0.75 | 0.58 | 0.51 | 0.49 | 0.51 | 0.18 |
| wavlm_stereo | 0.66 | 0.19 | 0.49 | 0.66 | 0.65 | 0.66 | 0.47 | 0.65 | 0.54 | 0.52 | 0.34 | 0.50 | 0.24 |

## Leave-one-song-out, Level 2 = share predicted '2+ takes' (on truly doubled windows)

| features | macro | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape |
|---|---|---|---|---|---|---|---|
| wavlm | 0.53 | 0.33 | 0.37 | 0.29 | 0.40 | 0.42 | 0.30 |
| hand_mono | 0.53 | 0.44 | 0.39 | 0.41 | 0.56 | 0.81 | 0.34 |
| wavlm_stereo | 0.54 | 0.34 | 0.33 | 0.28 | 0.35 | 0.40 | 0.28 |

Per-song spread (mean and sd over held-out songs, Level 1):

| features | single_mean | single_std | chorus_mean | chorus_std | real_unison_mean | real_unison_std | adt_mean | adt_std |
|---|---|---|---|---|---|---|---|---|
| hand_mono | 0.37 | 0.13 | 0.48 | 0.14 | 0.48 | 0.20 | 0.54 | 0.13 |
| wavlm | 0.22 | 0.13 | 0.50 | 0.12 | 0.64 | 0.15 | 0.64 | 0.11 |
| wavlm_stereo | 0.21 | 0.12 | 0.48 | 0.11 | 0.64 | 0.17 | 0.67 | 0.12 |

## Test split (4 songs), Level 1

| features | macro | single | chorus | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape | chorus_borderline | quiet_adt | quiet_real | silence_fa |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cosacorr | 0.55 | 0.38 | 0.41 | 0.54 | 0.49 | 0.49 | 0.13 | 0.00 | 0.46 | 0.37 | 0.50 | 0.49 | 0.25 |
| hand_mono | 0.56 | 0.53 | 0.60 | 0.66 | 0.62 | 0.67 | 0.22 | 0.30 | 0.69 | 0.54 | 0.70 | 0.67 | 0.26 |
| hand_stereo | 0.56 | 0.51 | 0.59 | 0.66 | 0.59 | 0.63 | 0.83 | 0.10 | 0.71 | 0.57 | 0.66 | 0.63 | 0.32 |
| wavlm | 0.66 | 0.24 | 0.56 | 0.73 | 0.65 | 0.72 | 0.52 | 0.00 | 0.58 | 0.54 | 0.44 | 0.75 | 0.22 |
| wavlm_echo | 0.66 | 0.24 | 0.56 | 0.72 | 0.65 | 0.72 | 0.52 | 0.00 | 0.63 | 0.55 | 0.45 | 0.75 | 0.20 |
| wavlm_stereo | 0.66 | 0.25 | 0.54 | 0.75 | 0.63 | 0.71 | 0.70 | 0.00 | 0.61 | 0.54 | 0.44 | 0.73 | 0.22 |

## Test split, Level 2

| features | macro | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape |
|---|---|---|---|---|---|---|---|
| cosacorr | 0.46 | 0.53 | 0.62 | 0.53 | 0.87 | 0.90 | 0.53 |
| hand_mono | 0.52 | 0.59 | 0.42 | 0.58 | 1.00 | 0.90 | 0.44 |
| hand_stereo | 0.56 | 0.57 | 0.35 | 0.61 | 0.78 | 0.80 | 0.42 |
| wavlm | 0.49 | 0.56 | 0.49 | 0.54 | 0.61 | 0.80 | 0.44 |
| wavlm_echo | 0.50 | 0.61 | 0.50 | 0.61 | 0.70 | 1.00 | 0.43 |
| wavlm_stereo | 0.50 | 0.55 | 0.50 | 0.56 | 0.57 | 0.30 | 0.44 |

## Val vs test macro

| features | split | macro | level |
|---|---|---|---|
| cosacorr | val | 0.54 | L1 |
| cosacorr | test | 0.55 | L1 |
| hand_mono | val | 0.52 | L1 |
| hand_mono | test | 0.56 | L1 |
| hand_stereo | val | 0.52 | L1 |
| hand_stereo | test | 0.56 | L1 |
| wavlm | val | 0.64 | L1 |
| wavlm | test | 0.66 | L1 |
| wavlm_echo | val | 0.65 | L1 |
| wavlm_echo | test | 0.66 | L1 |
| wavlm_stereo | val | 0.64 | L1 |
| wavlm_stereo | test | 0.66 | L1 |
| cosacorr | val | 0.50 | L2 |
| cosacorr | test | 0.46 | L2 |
| hand_mono | val | 0.49 | L2 |
| hand_mono | test | 0.52 | L2 |
| hand_stereo | val | 0.52 | L2 |
| hand_stereo | test | 0.56 | L2 |
| wavlm | val | 0.57 | L2 |
| wavlm | test | 0.49 | L2 |
| wavlm_echo | val | 0.57 | L2 |
| wavlm_echo | test | 0.50 | L2 |
| wavlm_stereo | val | 0.58 | L2 |
| wavlm_stereo | test | 0.50 | L2 |

## Cascade, test, hand_mono (rows = truth, row-normalised)

| truth | 1 take + plugin | 2+ takes | not doubled |
|---|---|---|---|
| 1 take + plugin | 0.29 | 0.36 | 0.35 |
| 2+ takes | 0.26 | 0.40 | 0.35 |
| not doubled | 0.24 | 0.31 | 0.45 |

## Cascade, test, wavlm (rows = truth, row-normalised)

| truth | 1 take + plugin | 2+ takes | not doubled |
|---|---|---|---|
| 1 take + plugin | 0.33 | 0.38 | 0.29 |
| 2+ takes | 0.30 | 0.41 | 0.29 |
| not doubled | 0.12 | 0.19 | 0.68 |

## Cascade, test, wavlm_stereo (rows = truth, row-normalised)

| truth | 1 take + plugin | 2+ takes | not doubled |
|---|---|---|---|
| 1 take + plugin | 0.32 | 0.40 | 0.28 |
| 2+ takes | 0.27 | 0.43 | 0.30 |
| not doubled | 0.12 | 0.20 | 0.68 |

## Level 1 by stereo pan mode (test, share predicted 'sounds doubled')

| pan_mode | group | cosacorr | hand_mono | hand_stereo | wavlm | wavlm_echo | wavlm_stereo |
|---|---|---|---|---|---|---|---|
| center | single | 0.39 | 0.52 | 0.50 | 0.23 | 0.23 | 0.24 |
| main_center | adt | 0.49 | 0.65 | 0.72 | 0.68 | 0.67 | 0.71 |
| main_center | adt_tape | 0.45 | 0.57 | 0.61 | 0.63 | 0.65 | 0.63 |
| main_center | quiet_adt | 0.39 | 0.65 | 0.67 | 0.25 | 0.28 | 0.27 |
| main_center | quiet_real | 1.00 | 0.79 | 0.68 | 0.58 | 0.68 | 0.37 |
| main_center | real_unison | 0.40 | 0.42 | 0.48 | 0.72 | 0.70 | 0.71 |
| main_center | single | 0.49 | 0.51 | 0.58 | 0.22 | 0.22 | 0.25 |
| pair | adt_pair | 0.49 | 0.62 | 0.59 | 0.65 | 0.65 | 0.63 |
| pair | quiet_adt | 0.55 | 0.71 | 0.70 | 0.52 | 0.50 | 0.54 |
| pair | single | 0.25 | 0.38 | 0.40 | 0.24 | 0.21 | 0.17 |
| split_backing | adt | 0.63 | 0.69 | 0.80 | 0.83 | 0.84 | 0.85 |
| split_backing | adt_tape | 0.51 | 0.86 | 0.92 | 0.70 | 0.78 | 0.78 |
| split_backing | real_octave | 0.25 | 0.42 | 0.67 | 1.00 | 1.00 | 1.00 |
| split_backing | real_unison | 0.84 | 0.90 | 0.94 | 0.81 | 0.84 | 0.87 |
| split_backing | single | 0.22 | 0.54 | 0.60 | 0.36 | 0.38 | 0.40 |
| stacked | adt | 0.54 | 0.65 | 0.62 | 0.72 | 0.72 | 0.74 |
| stacked | adt_tape | 0.44 | 0.66 | 0.66 | 0.50 | 0.55 | 0.53 |
| stacked | chorus | 0.48 | 0.69 | 0.60 | 0.58 | 0.58 | 0.56 |
| stacked | chorus_borderline | 0.57 | 0.60 | 0.59 | 0.61 | 0.59 | 0.66 |
| stacked | quiet_adt | 0.52 | 0.71 | 0.65 | 0.47 | 0.48 | 0.46 |
| stacked | quiet_real | 0.42 | 0.66 | 0.63 | 0.77 | 0.76 | 0.78 |
| stacked | real_octave | 0.00 | 0.00 | 1.00 | 0.00 | 0.00 | 0.36 |
| stacked | real_unclear | 0.00 | 0.30 | 0.10 | 0.00 | 0.00 | 0.00 |
| stacked | real_unison | 0.48 | 0.73 | 0.65 | 0.72 | 0.71 | 0.69 |
| stacked | single | 0.41 | 0.64 | 0.60 | 0.26 | 0.26 | 0.27 |
| wide | chorus | 0.37 | 0.56 | 0.58 | 0.56 | 0.55 | 0.53 |
| wide | chorus_borderline | 0.29 | 0.52 | 0.57 | 0.51 | 0.53 | 0.49 |
| wide | single | 0.31 | 0.42 | 0.39 | 0.29 | 0.29 | 0.30 |

## Level 1 detection vs layer level (test; -18..-12 dB is the borderline quiet band)

| level_bin | group | cosacorr | hand_mono | hand_stereo | wavlm | wavlm_echo | wavlm_stereo |
|---|---|---|---|---|---|---|---|
| [-18.0, -15.0) | adt | 0.47 | 0.70 | 0.66 | 0.45 | 0.44 | 0.46 |
| [-18.0, -15.0) | real | 0.83 | 0.93 | 0.85 | 0.63 | 0.65 | 0.55 |
| [-15.0, -12.0) | adt | 0.54 | 0.70 | 0.67 | 0.42 | 0.46 | 0.42 |
| [-15.0, -12.0) | real | 0.17 | 0.43 | 0.43 | 0.86 | 0.84 | 0.90 |
| [-12.0, -9.0) | adt | 0.49 | 0.59 | 0.51 | 0.59 | 0.60 | 0.61 |
| [-12.0, -9.0) | real | 0.42 | 0.55 | 0.46 | 0.74 | 0.66 | 0.58 |
| [-9.0, -6.0) | adt | 0.53 | 0.61 | 0.62 | 0.66 | 0.65 | 0.69 |
| [-9.0, -6.0) | real | 0.32 | 0.58 | 0.63 | 0.65 | 0.68 | 0.67 |
| [-6.0, -3.0) | adt | 0.49 | 0.74 | 0.77 | 0.72 | 0.71 | 0.76 |
| [-6.0, -3.0) | real | 0.61 | 0.71 | 0.62 | 0.77 | 0.76 | 0.78 |
| [-3.0, 1.5) | adt | 0.56 | 0.66 | 0.68 | 0.81 | 0.81 | 0.79 |
| [-3.0, 1.5) | real | 0.52 | 0.76 | 0.73 | 0.74 | 0.74 | 0.71 |

## Single false alarms vs the take's leakage (test; leak = level while silent vs singing)

| leak_bin | mean | size | features |
|---|---|---|---|
| (-100, -40] | 0.33 | 657 | cosacorr |
| (-40, -30] | 0.35 | 3802 | cosacorr |
| (-30, -25] | 0.45 | 2018 | cosacorr |
| (-25, -20] | 0.37 | 1990 | cosacorr |
| (-20, 0] | 0.39 | 553 | cosacorr |
| (-100, -40] | 0.37 | 657 | hand_mono |
| (-40, -30] | 0.54 | 3802 | hand_mono |
| (-30, -25] | 0.51 | 2018 | hand_mono |
| (-25, -20] | 0.55 | 1990 | hand_mono |
| (-20, 0] | 0.56 | 553 | hand_mono |
| (-100, -40] | 0.36 | 657 | hand_stereo |
| (-40, -30] | 0.48 | 3802 | hand_stereo |
| (-30, -25] | 0.52 | 2018 | hand_stereo |
| (-25, -20] | 0.57 | 1990 | hand_stereo |
| (-20, 0] | 0.65 | 553 | hand_stereo |
| (-100, -40] | 0.19 | 657 | wavlm |
| (-40, -30] | 0.16 | 3802 | wavlm |
| (-30, -25] | 0.28 | 2018 | wavlm |
| (-25, -20] | 0.39 | 1990 | wavlm |
| (-20, 0] | 0.24 | 553 | wavlm |
| (-100, -40] | 0.20 | 657 | wavlm_echo |
| (-40, -30] | 0.15 | 3802 | wavlm_echo |
| (-30, -25] | 0.29 | 2018 | wavlm_echo |
| (-25, -20] | 0.38 | 1990 | wavlm_echo |
| (-20, 0] | 0.27 | 553 | wavlm_echo |
| (-100, -40] | 0.18 | 657 | wavlm_stereo |
| (-40, -30] | 0.15 | 3802 | wavlm_stereo |
| (-30, -25] | 0.30 | 2018 | wavlm_stereo |
| (-25, -20] | 0.41 | 1990 | wavlm_stereo |
| (-20, 0] | 0.31 | 553 | wavlm_stereo |

## Selected settings

| features | C_L1 | C_L2 | val_macro_L1 | val_macro_L2 |
|---|---|---|---|---|
| cosacorr | 0.010 | 0.001 | 0.544 | 0.501 |
| hand_mono | 0.001 | 0.010 | 0.517 | 0.490 |
| hand_stereo | 0.001 | 0.100 | 0.523 | 0.521 |
| wavlm | 0.001 | 0.010 | 0.643 | 0.574 |
| wavlm_echo | 0.001 | 0.001 | 0.647 | 0.573 |
| wavlm_stereo | 0.001 | 0.010 | 0.638 | 0.576 |
