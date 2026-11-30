# Baselines with hierarchical labels (realistic scene, rung B_fader)

Level 1: does it sound doubled (ADT + real doubles) vs not (single + chorus). Level 2, on truly doubled windows: 2+ recorded takes vs 1 take + plugin. Numbers are shares of windows; for single / chorus (Level 1) and ADT (Level 2) lower is better, for the doubles higher is better. 'macro' = mean correct rate over the main conditions (single, chorus, adt, adt_pair, real_unison; octave/unclear are too small), so it does not depend on how much of each condition the data has. Tape-style ADT is never trained on. Borderline (intense chorus, quiet doubles) is never trained on.

## Headline: leave-one-song-out, Level 1 = share predicted 'sounds doubled'

| features | macro | single | chorus | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape | chorus_borderline | quiet_adt | quiet_real | silence_fa |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wavlm | 0.76 | 0.09 | 0.50 | 0.77 | 0.86 | 0.75 | 0.52 | 0.00 | 0.67 | 0.71 | 0.18 | 0.23 | 0.37 |
| hand_mono | 0.63 | 0.34 | 0.45 | 0.66 | 0.66 | 0.60 | 0.52 | 0.33 | 0.62 | 0.55 | 0.43 | 0.40 | 0.49 |
| wavlm_stereo | 0.76 | 0.10 | 0.39 | 0.77 | 0.76 | 0.76 | 0.53 | 0.12 | 0.66 | 0.55 | 0.19 | 0.22 | 0.35 |

## Leave-one-song-out, Level 2 = share predicted '2+ takes' (on truly doubled windows)

| features | macro | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape |
|---|---|---|---|---|---|---|---|
| wavlm | 0.67 | 0.24 | 0.18 | 0.44 | 0.23 | 0.46 | 0.27 |
| hand_mono | 0.61 | 0.36 | 0.31 | 0.49 | 0.54 | 0.87 | 0.31 |
| wavlm_stereo | 0.69 | 0.24 | 0.15 | 0.46 | 0.27 | 0.42 | 0.24 |

Per-song spread (mean and sd over held-out songs, Level 1):

| features | single_mean | single_std | chorus_mean | chorus_std | real_unison_mean | real_unison_std | adt_mean | adt_std |
|---|---|---|---|---|---|---|---|---|
| hand_mono | 0.33 | 0.12 | 0.46 | 0.13 | 0.61 | 0.18 | 0.66 | 0.14 |
| wavlm | 0.11 | 0.13 | 0.53 | 0.11 | 0.78 | 0.10 | 0.74 | 0.17 |
| wavlm_stereo | 0.12 | 0.13 | 0.40 | 0.09 | 0.77 | 0.15 | 0.74 | 0.15 |

## Test split (4 songs), Level 1

| features | macro | single | chorus | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape | chorus_borderline | quiet_adt | quiet_real | silence_fa |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cosacorr | 0.62 | 0.50 | 0.66 | 0.72 | 0.74 | 0.77 | 0.30 | 0.30 | 0.71 | 0.75 | 0.60 | 0.47 | 0.51 |
| hand_mono | 0.66 | 0.47 | 0.57 | 0.78 | 0.77 | 0.80 | 0.70 | 0.50 | 0.70 | 0.67 | 0.58 | 0.78 | 0.43 |
| hand_stereo | 0.67 | 0.44 | 0.57 | 0.77 | 0.80 | 0.76 | 0.74 | 0.10 | 0.72 | 0.68 | 0.58 | 0.67 | 0.41 |
| wavlm | 0.77 | 0.11 | 0.68 | 0.87 | 0.92 | 0.83 | 0.52 | 0.00 | 0.84 | 0.84 | 0.25 | 0.26 | 0.49 |
| wavlm_echo | 0.77 | 0.10 | 0.67 | 0.88 | 0.93 | 0.84 | 0.52 | 0.00 | 0.82 | 0.83 | 0.26 | 0.30 | 0.49 |
| wavlm_stereo | 0.77 | 0.15 | 0.60 | 0.90 | 0.85 | 0.84 | 0.52 | 0.00 | 0.80 | 0.73 | 0.32 | 0.33 | 0.47 |

## Test split, Level 2

| features | macro | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape |
|---|---|---|---|---|---|---|---|
| cosacorr | 0.46 | 0.71 | 0.68 | 0.77 | 0.74 | 1.00 | 0.66 |
| hand_mono | 0.59 | 0.48 | 0.47 | 0.71 | 0.52 | 1.00 | 0.40 |
| hand_stereo | 0.61 | 0.49 | 0.41 | 0.73 | 0.57 | 1.00 | 0.34 |
| wavlm | 0.69 | 0.36 | 0.21 | 0.64 | 0.83 | 1.00 | 0.39 |
| wavlm_echo | 0.70 | 0.35 | 0.21 | 0.66 | 0.74 | 1.00 | 0.35 |
| wavlm_stereo | 0.69 | 0.38 | 0.22 | 0.66 | 1.00 | 1.00 | 0.40 |

## Val vs test macro

| features | split | macro | level |
|---|---|---|---|
| cosacorr | val | 0.56 | L1 |
| cosacorr | test | 0.62 | L1 |
| hand_mono | val | 0.58 | L1 |
| hand_mono | test | 0.66 | L1 |
| hand_stereo | val | 0.58 | L1 |
| hand_stereo | test | 0.67 | L1 |
| wavlm | val | 0.74 | L1 |
| wavlm | test | 0.77 | L1 |
| wavlm_echo | val | 0.74 | L1 |
| wavlm_echo | test | 0.77 | L1 |
| wavlm_stereo | val | 0.74 | L1 |
| wavlm_stereo | test | 0.77 | L1 |
| cosacorr | val | 0.60 | L2 |
| cosacorr | test | 0.46 | L2 |
| hand_mono | val | 0.56 | L2 |
| hand_mono | test | 0.59 | L2 |
| hand_stereo | val | 0.59 | L2 |
| hand_stereo | test | 0.61 | L2 |
| wavlm | val | 0.63 | L2 |
| wavlm | test | 0.69 | L2 |
| wavlm_echo | val | 0.64 | L2 |
| wavlm_echo | test | 0.70 | L2 |
| wavlm_stereo | val | 0.64 | L2 |
| wavlm_stereo | test | 0.69 | L2 |

## Cascade, test, hand_mono (rows = truth, row-normalised)

| truth | 1 take + plugin | 2+ takes | not doubled |
|---|---|---|---|
| 1 take + plugin | 0.40 | 0.38 | 0.22 |
| 2+ takes | 0.25 | 0.55 | 0.21 |
| not doubled | 0.19 | 0.31 | 0.50 |

## Cascade, test, wavlm (rows = truth, row-normalised)

| truth | 1 take + plugin | 2+ takes | not doubled |
|---|---|---|---|
| 1 take + plugin | 0.60 | 0.28 | 0.11 |
| 2+ takes | 0.31 | 0.51 | 0.19 |
| not doubled | 0.13 | 0.12 | 0.75 |

## Cascade, test, wavlm_stereo (rows = truth, row-normalised)

| truth | 1 take + plugin | 2+ takes | not doubled |
|---|---|---|---|
| 1 take + plugin | 0.58 | 0.31 | 0.11 |
| 2+ takes | 0.27 | 0.55 | 0.18 |
| not doubled | 0.12 | 0.14 | 0.74 |

## Level 1 by stereo pan mode (test, share predicted 'sounds doubled')

| pan_mode | group | cosacorr | hand_mono | hand_stereo | wavlm | wavlm_echo | wavlm_stereo |
|---|---|---|---|---|---|---|---|
| center | single | 0.49 | 0.46 | 0.42 | 0.12 | 0.11 | 0.15 |
| main_center | adt | 0.62 | 0.73 | 0.87 | 0.88 | 0.88 | 0.91 |
| main_center | adt_tape | 0.55 | 0.54 | 0.55 | 0.57 | 0.53 | 0.54 |
| main_center | quiet_adt | 0.67 | 0.50 | 0.68 | 0.35 | 0.37 | 0.45 |
| main_center | quiet_real | 0.68 | 0.79 | 0.89 | 0.00 | 0.00 | 0.11 |
| main_center | real_unison | 0.65 | 0.74 | 0.91 | 0.76 | 0.78 | 0.85 |
| main_center | single | 0.47 | 0.40 | 0.44 | 0.04 | 0.05 | 0.08 |
| pair | adt_pair | 0.74 | 0.77 | 0.80 | 0.92 | 0.93 | 0.85 |
| pair | quiet_adt | 0.48 | 0.56 | 0.48 | 0.50 | 0.48 | 0.45 |
| pair | single | 0.52 | 0.46 | 0.47 | 0.13 | 0.11 | 0.16 |
| split_backing | adt | 0.75 | 0.84 | 0.97 | 1.00 | 1.00 | 1.00 |
| split_backing | adt_tape | 0.83 | 0.82 | 0.94 | 0.99 | 0.96 | 0.94 |
| split_backing | real_octave | 0.33 | 0.75 | 0.92 | 1.00 | 1.00 | 1.00 |
| split_backing | real_unison | 1.00 | 0.84 | 0.97 | 1.00 | 0.97 | 0.79 |
| split_backing | single | 0.47 | 0.40 | 0.62 | 0.29 | 0.29 | 0.31 |
| stacked | adt | 0.75 | 0.79 | 0.70 | 0.85 | 0.85 | 0.87 |
| stacked | adt_tape | 0.72 | 0.71 | 0.69 | 0.89 | 0.88 | 0.86 |
| stacked | chorus | 0.69 | 0.62 | 0.55 | 0.84 | 0.83 | 0.82 |
| stacked | chorus_borderline | 0.75 | 0.72 | 0.63 | 0.93 | 0.94 | 0.91 |
| stacked | quiet_adt | 0.60 | 0.60 | 0.57 | 0.18 | 0.19 | 0.27 |
| stacked | quiet_real | 0.45 | 0.78 | 0.64 | 0.30 | 0.34 | 0.36 |
| stacked | real_octave | 0.27 | 0.64 | 0.55 | 0.00 | 0.00 | 0.00 |
| stacked | real_unclear | 0.30 | 0.50 | 0.10 | 0.00 | 0.00 | 0.00 |
| stacked | real_unison | 0.79 | 0.81 | 0.68 | 0.84 | 0.84 | 0.84 |
| stacked | single | 0.54 | 0.51 | 0.49 | 0.11 | 0.11 | 0.17 |
| wide | chorus | 0.65 | 0.54 | 0.58 | 0.60 | 0.59 | 0.49 |
| wide | chorus_borderline | 0.75 | 0.65 | 0.71 | 0.81 | 0.78 | 0.66 |
| wide | single | 0.45 | 0.47 | 0.44 | 0.07 | 0.07 | 0.14 |

## Level 1 detection vs layer level (test; -18..-12 dB is the borderline quiet band)

| level_bin | group | cosacorr | hand_mono | hand_stereo | wavlm | wavlm_echo | wavlm_stereo |
|---|---|---|---|---|---|---|---|
| [-18.0, -15.0) | adt | 0.62 | 0.63 | 0.63 | 0.23 | 0.22 | 0.29 |
| [-18.0, -15.0) | real | 0.21 | 0.77 | 0.63 | 0.01 | 0.01 | 0.09 |
| [-15.0, -12.0) | adt | 0.56 | 0.51 | 0.51 | 0.28 | 0.32 | 0.36 |
| [-15.0, -12.0) | real | 0.72 | 0.79 | 0.70 | 0.49 | 0.57 | 0.56 |
| [-12.0, -9.0) | adt | 0.49 | 0.68 | 0.69 | 0.64 | 0.64 | 0.71 |
| [-12.0, -9.0) | real | 0.45 | 0.75 | 0.64 | 0.36 | 0.33 | 0.43 |
| [-9.0, -6.0) | adt | 0.73 | 0.70 | 0.66 | 0.84 | 0.84 | 0.84 |
| [-9.0, -6.0) | real | 0.74 | 0.77 | 0.71 | 0.72 | 0.76 | 0.79 |
| [-6.0, -3.0) | adt | 0.83 | 0.85 | 0.82 | 0.99 | 1.00 | 0.98 |
| [-6.0, -3.0) | real | 0.81 | 0.79 | 0.77 | 0.96 | 0.95 | 0.93 |
| [-3.0, 1.5) | adt | 0.80 | 0.86 | 0.90 | 0.99 | 1.00 | 0.97 |
| [-3.0, 1.5) | real | 0.90 | 0.86 | 0.86 | 0.99 | 0.97 | 0.93 |

## Single false alarms vs the take's leakage (test; leak = level while silent vs singing)

| leak_bin | mean | size | features |
|---|---|---|---|
| (-100, -40] | 0.77 | 657 | cosacorr |
| (-40, -30] | 0.58 | 3802 | cosacorr |
| (-30, -25] | 0.31 | 2018 | cosacorr |
| (-25, -20] | 0.47 | 1990 | cosacorr |
| (-20, 0] | 0.39 | 553 | cosacorr |
| (-100, -40] | 0.35 | 657 | hand_mono |
| (-40, -30] | 0.41 | 3802 | hand_mono |
| (-30, -25] | 0.43 | 2018 | hand_mono |
| (-25, -20] | 0.65 | 1990 | hand_mono |
| (-20, 0] | 0.56 | 553 | hand_mono |
| (-100, -40] | 0.39 | 657 | hand_stereo |
| (-40, -30] | 0.40 | 3802 | hand_stereo |
| (-30, -25] | 0.38 | 2018 | hand_stereo |
| (-25, -20] | 0.57 | 1990 | hand_stereo |
| (-20, 0] | 0.49 | 553 | hand_stereo |
| (-100, -40] | 0.25 | 657 | wavlm |
| (-40, -30] | 0.11 | 3802 | wavlm |
| (-30, -25] | 0.12 | 2018 | wavlm |
| (-25, -20] | 0.06 | 1990 | wavlm |
| (-20, 0] | 0.08 | 553 | wavlm |
| (-100, -40] | 0.22 | 657 | wavlm_echo |
| (-40, -30] | 0.10 | 3802 | wavlm_echo |
| (-30, -25] | 0.11 | 2018 | wavlm_echo |
| (-25, -20] | 0.07 | 1990 | wavlm_echo |
| (-20, 0] | 0.08 | 553 | wavlm_echo |
| (-100, -40] | 0.23 | 657 | wavlm_stereo |
| (-40, -30] | 0.16 | 3802 | wavlm_stereo |
| (-30, -25] | 0.18 | 2018 | wavlm_stereo |
| (-25, -20] | 0.10 | 1990 | wavlm_stereo |
| (-20, 0] | 0.11 | 553 | wavlm_stereo |

## Selected settings

| features | C_L1 | C_L2 | val_macro_L1 | val_macro_L2 |
|---|---|---|---|---|
| cosacorr | 1.000 | 0.100 | 0.562 | 0.602 |
| hand_mono | 1.000 | 0.001 | 0.578 | 0.561 |
| hand_stereo | 0.100 | 0.001 | 0.585 | 0.588 |
| wavlm | 0.001 | 1.000 | 0.743 | 0.634 |
| wavlm_echo | 0.001 | 1.000 | 0.742 | 0.638 |
| wavlm_stereo | 0.010 | 1.000 | 0.736 | 0.644 |
