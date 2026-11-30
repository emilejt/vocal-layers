# Baselines with hierarchical labels (realistic scene, rung C_fader)

Level 1: does it sound doubled (ADT + real doubles) vs not (single + chorus). Level 2, on truly doubled windows: 2+ recorded takes vs 1 take + plugin. Numbers are shares of windows; for single / chorus (Level 1) and ADT (Level 2) lower is better, for the doubles higher is better. 'macro' = mean correct rate over the main conditions (single, chorus, adt, adt_pair, real_unison; octave/unclear are too small), so it does not depend on how much of each condition the data has. Tape-style ADT is never trained on. Borderline (intense chorus, quiet doubles) is never trained on.

## Headline: leave-one-song-out, Level 1 = share predicted 'sounds doubled'

| features | macro | single | chorus | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape | chorus_borderline | quiet_adt | quiet_real | silence_fa |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wavlm | 0.61 | 0.25 | 0.46 | 0.59 | 0.58 | 0.61 | 0.45 | 0.87 | 0.50 | 0.51 | 0.28 | 0.44 | 0.25 |
| hand_mono | 0.52 | 0.44 | 0.48 | 0.52 | 0.53 | 0.48 | 0.35 | 0.75 | 0.55 | 0.50 | 0.48 | 0.52 | 0.21 |
| wavlm_stereo | 0.61 | 0.25 | 0.45 | 0.60 | 0.57 | 0.60 | 0.45 | 0.85 | 0.50 | 0.50 | 0.27 | 0.45 | 0.26 |

## Leave-one-song-out, Level 2 = share predicted '2+ takes' (on truly doubled windows)

| features | macro | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape |
|---|---|---|---|---|---|---|---|
| wavlm | 0.54 | 0.32 | 0.34 | 0.28 | 0.35 | 0.50 | 0.27 |
| hand_mono | 0.51 | 0.46 | 0.40 | 0.39 | 0.54 | 0.75 | 0.35 |
| wavlm_stereo | 0.55 | 0.32 | 0.32 | 0.28 | 0.31 | 0.50 | 0.27 |

Per-song spread (mean and sd over held-out songs, Level 1):

| features | single_mean | single_std | chorus_mean | chorus_std | real_unison_mean | real_unison_std | adt_mean | adt_std |
|---|---|---|---|---|---|---|---|---|
| hand_mono | 0.40 | 0.14 | 0.47 | 0.15 | 0.45 | 0.21 | 0.51 | 0.13 |
| wavlm | 0.27 | 0.12 | 0.47 | 0.11 | 0.58 | 0.21 | 0.59 | 0.13 |
| wavlm_stereo | 0.26 | 0.12 | 0.45 | 0.10 | 0.58 | 0.19 | 0.61 | 0.14 |

## Test split (4 songs), Level 1

| features | macro | single | chorus | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape | chorus_borderline | quiet_adt | quiet_real | silence_fa |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cosacorr | 0.51 | 0.38 | 0.38 | 0.48 | 0.41 | 0.43 | 0.22 | 0.00 | 0.39 | 0.36 | 0.50 | 0.49 | 0.28 |
| hand_mono | 0.56 | 0.58 | 0.61 | 0.67 | 0.61 | 0.69 | 0.61 | 0.30 | 0.68 | 0.58 | 0.70 | 0.74 | 0.30 |
| hand_stereo | 0.56 | 0.55 | 0.58 | 0.68 | 0.59 | 0.66 | 0.91 | 0.10 | 0.71 | 0.63 | 0.65 | 0.62 | 0.36 |
| wavlm | 0.63 | 0.35 | 0.58 | 0.70 | 0.63 | 0.74 | 0.61 | 0.00 | 0.60 | 0.58 | 0.44 | 0.65 | 0.26 |
| wavlm_echo | 0.62 | 0.35 | 0.57 | 0.69 | 0.63 | 0.73 | 0.65 | 0.20 | 0.62 | 0.57 | 0.43 | 0.67 | 0.24 |
| wavlm_stereo | 0.62 | 0.36 | 0.57 | 0.72 | 0.60 | 0.71 | 1.00 | 0.00 | 0.62 | 0.59 | 0.42 | 0.64 | 0.26 |

## Test split, Level 2

| features | macro | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape |
|---|---|---|---|---|---|---|---|
| cosacorr | 0.47 | 0.52 | 0.56 | 0.49 | 0.83 | 1.00 | 0.49 |
| hand_mono | 0.51 | 0.61 | 0.40 | 0.55 | 1.00 | 0.90 | 0.46 |
| hand_stereo | 0.54 | 0.55 | 0.38 | 0.54 | 0.78 | 0.80 | 0.46 |
| wavlm | 0.50 | 0.50 | 0.46 | 0.47 | 0.30 | 0.00 | 0.37 |
| wavlm_echo | 0.52 | 0.46 | 0.43 | 0.44 | 0.30 | 0.00 | 0.33 |
| wavlm_stereo | 0.52 | 0.48 | 0.43 | 0.46 | 0.30 | 0.00 | 0.39 |

## Val vs test macro

| features | split | macro | level |
|---|---|---|---|
| cosacorr | val | 0.53 | L1 |
| cosacorr | test | 0.51 | L1 |
| hand_mono | val | 0.50 | L1 |
| hand_mono | test | 0.56 | L1 |
| hand_stereo | val | 0.51 | L1 |
| hand_stereo | test | 0.56 | L1 |
| wavlm | val | 0.63 | L1 |
| wavlm | test | 0.63 | L1 |
| wavlm_echo | val | 0.63 | L1 |
| wavlm_echo | test | 0.62 | L1 |
| wavlm_stereo | val | 0.62 | L1 |
| wavlm_stereo | test | 0.62 | L1 |
| cosacorr | val | 0.48 | L2 |
| cosacorr | test | 0.47 | L2 |
| hand_mono | val | 0.48 | L2 |
| hand_mono | test | 0.51 | L2 |
| hand_stereo | val | 0.49 | L2 |
| hand_stereo | test | 0.54 | L2 |
| wavlm | val | 0.57 | L2 |
| wavlm | test | 0.50 | L2 |
| wavlm_echo | val | 0.58 | L2 |
| wavlm_echo | test | 0.52 | L2 |
| wavlm_stereo | val | 0.57 | L2 |
| wavlm_stereo | test | 0.52 | L2 |

## Cascade, test, hand_mono (rows = truth, row-normalised)

| truth | 1 take + plugin | 2+ takes | not doubled |
|---|---|---|---|
| 1 take + plugin | 0.28 | 0.38 | 0.34 |
| 2+ takes | 0.29 | 0.40 | 0.31 |
| not doubled | 0.25 | 0.34 | 0.41 |

## Cascade, test, wavlm (rows = truth, row-normalised)

| truth | 1 take + plugin | 2+ takes | not doubled |
|---|---|---|---|
| 1 take + plugin | 0.34 | 0.35 | 0.31 |
| 2+ takes | 0.36 | 0.37 | 0.27 |
| not doubled | 0.19 | 0.22 | 0.59 |

## Cascade, test, wavlm_stereo (rows = truth, row-normalised)

| truth | 1 take + plugin | 2+ takes | not doubled |
|---|---|---|---|
| 1 take + plugin | 0.35 | 0.34 | 0.31 |
| 2+ takes | 0.35 | 0.36 | 0.29 |
| not doubled | 0.18 | 0.23 | 0.59 |

## Level 1 by stereo pan mode (test, share predicted 'sounds doubled')

| pan_mode | group | cosacorr | hand_mono | hand_stereo | wavlm | wavlm_echo | wavlm_stereo |
|---|---|---|---|---|---|---|---|
| center | single | 0.38 | 0.58 | 0.55 | 0.35 | 0.35 | 0.37 |
| main_center | adt | 0.46 | 0.68 | 0.74 | 0.66 | 0.64 | 0.68 |
| main_center | adt_tape | 0.40 | 0.57 | 0.57 | 0.56 | 0.54 | 0.56 |
| main_center | quiet_adt | 0.41 | 0.69 | 0.68 | 0.34 | 0.33 | 0.34 |
| main_center | quiet_real | 1.00 | 0.79 | 0.74 | 0.47 | 0.74 | 0.47 |
| main_center | real_unison | 0.26 | 0.43 | 0.56 | 0.77 | 0.76 | 0.75 |
| main_center | single | 0.46 | 0.57 | 0.63 | 0.30 | 0.30 | 0.35 |
| pair | adt_pair | 0.41 | 0.61 | 0.59 | 0.63 | 0.63 | 0.60 |
| pair | quiet_adt | 0.59 | 0.73 | 0.70 | 0.43 | 0.46 | 0.42 |
| pair | single | 0.26 | 0.50 | 0.42 | 0.34 | 0.32 | 0.27 |
| split_backing | adt | 0.47 | 0.66 | 0.82 | 0.83 | 0.83 | 0.86 |
| split_backing | adt_tape | 0.33 | 0.83 | 0.92 | 0.77 | 0.83 | 0.86 |
| split_backing | real_octave | 0.00 | 0.67 | 0.83 | 1.00 | 1.00 | 1.00 |
| split_backing | real_unison | 0.69 | 0.79 | 0.97 | 0.82 | 0.85 | 0.90 |
| split_backing | single | 0.20 | 0.61 | 0.67 | 0.40 | 0.43 | 0.45 |
| stacked | adt | 0.50 | 0.67 | 0.64 | 0.69 | 0.68 | 0.70 |
| stacked | adt_tape | 0.42 | 0.67 | 0.67 | 0.54 | 0.57 | 0.53 |
| stacked | chorus | 0.44 | 0.67 | 0.59 | 0.57 | 0.57 | 0.56 |
| stacked | chorus_borderline | 0.47 | 0.63 | 0.63 | 0.66 | 0.63 | 0.69 |
| stacked | quiet_adt | 0.50 | 0.70 | 0.63 | 0.47 | 0.46 | 0.44 |
| stacked | quiet_real | 0.42 | 0.73 | 0.60 | 0.68 | 0.66 | 0.66 |
| stacked | real_octave | 0.45 | 0.55 | 1.00 | 0.18 | 0.27 | 1.00 |
| stacked | real_unclear | 0.00 | 0.30 | 0.10 | 0.00 | 0.20 | 0.00 |
| stacked | real_unison | 0.46 | 0.77 | 0.67 | 0.72 | 0.70 | 0.67 |
| stacked | single | 0.41 | 0.67 | 0.63 | 0.33 | 0.33 | 0.36 |
| wide | chorus | 0.35 | 0.58 | 0.58 | 0.58 | 0.57 | 0.57 |
| wide | chorus_borderline | 0.31 | 0.55 | 0.63 | 0.55 | 0.55 | 0.54 |
| wide | single | 0.34 | 0.47 | 0.43 | 0.39 | 0.38 | 0.37 |

## Level 1 detection vs layer level (test; -18..-12 dB is the borderline quiet band)

| level_bin | group | cosacorr | hand_mono | hand_stereo | wavlm | wavlm_echo | wavlm_stereo |
|---|---|---|---|---|---|---|---|
| [-18.0, -15.0) | adt | 0.46 | 0.70 | 0.66 | 0.48 | 0.46 | 0.49 |
| [-18.0, -15.0) | real | 0.83 | 0.93 | 0.79 | 0.59 | 0.69 | 0.56 |
| [-15.0, -12.0) | adt | 0.55 | 0.70 | 0.62 | 0.39 | 0.40 | 0.34 |
| [-15.0, -12.0) | real | 0.19 | 0.56 | 0.46 | 0.72 | 0.65 | 0.72 |
| [-12.0, -9.0) | adt | 0.47 | 0.61 | 0.53 | 0.55 | 0.54 | 0.57 |
| [-12.0, -9.0) | real | 0.39 | 0.55 | 0.49 | 0.73 | 0.69 | 0.57 |
| [-9.0, -6.0) | adt | 0.44 | 0.60 | 0.61 | 0.54 | 0.52 | 0.56 |
| [-9.0, -6.0) | real | 0.29 | 0.61 | 0.70 | 0.67 | 0.68 | 0.68 |
| [-6.0, -3.0) | adt | 0.43 | 0.73 | 0.75 | 0.73 | 0.71 | 0.75 |
| [-6.0, -3.0) | real | 0.54 | 0.77 | 0.63 | 0.76 | 0.73 | 0.73 |
| [-3.0, 1.5) | adt | 0.50 | 0.68 | 0.73 | 0.85 | 0.84 | 0.83 |
| [-3.0, 1.5) | real | 0.47 | 0.74 | 0.76 | 0.81 | 0.80 | 0.78 |

## Single false alarms vs the take's leakage (test; leak = level while silent vs singing)

| leak_bin | mean | size | features |
|---|---|---|---|
| (-100, -40] | 0.28 | 657 | cosacorr |
| (-40, -30] | 0.33 | 3802 | cosacorr |
| (-30, -25] | 0.49 | 2018 | cosacorr |
| (-25, -20] | 0.37 | 1990 | cosacorr |
| (-20, 0] | 0.41 | 553 | cosacorr |
| (-100, -40] | 0.43 | 657 | hand_mono |
| (-40, -30] | 0.59 | 3802 | hand_mono |
| (-30, -25] | 0.56 | 2018 | hand_mono |
| (-25, -20] | 0.61 | 1990 | hand_mono |
| (-20, 0] | 0.64 | 553 | hand_mono |
| (-100, -40] | 0.40 | 657 | hand_stereo |
| (-40, -30] | 0.51 | 3802 | hand_stereo |
| (-30, -25] | 0.55 | 2018 | hand_stereo |
| (-25, -20] | 0.63 | 1990 | hand_stereo |
| (-20, 0] | 0.71 | 553 | hand_stereo |
| (-100, -40] | 0.30 | 657 | wavlm |
| (-40, -30] | 0.27 | 3802 | wavlm |
| (-30, -25] | 0.38 | 2018 | wavlm |
| (-25, -20] | 0.51 | 1990 | wavlm |
| (-20, 0] | 0.36 | 553 | wavlm |
| (-100, -40] | 0.30 | 657 | wavlm_echo |
| (-40, -30] | 0.27 | 3802 | wavlm_echo |
| (-30, -25] | 0.37 | 2018 | wavlm_echo |
| (-25, -20] | 0.50 | 1990 | wavlm_echo |
| (-20, 0] | 0.36 | 553 | wavlm_echo |
| (-100, -40] | 0.27 | 657 | wavlm_stereo |
| (-40, -30] | 0.26 | 3802 | wavlm_stereo |
| (-30, -25] | 0.41 | 2018 | wavlm_stereo |
| (-25, -20] | 0.53 | 1990 | wavlm_stereo |
| (-20, 0] | 0.43 | 553 | wavlm_stereo |

## Selected settings

| features | C_L1 | C_L2 | val_macro_L1 | val_macro_L2 |
|---|---|---|---|---|
| cosacorr | 0.001 | 1.000 | 0.533 | 0.481 |
| hand_mono | 0.001 | 0.010 | 0.500 | 0.475 |
| hand_stereo | 0.001 | 0.100 | 0.509 | 0.491 |
| wavlm | 0.001 | 0.100 | 0.627 | 0.570 |
| wavlm_echo | 0.001 | 1.000 | 0.629 | 0.581 |
| wavlm_stereo | 0.001 | 1.000 | 0.622 | 0.569 |
