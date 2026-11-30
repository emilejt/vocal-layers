# Baselines with hierarchical labels (realistic scene, rung B)

Level 1: does it sound doubled (ADT + real doubles) vs not (single + chorus). Level 2, on truly doubled windows: 2+ recorded takes vs 1 take + plugin. Numbers are shares of windows; for single / chorus (Level 1) and ADT (Level 2) lower is better, for the doubles higher is better. 'macro' = mean correct rate over the main conditions (single, chorus, adt, adt_pair, real_unison; octave/unclear are too small), so it does not depend on how much of each condition the data has. Tape-style ADT is never trained on. Borderline (intense chorus, quiet doubles) is never trained on.

## Headline: leave-one-song-out, Level 1 = share predicted 'sounds doubled'

| features | macro | single | chorus | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape | chorus_borderline | quiet_adt | quiet_real | silence_fa |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wavlm | 0.78 | 0.07 | 0.41 | 0.79 | 0.83 | 0.78 | 0.58 | 0.08 | 0.66 | 0.57 | 0.32 | 0.36 | 0.35 |
| hand_mono | 0.65 | 0.30 | 0.48 | 0.70 | 0.71 | 0.62 | 0.55 | 0.27 | 0.65 | 0.58 | 0.49 | 0.54 | 0.47 |
| wavlm_stereo | 0.80 | 0.07 | 0.36 | 0.82 | 0.80 | 0.81 | 0.57 | 0.08 | 0.69 | 0.48 | 0.35 | 0.36 | 0.34 |

## Leave-one-song-out, Level 2 = share predicted '2+ takes' (on truly doubled windows)

| features | macro | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape |
|---|---|---|---|---|---|---|---|
| wavlm | 0.70 | 0.22 | 0.15 | 0.46 | 0.31 | 0.23 | 0.28 |
| hand_mono | 0.64 | 0.33 | 0.30 | 0.54 | 0.69 | 0.90 | 0.31 |
| wavlm_stereo | 0.71 | 0.23 | 0.13 | 0.49 | 0.28 | 0.23 | 0.25 |

Per-song spread (mean and sd over held-out songs, Level 1):

| features | single_mean | single_std | chorus_mean | chorus_std | real_unison_mean | real_unison_std | adt_mean | adt_std |
|---|---|---|---|---|---|---|---|---|
| hand_mono | 0.29 | 0.11 | 0.49 | 0.13 | 0.62 | 0.18 | 0.69 | 0.13 |
| wavlm | 0.08 | 0.10 | 0.43 | 0.13 | 0.81 | 0.09 | 0.77 | 0.14 |
| wavlm_stereo | 0.09 | 0.10 | 0.37 | 0.11 | 0.83 | 0.09 | 0.80 | 0.13 |

## Test split (4 songs), Level 1

| features | macro | single | chorus | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape | chorus_borderline | quiet_adt | quiet_real | silence_fa |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cosacorr | 0.64 | 0.46 | 0.69 | 0.74 | 0.78 | 0.82 | 0.57 | 0.10 | 0.72 | 0.75 | 0.65 | 0.56 | 0.52 |
| hand_mono | 0.68 | 0.41 | 0.57 | 0.80 | 0.80 | 0.80 | 0.70 | 0.00 | 0.71 | 0.66 | 0.62 | 0.81 | 0.41 |
| hand_stereo | 0.69 | 0.37 | 0.54 | 0.79 | 0.79 | 0.78 | 0.70 | 0.00 | 0.73 | 0.65 | 0.62 | 0.69 | 0.38 |
| wavlm | 0.82 | 0.07 | 0.56 | 0.88 | 0.92 | 0.91 | 0.52 | 0.00 | 0.74 | 0.80 | 0.45 | 0.54 | 0.42 |
| wavlm_echo | 0.82 | 0.07 | 0.54 | 0.89 | 0.91 | 0.89 | 0.52 | 0.00 | 0.71 | 0.77 | 0.46 | 0.51 | 0.42 |
| wavlm_stereo | 0.82 | 0.08 | 0.53 | 0.90 | 0.91 | 0.91 | 0.52 | 0.00 | 0.77 | 0.71 | 0.50 | 0.59 | 0.44 |

## Test split, Level 2

| features | macro | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape |
|---|---|---|---|---|---|---|---|
| cosacorr | 0.46 | 0.69 | 0.70 | 0.76 | 0.91 | 1.00 | 0.65 |
| hand_mono | 0.61 | 0.46 | 0.48 | 0.78 | 0.91 | 1.00 | 0.42 |
| hand_stereo | 0.67 | 0.44 | 0.36 | 0.80 | 0.74 | 1.00 | 0.33 |
| wavlm | 0.70 | 0.31 | 0.17 | 0.58 | 0.96 | 1.00 | 0.38 |
| wavlm_echo | 0.72 | 0.30 | 0.18 | 0.64 | 0.96 | 1.00 | 0.37 |
| wavlm_stereo | 0.71 | 0.35 | 0.15 | 0.64 | 0.96 | 1.00 | 0.39 |

## Val vs test macro

| features | split | macro | level |
|---|---|---|---|
| cosacorr | val | 0.58 | L1 |
| cosacorr | test | 0.64 | L1 |
| hand_mono | val | 0.59 | L1 |
| hand_mono | test | 0.68 | L1 |
| hand_stereo | val | 0.60 | L1 |
| hand_stereo | test | 0.69 | L1 |
| wavlm | val | 0.76 | L1 |
| wavlm | test | 0.82 | L1 |
| wavlm_echo | val | 0.76 | L1 |
| wavlm_echo | test | 0.82 | L1 |
| wavlm_stereo | val | 0.76 | L1 |
| wavlm_stereo | test | 0.82 | L1 |
| cosacorr | val | 0.61 | L2 |
| cosacorr | test | 0.46 | L2 |
| hand_mono | val | 0.59 | L2 |
| hand_mono | test | 0.61 | L2 |
| hand_stereo | val | 0.64 | L2 |
| hand_stereo | test | 0.67 | L2 |
| wavlm | val | 0.68 | L2 |
| wavlm | test | 0.70 | L2 |
| wavlm_echo | val | 0.68 | L2 |
| wavlm_echo | test | 0.72 | L2 |
| wavlm_stereo | val | 0.68 | L2 |
| wavlm_stereo | test | 0.71 | L2 |

## Cascade, test, hand_mono (rows = truth, row-normalised)

| truth | 1 take + plugin | 2+ takes | not doubled |
|---|---|---|---|
| 1 take + plugin | 0.42 | 0.38 | 0.20 |
| 2+ takes | 0.17 | 0.62 | 0.21 |
| not doubled | 0.17 | 0.28 | 0.55 |

## Cascade, test, wavlm (rows = truth, row-normalised)

| truth | 1 take + plugin | 2+ takes | not doubled |
|---|---|---|---|
| 1 take + plugin | 0.64 | 0.25 | 0.11 |
| 2+ takes | 0.36 | 0.52 | 0.11 |
| not doubled | 0.09 | 0.10 | 0.81 |

## Cascade, test, wavlm_stereo (rows = truth, row-normalised)

| truth | 1 take + plugin | 2+ takes | not doubled |
|---|---|---|---|
| 1 take + plugin | 0.62 | 0.29 | 0.10 |
| 2+ takes | 0.30 | 0.58 | 0.11 |
| not doubled | 0.09 | 0.10 | 0.81 |

## Level 1 by stereo pan mode (test, share predicted 'sounds doubled')

| pan_mode | group | cosacorr | hand_mono | hand_stereo | wavlm | wavlm_echo | wavlm_stereo |
|---|---|---|---|---|---|---|---|
| center | single | 0.45 | 0.42 | 0.35 | 0.07 | 0.07 | 0.08 |
| main_center | adt | 0.65 | 0.79 | 0.94 | 0.84 | 0.85 | 0.87 |
| main_center | adt_tape | 0.57 | 0.56 | 0.58 | 0.58 | 0.56 | 0.62 |
| main_center | quiet_adt | 0.68 | 0.48 | 0.67 | 0.48 | 0.48 | 0.51 |
| main_center | quiet_real | 0.79 | 0.79 | 0.84 | 0.53 | 0.42 | 0.63 |
| main_center | real_unison | 0.74 | 0.76 | 0.94 | 0.89 | 0.87 | 0.93 |
| main_center | single | 0.47 | 0.32 | 0.42 | 0.07 | 0.06 | 0.07 |
| pair | adt_pair | 0.78 | 0.80 | 0.79 | 0.92 | 0.91 | 0.91 |
| pair | quiet_adt | 0.62 | 0.64 | 0.56 | 0.56 | 0.54 | 0.58 |
| pair | single | 0.48 | 0.40 | 0.44 | 0.04 | 0.04 | 0.05 |
| split_backing | adt | 0.72 | 0.77 | 0.90 | 0.93 | 0.94 | 0.94 |
| split_backing | adt_tape | 0.86 | 0.84 | 0.93 | 0.84 | 0.78 | 0.82 |
| split_backing | real_octave | 0.33 | 0.75 | 0.83 | 1.00 | 1.00 | 1.00 |
| split_backing | real_unison | 1.00 | 0.74 | 0.97 | 1.00 | 0.97 | 0.90 |
| split_backing | single | 0.40 | 0.36 | 0.61 | 0.17 | 0.18 | 0.19 |
| stacked | adt | 0.78 | 0.81 | 0.72 | 0.89 | 0.89 | 0.91 |
| stacked | adt_tape | 0.72 | 0.73 | 0.71 | 0.76 | 0.76 | 0.82 |
| stacked | chorus | 0.70 | 0.64 | 0.58 | 0.64 | 0.63 | 0.72 |
| stacked | chorus_borderline | 0.75 | 0.73 | 0.64 | 0.90 | 0.91 | 0.89 |
| stacked | quiet_adt | 0.65 | 0.65 | 0.62 | 0.42 | 0.44 | 0.48 |
| stacked | quiet_real | 0.53 | 0.81 | 0.67 | 0.54 | 0.52 | 0.58 |
| stacked | real_octave | 0.82 | 0.64 | 0.55 | 0.00 | 0.00 | 0.00 |
| stacked | real_unclear | 0.10 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| stacked | real_unison | 0.83 | 0.82 | 0.70 | 0.90 | 0.89 | 0.90 |
| stacked | single | 0.51 | 0.44 | 0.41 | 0.09 | 0.08 | 0.10 |
| wide | chorus | 0.69 | 0.53 | 0.52 | 0.51 | 0.50 | 0.43 |
| wide | chorus_borderline | 0.74 | 0.63 | 0.65 | 0.75 | 0.72 | 0.63 |
| wide | single | 0.40 | 0.40 | 0.37 | 0.04 | 0.04 | 0.04 |

## Level 1 detection vs layer level (test; -18..-12 dB is the borderline quiet band)

| level_bin | group | cosacorr | hand_mono | hand_stereo | wavlm | wavlm_echo | wavlm_stereo |
|---|---|---|---|---|---|---|---|
| [-18.0, -15.0) | adt | 0.65 | 0.62 | 0.62 | 0.40 | 0.40 | 0.44 |
| [-18.0, -15.0) | real | 0.33 | 0.75 | 0.69 | 0.25 | 0.20 | 0.33 |
| [-15.0, -12.0) | adt | 0.65 | 0.61 | 0.62 | 0.52 | 0.54 | 0.57 |
| [-15.0, -12.0) | real | 0.78 | 0.86 | 0.69 | 0.80 | 0.79 | 0.83 |
| [-12.0, -9.0) | adt | 0.54 | 0.71 | 0.71 | 0.71 | 0.70 | 0.73 |
| [-12.0, -9.0) | real | 0.58 | 0.78 | 0.68 | 0.73 | 0.70 | 0.72 |
| [-9.0, -6.0) | adt | 0.79 | 0.78 | 0.74 | 0.89 | 0.90 | 0.92 |
| [-9.0, -6.0) | real | 0.80 | 0.85 | 0.78 | 0.93 | 0.93 | 0.94 |
| [-6.0, -3.0) | adt | 0.85 | 0.86 | 0.82 | 0.97 | 0.97 | 0.96 |
| [-6.0, -3.0) | real | 0.85 | 0.78 | 0.78 | 0.90 | 0.88 | 0.90 |
| [-3.0, 1.5) | adt | 0.78 | 0.83 | 0.85 | 0.95 | 0.95 | 0.96 |
| [-3.0, 1.5) | real | 0.90 | 0.80 | 0.82 | 0.96 | 0.95 | 0.95 |

## Single false alarms vs the take's leakage (test; leak = level while silent vs singing)

| leak_bin | mean | size | features |
|---|---|---|---|
| (-100, -40] | 0.72 | 657 | cosacorr |
| (-40, -30] | 0.52 | 3802 | cosacorr |
| (-30, -25] | 0.29 | 2018 | cosacorr |
| (-25, -20] | 0.43 | 1990 | cosacorr |
| (-20, 0] | 0.39 | 553 | cosacorr |
| (-100, -40] | 0.32 | 657 | hand_mono |
| (-40, -30] | 0.35 | 3802 | hand_mono |
| (-30, -25] | 0.37 | 2018 | hand_mono |
| (-25, -20] | 0.58 | 1990 | hand_mono |
| (-20, 0] | 0.52 | 553 | hand_mono |
| (-100, -40] | 0.34 | 657 | hand_stereo |
| (-40, -30] | 0.34 | 3802 | hand_stereo |
| (-30, -25] | 0.32 | 2018 | hand_stereo |
| (-25, -20] | 0.49 | 1990 | hand_stereo |
| (-20, 0] | 0.42 | 553 | hand_stereo |
| (-100, -40] | 0.10 | 657 | wavlm |
| (-40, -30] | 0.06 | 3802 | wavlm |
| (-30, -25] | 0.10 | 2018 | wavlm |
| (-25, -20] | 0.06 | 1990 | wavlm |
| (-20, 0] | 0.09 | 553 | wavlm |
| (-100, -40] | 0.07 | 657 | wavlm_echo |
| (-40, -30] | 0.06 | 3802 | wavlm_echo |
| (-30, -25] | 0.09 | 2018 | wavlm_echo |
| (-25, -20] | 0.06 | 1990 | wavlm_echo |
| (-20, 0] | 0.08 | 553 | wavlm_echo |
| (-100, -40] | 0.13 | 657 | wavlm_stereo |
| (-40, -30] | 0.07 | 3802 | wavlm_stereo |
| (-30, -25] | 0.11 | 2018 | wavlm_stereo |
| (-25, -20] | 0.05 | 1990 | wavlm_stereo |
| (-20, 0] | 0.09 | 553 | wavlm_stereo |

## Selected settings

| features | C_L1 | C_L2 | val_macro_L1 | val_macro_L2 |
|---|---|---|---|---|
| cosacorr | 0.100 | 0.010 | 0.580 | 0.612 |
| hand_mono | 0.100 | 0.001 | 0.586 | 0.587 |
| hand_stereo | 0.100 | 0.010 | 0.600 | 0.635 |
| wavlm | 0.010 | 1.000 | 0.760 | 0.677 |
| wavlm_echo | 0.010 | 1.000 | 0.761 | 0.686 |
| wavlm_stereo | 0.010 | 1.000 | 0.758 | 0.682 |
