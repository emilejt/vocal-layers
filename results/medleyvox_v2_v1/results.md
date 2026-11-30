# Baselines with hierarchical labels (clean vocals)

Level 1: does it sound doubled (ADT + real doubles) vs not (single + chorus). Level 2, on truly doubled windows: 2+ recorded takes vs 1 take + plugin. Numbers are shares of windows; for single / chorus (Level 1) and ADT (Level 2) lower is better, for the doubles higher is better. 'macro' = mean correct rate over the main conditions (single, chorus, adt, adt_pair, real_unison; octave/unclear are too small), so it does not depend on how much of each condition the data has. Tape-style ADT is never trained on. Borderline (intense chorus, quiet doubles) is never trained on.

## Headline: leave-one-song-out, Level 1 = share predicted 'sounds doubled'

| features | macro | single | chorus | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape | chorus_borderline | quiet_adt | quiet_real |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wavlm | 0.79 | 0.08 | 0.46 | 0.83 | 0.90 | 0.79 | 0.63 | 0.04 | 0.72 | 0.73 | 0.24 | 0.29 |
| hand_mono | 0.64 | 0.29 | 0.46 | 0.67 | 0.68 | 0.63 | 0.53 | 0.15 | 0.68 | 0.62 | 0.40 | 0.31 |
| wavlm_stereo | 0.80 | 0.08 | 0.45 | 0.83 | 0.89 | 0.79 | 0.64 | 0.04 | 0.74 | 0.70 | 0.26 | 0.29 |

## Leave-one-song-out, Level 2 = share predicted '2+ takes' (on truly doubled windows)

| features | macro | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape |
|---|---|---|---|---|---|---|---|
| wavlm | 0.72 | 0.23 | 0.15 | 0.53 | 0.53 | 0.25 | 0.25 |
| hand_mono | 0.61 | 0.36 | 0.29 | 0.50 | 0.39 | 0.58 | 0.28 |
| wavlm_stereo | 0.73 | 0.23 | 0.10 | 0.54 | 0.57 | 0.25 | 0.23 |

Per-song spread (mean and sd over held-out songs, Level 1):

| features | single_mean | single_std | chorus_mean | chorus_std | real_unison_mean | real_unison_std | adt_mean | adt_std |
|---|---|---|---|---|---|---|---|---|
| hand_mono | 0.29 | 0.12 | 0.48 | 0.17 | 0.61 | 0.24 | 0.68 | 0.14 |
| wavlm | 0.08 | 0.13 | 0.51 | 0.17 | 0.85 | 0.15 | 0.83 | 0.09 |
| wavlm_stereo | 0.08 | 0.12 | 0.49 | 0.15 | 0.85 | 0.14 | 0.83 | 0.10 |

## Test split (4 songs), Level 1

| features | macro | single | chorus | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape | chorus_borderline | quiet_adt | quiet_real |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cosacorr | 0.64 | 0.54 | 0.71 | 0.77 | 0.82 | 0.87 | 0.39 | 0.00 | 0.70 | 0.78 | 0.64 | 0.66 |
| hand_mono | 0.68 | 0.47 | 0.60 | 0.80 | 0.81 | 0.85 | 0.70 | 1.00 | 0.75 | 0.70 | 0.56 | 0.70 |
| hand_stereo | 0.69 | 0.35 | 0.77 | 0.78 | 0.99 | 0.82 | 0.83 | 0.80 | 0.71 | 0.86 | 0.60 | 0.61 |
| wavlm | 0.80 | 0.07 | 0.55 | 0.87 | 0.92 | 0.85 | 0.74 | 0.00 | 0.78 | 0.81 | 0.18 | 0.08 |
| wavlm_echo | 0.80 | 0.07 | 0.55 | 0.87 | 0.91 | 0.85 | 0.74 | 0.00 | 0.78 | 0.79 | 0.18 | 0.06 |
| wavlm_stereo | 0.81 | 0.07 | 0.56 | 0.88 | 0.93 | 0.86 | 0.74 | 0.00 | 0.78 | 0.80 | 0.18 | 0.06 |

## Test split, Level 2

| features | macro | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape |
|---|---|---|---|---|---|---|---|
| cosacorr | 0.45 | 0.72 | 0.72 | 0.79 | 0.70 | 0.80 | 0.65 |
| hand_mono | 0.57 | 0.58 | 0.50 | 0.80 | 0.70 | 1.00 | 0.44 |
| hand_stereo | 0.69 | 0.56 | 0.25 | 0.87 | 0.70 | 1.00 | 0.32 |
| wavlm | 0.66 | 0.49 | 0.31 | 0.76 | 1.00 | 1.00 | 0.54 |
| wavlm_echo | 0.67 | 0.46 | 0.30 | 0.77 | 0.91 | 1.00 | 0.51 |
| wavlm_stereo | 0.69 | 0.50 | 0.21 | 0.78 | 1.00 | 1.00 | 0.58 |

## Val vs test macro

| features | split | macro | level |
|---|---|---|---|
| cosacorr | val | 0.57 | L1 |
| cosacorr | test | 0.64 | L1 |
| hand_mono | val | 0.61 | L1 |
| hand_mono | test | 0.68 | L1 |
| hand_stereo | val | 0.65 | L1 |
| hand_stereo | test | 0.69 | L1 |
| wavlm | val | 0.78 | L1 |
| wavlm | test | 0.80 | L1 |
| wavlm_echo | val | 0.78 | L1 |
| wavlm_echo | test | 0.80 | L1 |
| wavlm_stereo | val | 0.78 | L1 |
| wavlm_stereo | test | 0.81 | L1 |
| cosacorr | val | 0.61 | L2 |
| cosacorr | test | 0.45 | L2 |
| hand_mono | val | 0.52 | L2 |
| hand_mono | test | 0.57 | L2 |
| hand_stereo | val | 0.65 | L2 |
| hand_stereo | test | 0.69 | L2 |
| wavlm | val | 0.72 | L2 |
| wavlm | test | 0.66 | L2 |
| wavlm_echo | val | 0.72 | L2 |
| wavlm_echo | test | 0.67 | L2 |
| wavlm_stereo | val | 0.71 | L2 |
| wavlm_stereo | test | 0.69 | L2 |

## Cascade, test, hand_mono (rows = truth, row-normalised)

| truth | 1 take + plugin | 2+ takes | not doubled |
|---|---|---|---|
| 1 take + plugin | 0.34 | 0.46 | 0.20 |
| 2+ takes | 0.16 | 0.68 | 0.15 |
| not doubled | 0.15 | 0.35 | 0.50 |

## Cascade, test, wavlm (rows = truth, row-normalised)

| truth | 1 take + plugin | 2+ takes | not doubled |
|---|---|---|---|
| 1 take + plugin | 0.50 | 0.39 | 0.12 |
| 2+ takes | 0.20 | 0.64 | 0.16 |
| not doubled | 0.09 | 0.10 | 0.81 |

## Cascade, test, wavlm_stereo (rows = truth, row-normalised)

| truth | 1 take + plugin | 2+ takes | not doubled |
|---|---|---|---|
| 1 take + plugin | 0.52 | 0.37 | 0.11 |
| 2+ takes | 0.19 | 0.65 | 0.16 |
| not doubled | 0.09 | 0.10 | 0.81 |

## Level 1 by stereo pan mode (test, share predicted 'sounds doubled')

| pan_mode | group | cosacorr | hand_mono | hand_stereo | wavlm | wavlm_echo | wavlm_stereo |
|---|---|---|---|---|---|---|---|
| center | single | 0.55 | 0.46 | 0.34 | 0.07 | 0.07 | 0.07 |
| main_center | adt | 0.71 | 0.77 | 0.97 | 0.87 | 0.88 | 0.91 |
| main_center | adt_tape | 0.55 | 0.66 | 0.92 | 0.48 | 0.47 | 0.51 |
| main_center | quiet_adt | 0.57 | 0.46 | 0.90 | 0.30 | 0.31 | 0.34 |
| main_center | quiet_real | 0.42 | 0.21 | 0.74 | 0.00 | 0.00 | 0.00 |
| main_center | real_unison | 0.83 | 0.78 | 1.00 | 0.82 | 0.81 | 0.86 |
| main_center | single | 0.50 | 0.35 | 0.31 | 0.09 | 0.10 | 0.11 |
| pair | adt_pair | 0.82 | 0.81 | 0.99 | 0.92 | 0.91 | 0.93 |
| pair | quiet_adt | 0.45 | 0.60 | 0.92 | 0.17 | 0.19 | 0.21 |
| pair | single | 0.57 | 0.52 | 0.39 | 0.06 | 0.05 | 0.06 |
| split_backing | adt | 0.75 | 0.81 | 1.00 | 1.00 | 1.00 | 0.99 |
| split_backing | adt_tape | 0.84 | 0.90 | 0.99 | 0.95 | 0.93 | 0.96 |
| split_backing | real_octave | 0.42 | 0.83 | 1.00 | 1.00 | 1.00 | 1.00 |
| split_backing | real_unison | 0.97 | 0.91 | 1.00 | 0.94 | 0.93 | 0.91 |
| split_backing | single | 0.52 | 0.43 | 0.22 | 0.08 | 0.05 | 0.09 |
| stacked | adt | 0.79 | 0.80 | 0.68 | 0.85 | 0.85 | 0.85 |
| stacked | adt_tape | 0.71 | 0.73 | 0.49 | 0.84 | 0.85 | 0.83 |
| stacked | chorus | 0.73 | 0.65 | 0.49 | 0.74 | 0.75 | 0.74 |
| stacked | chorus_borderline | 0.73 | 0.74 | 0.58 | 0.92 | 0.92 | 0.91 |
| stacked | quiet_adt | 0.69 | 0.58 | 0.46 | 0.15 | 0.15 | 0.13 |
| stacked | quiet_real | 0.69 | 0.77 | 0.59 | 0.09 | 0.07 | 0.07 |
| stacked | real_octave | 0.36 | 0.55 | 0.64 | 0.45 | 0.45 | 0.45 |
| stacked | real_unclear | 0.00 | 1.00 | 0.80 | 0.00 | 0.00 | 0.00 |
| stacked | real_unison | 0.87 | 0.86 | 0.73 | 0.85 | 0.85 | 0.85 |
| stacked | single | 0.54 | 0.49 | 0.37 | 0.09 | 0.08 | 0.08 |
| wide | chorus | 0.70 | 0.57 | 0.92 | 0.45 | 0.44 | 0.46 |
| wide | chorus_borderline | 0.80 | 0.68 | 0.98 | 0.76 | 0.74 | 0.76 |
| wide | single | 0.50 | 0.52 | 0.39 | 0.04 | 0.04 | 0.04 |

## Level 1 detection vs layer level (test; -18..-12 dB is the borderline quiet band)

| level_bin | group | cosacorr | hand_mono | hand_stereo | wavlm | wavlm_echo | wavlm_stereo |
|---|---|---|---|---|---|---|---|
| [-18.0, -15.0) | adt | 0.72 | 0.56 | 0.59 | 0.16 | 0.16 | 0.16 |
| [-18.0, -15.0) | real | 0.57 | 0.67 | 0.65 | 0.00 | 0.00 | 0.00 |
| [-15.0, -12.0) | adt | 0.52 | 0.57 | 0.62 | 0.20 | 0.21 | 0.21 |
| [-15.0, -12.0) | real | 0.74 | 0.73 | 0.57 | 0.15 | 0.12 | 0.12 |
| [-12.0, -9.0) | adt | 0.60 | 0.70 | 0.71 | 0.61 | 0.61 | 0.65 |
| [-12.0, -9.0) | real | 0.53 | 0.67 | 0.46 | 0.35 | 0.35 | 0.39 |
| [-9.0, -6.0) | adt | 0.81 | 0.77 | 0.76 | 0.86 | 0.85 | 0.86 |
| [-9.0, -6.0) | real | 0.90 | 0.88 | 0.83 | 0.79 | 0.78 | 0.79 |
| [-6.0, -3.0) | adt | 0.80 | 0.85 | 0.83 | 0.99 | 0.99 | 0.98 |
| [-6.0, -3.0) | real | 0.92 | 0.85 | 0.85 | 0.96 | 0.96 | 0.97 |
| [-3.0, 1.5) | adt | 0.83 | 0.85 | 0.93 | 0.99 | 0.99 | 0.99 |
| [-3.0, 1.5) | real | 0.90 | 0.88 | 0.90 | 0.98 | 0.98 | 0.97 |

## Single false alarms vs the take's leakage (test; leak = level while silent vs singing)

| leak_bin | mean | size | features |
|---|---|---|---|
| (-100, -40] | 0.75 | 657 | cosacorr |
| (-40, -30] | 0.58 | 3802 | cosacorr |
| (-30, -25] | 0.34 | 2018 | cosacorr |
| (-25, -20] | 0.57 | 1990 | cosacorr |
| (-20, 0] | 0.62 | 553 | cosacorr |
| (-100, -40] | 0.54 | 657 | hand_mono |
| (-40, -30] | 0.37 | 3802 | hand_mono |
| (-30, -25] | 0.40 | 2018 | hand_mono |
| (-25, -20] | 0.67 | 1990 | hand_mono |
| (-20, 0] | 0.67 | 553 | hand_mono |
| (-100, -40] | 0.35 | 657 | hand_stereo |
| (-40, -30] | 0.28 | 3802 | hand_stereo |
| (-30, -25] | 0.28 | 2018 | hand_stereo |
| (-25, -20] | 0.51 | 1990 | hand_stereo |
| (-20, 0] | 0.55 | 553 | hand_stereo |
| (-100, -40] | 0.16 | 657 | wavlm |
| (-40, -30] | 0.09 | 3802 | wavlm |
| (-30, -25] | 0.06 | 2018 | wavlm |
| (-25, -20] | 0.02 | 1990 | wavlm |
| (-20, 0] | 0.05 | 553 | wavlm |
| (-100, -40] | 0.16 | 657 | wavlm_echo |
| (-40, -30] | 0.08 | 3802 | wavlm_echo |
| (-30, -25] | 0.05 | 2018 | wavlm_echo |
| (-25, -20] | 0.02 | 1990 | wavlm_echo |
| (-20, 0] | 0.04 | 553 | wavlm_echo |
| (-100, -40] | 0.17 | 657 | wavlm_stereo |
| (-40, -30] | 0.08 | 3802 | wavlm_stereo |
| (-30, -25] | 0.06 | 2018 | wavlm_stereo |
| (-25, -20] | 0.02 | 1990 | wavlm_stereo |
| (-20, 0] | 0.05 | 553 | wavlm_stereo |

## Selected settings

| features | C_L1 | C_L2 | val_macro_L1 | val_macro_L2 |
|---|---|---|---|---|
| cosacorr | 1.000 | 1.000 | 0.570 | 0.609 |
| hand_mono | 1.000 | 0.001 | 0.607 | 0.524 |
| hand_stereo | 0.001 | 1.000 | 0.649 | 0.653 |
| wavlm | 0.001 | 0.100 | 0.778 | 0.717 |
| wavlm_echo | 0.001 | 0.100 | 0.777 | 0.720 |
| wavlm_stereo | 0.001 | 0.100 | 0.782 | 0.705 |
