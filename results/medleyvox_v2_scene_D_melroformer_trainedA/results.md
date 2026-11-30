# Baselines with hierarchical labels (realistic scene, rung D_melroformer, detector trained on rung A)

Level 1: does it sound doubled (ADT + real doubles) vs not (single + chorus). Level 2, on truly doubled windows: 2+ recorded takes vs 1 take + plugin. Numbers are shares of windows; for single / chorus (Level 1) and ADT (Level 2) lower is better, for the doubles higher is better. 'macro' = mean correct rate over the main conditions (single, chorus, adt, adt_pair, real_unison; octave/unclear are too small), so it does not depend on how much of each condition the data has. Tape-style ADT is never trained on. Borderline (intense chorus, quiet doubles) is never trained on.

## Headline: leave-one-song-out, Level 1 = share predicted 'sounds doubled'

| features | macro | single | chorus | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape | chorus_borderline | quiet_adt | quiet_real | silence_fa |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wavlm | 0.75 | 0.21 | 0.69 | 0.88 | 0.90 | 0.90 | 0.88 | 0.15 | 0.83 | 0.82 | 0.60 | 0.60 | 0.40 |
| hand_mono | 0.64 | 0.54 | 0.70 | 0.80 | 0.80 | 0.84 | 0.76 | 0.58 | 0.79 | 0.81 | 0.66 | 0.60 | 0.38 |
| wavlm_stereo | 0.76 | 0.25 | 0.69 | 0.91 | 0.90 | 0.93 | 0.89 | 0.35 | 0.86 | 0.82 | 0.66 | 0.65 | 0.42 |

## Leave-one-song-out, Level 2 = share predicted '2+ takes' (on truly doubled windows)

| features | macro | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape |
|---|---|---|---|---|---|---|---|
| wavlm | 0.67 | 0.33 | 0.18 | 0.52 | 0.63 | 0.85 | 0.34 |
| hand_mono | 0.44 | 0.80 | 0.80 | 0.91 | 0.85 | 1.00 | 0.71 |
| wavlm_stereo | 0.68 | 0.31 | 0.16 | 0.51 | 0.63 | 0.85 | 0.31 |

Per-song spread (mean and sd over held-out songs, Level 1):

| features | single_mean | single_std | chorus_mean | chorus_std | real_unison_mean | real_unison_std | adt_mean | adt_std |
|---|---|---|---|---|---|---|---|---|
| hand_mono | 0.56 | 0.13 | 0.72 | 0.14 | 0.87 | 0.10 | 0.80 | 0.10 |
| wavlm | 0.22 | 0.16 | 0.72 | 0.12 | 0.92 | 0.09 | 0.88 | 0.08 |
| wavlm_stereo | 0.26 | 0.17 | 0.71 | 0.11 | 0.94 | 0.07 | 0.91 | 0.07 |

## Test split (4 songs), Level 1

| features | macro | single | chorus | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape | chorus_borderline | quiet_adt | quiet_real | silence_fa |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cosacorr | 0.63 | 0.61 | 0.76 | 0.82 | 0.82 | 0.88 | 0.57 | 0.60 | 0.78 | 0.82 | 0.77 | 0.74 | 0.30 |
| hand_mono | 0.63 | 0.81 | 0.87 | 0.94 | 0.91 | 0.98 | 1.00 | 1.00 | 0.93 | 0.86 | 0.90 | 0.97 | 0.46 |
| hand_stereo | 0.61 | 0.97 | 0.98 | 0.99 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 0.98 | 1.00 | 0.64 |
| wavlm | 0.76 | 0.24 | 0.85 | 0.95 | 0.98 | 0.97 | 0.87 | 0.00 | 0.87 | 0.89 | 0.74 | 0.61 | 0.52 |
| wavlm_echo | 0.76 | 0.22 | 0.84 | 0.94 | 0.98 | 0.97 | 0.87 | 0.00 | 0.87 | 0.88 | 0.72 | 0.63 | 0.50 |
| wavlm_stereo | 0.76 | 0.28 | 0.86 | 0.96 | 0.99 | 0.98 | 0.87 | 0.00 | 0.91 | 0.91 | 0.79 | 0.67 | 0.54 |

## Test split, Level 2

| features | macro | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape |
|---|---|---|---|---|---|---|---|
| cosacorr | 0.42 | 0.79 | 0.80 | 0.87 | 0.83 | 1.00 | 0.74 |
| hand_mono | 0.39 | 0.91 | 0.90 | 0.97 | 0.70 | 1.00 | 0.84 |
| hand_stereo | 0.50 | 0.79 | 0.66 | 0.94 | 0.70 | 1.00 | 0.70 |
| wavlm | 0.70 | 0.39 | 0.18 | 0.67 | 1.00 | 1.00 | 0.51 |
| wavlm_echo | 0.70 | 0.41 | 0.20 | 0.71 | 1.00 | 1.00 | 0.48 |
| wavlm_stereo | 0.72 | 0.36 | 0.14 | 0.66 | 1.00 | 1.00 | 0.46 |

## Val vs test macro

| features | split | macro | level |
|---|---|---|---|
| cosacorr | val | 0.61 | L1 |
| cosacorr | test | 0.63 | L1 |
| hand_mono | val | 0.64 | L1 |
| hand_mono | test | 0.63 | L1 |
| hand_stereo | val | 0.61 | L1 |
| hand_stereo | test | 0.61 | L1 |
| wavlm | val | 0.74 | L1 |
| wavlm | test | 0.76 | L1 |
| wavlm_echo | val | 0.74 | L1 |
| wavlm_echo | test | 0.76 | L1 |
| wavlm_stereo | val | 0.74 | L1 |
| wavlm_stereo | test | 0.76 | L1 |
| cosacorr | val | 0.58 | L2 |
| cosacorr | test | 0.42 | L2 |
| hand_mono | val | 0.36 | L2 |
| hand_mono | test | 0.39 | L2 |
| hand_stereo | val | 0.46 | L2 |
| hand_stereo | test | 0.50 | L2 |
| wavlm | val | 0.66 | L2 |
| wavlm | test | 0.70 | L2 |
| wavlm_echo | val | 0.66 | L2 |
| wavlm_echo | test | 0.70 | L2 |
| wavlm_stereo | val | 0.66 | L2 |
| wavlm_stereo | test | 0.72 | L2 |

## Cascade, test, hand_mono (rows = truth, row-normalised)

| truth | 1 take + plugin | 2+ takes | not doubled |
|---|---|---|---|
| 1 take + plugin | 0.08 | 0.86 | 0.06 |
| 2+ takes | 0.03 | 0.95 | 0.02 |
| not doubled | 0.04 | 0.78 | 0.17 |

## Cascade, test, wavlm (rows = truth, row-normalised)

| truth | 1 take + plugin | 2+ takes | not doubled |
|---|---|---|---|
| 1 take + plugin | 0.63 | 0.33 | 0.05 |
| 2+ takes | 0.30 | 0.66 | 0.04 |
| not doubled | 0.18 | 0.21 | 0.61 |

## Cascade, test, wavlm_stereo (rows = truth, row-normalised)

| truth | 1 take + plugin | 2+ takes | not doubled |
|---|---|---|---|
| 1 take + plugin | 0.67 | 0.30 | 0.04 |
| 2+ takes | 0.32 | 0.65 | 0.04 |
| not doubled | 0.21 | 0.21 | 0.58 |

## Level 1 by stereo pan mode (test, share predicted 'sounds doubled')

| pan_mode | group | cosacorr | hand_mono | hand_stereo | wavlm | wavlm_echo | wavlm_stereo |
|---|---|---|---|---|---|---|---|
| center | single | 0.60 | 0.81 | 0.97 | 0.23 | 0.21 | 0.27 |
| main_center | adt | 0.75 | 0.96 | 1.00 | 0.91 | 0.91 | 0.92 |
| main_center | adt_tape | 0.60 | 0.83 | 0.99 | 0.73 | 0.69 | 0.78 |
| main_center | quiet_adt | 0.79 | 0.88 | 0.97 | 0.69 | 0.65 | 0.73 |
| main_center | quiet_real | 0.79 | 1.00 | 1.00 | 0.47 | 0.47 | 0.53 |
| main_center | real_unison | 0.84 | 0.95 | 1.00 | 0.97 | 0.97 | 0.98 |
| main_center | single | 0.54 | 0.69 | 0.97 | 0.16 | 0.13 | 0.19 |
| pair | adt_pair | 0.82 | 0.91 | 0.99 | 0.98 | 0.98 | 0.99 |
| pair | quiet_adt | 0.69 | 0.97 | 1.00 | 0.81 | 0.82 | 0.85 |
| pair | single | 0.60 | 0.80 | 0.97 | 0.31 | 0.31 | 0.33 |
| split_backing | adt | 0.73 | 0.85 | 1.00 | 0.98 | 0.98 | 0.98 |
| split_backing | adt_tape | 0.88 | 0.99 | 1.00 | 0.98 | 0.97 | 0.98 |
| split_backing | real_octave | 0.42 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| split_backing | real_unison | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 0.96 |
| split_backing | single | 0.55 | 0.80 | 0.98 | 0.38 | 0.38 | 0.41 |
| stacked | adt | 0.86 | 0.96 | 0.99 | 0.95 | 0.94 | 0.97 |
| stacked | adt_tape | 0.81 | 0.94 | 1.00 | 0.89 | 0.90 | 0.93 |
| stacked | chorus | 0.76 | 0.91 | 0.97 | 0.91 | 0.91 | 0.94 |
| stacked | chorus_borderline | 0.72 | 0.87 | 1.00 | 0.97 | 0.97 | 0.98 |
| stacked | quiet_adt | 0.78 | 0.89 | 0.98 | 0.74 | 0.72 | 0.80 |
| stacked | quiet_real | 0.74 | 0.97 | 1.00 | 0.63 | 0.65 | 0.69 |
| stacked | real_octave | 0.73 | 1.00 | 1.00 | 0.73 | 0.73 | 0.73 |
| stacked | real_unclear | 0.60 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 |
| stacked | real_unison | 0.88 | 0.99 | 1.00 | 0.97 | 0.97 | 0.98 |
| stacked | single | 0.66 | 0.83 | 0.98 | 0.29 | 0.27 | 0.33 |
| wide | chorus | 0.75 | 0.85 | 0.98 | 0.82 | 0.80 | 0.82 |
| wide | chorus_borderline | 0.86 | 0.86 | 0.99 | 0.86 | 0.84 | 0.87 |
| wide | single | 0.56 | 0.82 | 0.97 | 0.21 | 0.19 | 0.24 |

## Level 1 detection vs layer level (test; -18..-12 dB is the borderline quiet band)

| level_bin | group | cosacorr | hand_mono | hand_stereo | wavlm | wavlm_echo | wavlm_stereo |
|---|---|---|---|---|---|---|---|
| [-18.0, -15.0) | adt | 0.81 | 0.91 | 1.00 | 0.69 | 0.66 | 0.74 |
| [-18.0, -15.0) | real | 0.59 | 0.99 | 1.00 | 0.28 | 0.29 | 0.32 |
| [-15.0, -12.0) | adt | 0.71 | 0.88 | 0.96 | 0.82 | 0.82 | 0.87 |
| [-15.0, -12.0) | real | 0.89 | 0.96 | 1.00 | 0.91 | 0.94 | 1.00 |
| [-12.0, -9.0) | adt | 0.66 | 0.95 | 1.00 | 0.82 | 0.82 | 0.85 |
| [-12.0, -9.0) | real | 0.65 | 0.99 | 1.00 | 0.90 | 0.90 | 0.90 |
| [-9.0, -6.0) | adt | 0.87 | 0.95 | 1.00 | 0.98 | 0.96 | 0.99 |
| [-9.0, -6.0) | real | 0.91 | 0.98 | 1.00 | 0.97 | 0.97 | 0.98 |
| [-6.0, -3.0) | adt | 0.87 | 0.93 | 0.96 | 1.00 | 1.00 | 1.00 |
| [-6.0, -3.0) | real | 0.89 | 0.97 | 1.00 | 0.98 | 0.98 | 0.99 |
| [-3.0, 1.5) | adt | 0.83 | 0.93 | 1.00 | 0.99 | 0.98 | 0.99 |
| [-3.0, 1.5) | real | 0.95 | 0.99 | 1.00 | 0.98 | 0.98 | 0.98 |

## Single false alarms vs the take's leakage (test; leak = level while silent vs singing)

| leak_bin | mean | size | features |
|---|---|---|---|
| (-100, -40] | 0.84 | 657 | cosacorr |
| (-40, -30] | 0.68 | 3802 | cosacorr |
| (-30, -25] | 0.38 | 2018 | cosacorr |
| (-25, -20] | 0.62 | 1990 | cosacorr |
| (-20, 0] | 0.59 | 553 | cosacorr |
| (-100, -40] | 0.79 | 657 | hand_mono |
| (-40, -30] | 0.78 | 3802 | hand_mono |
| (-30, -25] | 0.76 | 2018 | hand_mono |
| (-25, -20] | 0.90 | 1990 | hand_mono |
| (-20, 0] | 0.96 | 553 | hand_mono |
| (-100, -40] | 0.98 | 657 | hand_stereo |
| (-40, -30] | 0.98 | 3802 | hand_stereo |
| (-30, -25] | 0.94 | 2018 | hand_stereo |
| (-25, -20] | 0.99 | 1990 | hand_stereo |
| (-20, 0] | 1.00 | 553 | hand_stereo |
| (-100, -40] | 0.27 | 657 | wavlm |
| (-40, -30] | 0.25 | 3802 | wavlm |
| (-30, -25] | 0.30 | 2018 | wavlm |
| (-25, -20] | 0.17 | 1990 | wavlm |
| (-20, 0] | 0.14 | 553 | wavlm |
| (-100, -40] | 0.25 | 657 | wavlm_echo |
| (-40, -30] | 0.23 | 3802 | wavlm_echo |
| (-30, -25] | 0.28 | 2018 | wavlm_echo |
| (-25, -20] | 0.15 | 1990 | wavlm_echo |
| (-20, 0] | 0.13 | 553 | wavlm_echo |
| (-100, -40] | 0.32 | 657 | wavlm_stereo |
| (-40, -30] | 0.30 | 3802 | wavlm_stereo |
| (-30, -25] | 0.34 | 2018 | wavlm_stereo |
| (-25, -20] | 0.20 | 1990 | wavlm_stereo |
| (-20, 0] | 0.15 | 553 | wavlm_stereo |

## Selected settings

| features | C_L1 | C_L2 | val_macro_L1 | val_macro_L2 |
|---|---|---|---|---|
| cosacorr | 1.000 | 1.000 | 0.570 | 0.609 |
| hand_mono | 1.000 | 0.001 | 0.607 | 0.524 |
| hand_stereo | 0.001 | 1.000 | 0.649 | 0.653 |
| wavlm | 0.001 | 0.100 | 0.778 | 0.717 |
| wavlm_echo | 0.001 | 0.100 | 0.777 | 0.720 |
| wavlm_stereo | 0.001 | 0.100 | 0.782 | 0.705 |
