# Baselines with hierarchical labels (realistic scene, rung B, detector trained on rung A)

Level 1: does it sound doubled (ADT + real doubles) vs not (single + chorus). Level 2, on truly doubled windows: 2+ recorded takes vs 1 take + plugin. Numbers are shares of windows; for single / chorus (Level 1) and ADT (Level 2) lower is better, for the doubles higher is better. 'macro' = mean correct rate over the main conditions (single, chorus, adt, adt_pair, real_unison; octave/unclear are too small), so it does not depend on how much of each condition the data has. Tape-style ADT is never trained on. Borderline (intense chorus, quiet doubles) is never trained on.

## Headline: leave-one-song-out, Level 1 = share predicted 'sounds doubled'

| features | macro | single | chorus | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape | chorus_borderline | quiet_adt | quiet_real | silence_fa |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wavlm | 0.75 | 0.28 | 0.76 | 0.92 | 0.95 | 0.94 | 0.91 | 0.38 | 0.87 | 0.85 | 0.69 | 0.62 | 0.57 |
| hand_mono | 0.64 | 0.72 | 0.82 | 0.91 | 0.88 | 0.93 | 0.82 | 0.79 | 0.91 | 0.90 | 0.83 | 0.82 | 0.63 |
| wavlm_stereo | 0.76 | 0.30 | 0.74 | 0.94 | 0.95 | 0.95 | 0.90 | 0.52 | 0.89 | 0.82 | 0.72 | 0.66 | 0.59 |

## Leave-one-song-out, Level 2 = share predicted '2+ takes' (on truly doubled windows)

| features | macro | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape |
|---|---|---|---|---|---|---|---|
| wavlm | 0.64 | 0.38 | 0.25 | 0.55 | 0.61 | 0.85 | 0.39 |
| hand_mono | 0.52 | 0.64 | 0.61 | 0.81 | 0.84 | 1.00 | 0.58 |
| wavlm_stereo | 0.67 | 0.32 | 0.18 | 0.51 | 0.61 | 0.77 | 0.30 |

Per-song spread (mean and sd over held-out songs, Level 1):

| features | single_mean | single_std | chorus_mean | chorus_std | real_unison_mean | real_unison_std | adt_mean | adt_std |
|---|---|---|---|---|---|---|---|---|
| hand_mono | 0.72 | 0.14 | 0.82 | 0.15 | 0.92 | 0.10 | 0.92 | 0.07 |
| wavlm | 0.29 | 0.16 | 0.79 | 0.09 | 0.95 | 0.06 | 0.92 | 0.07 |
| wavlm_stereo | 0.31 | 0.15 | 0.76 | 0.09 | 0.96 | 0.05 | 0.93 | 0.07 |

## Test split (4 songs), Level 1

| features | macro | single | chorus | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape | chorus_borderline | quiet_adt | quiet_real | silence_fa |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cosacorr | 0.63 | 0.67 | 0.80 | 0.85 | 0.86 | 0.92 | 0.74 | 1.00 | 0.83 | 0.86 | 0.80 | 0.79 | 0.51 |
| hand_mono | 0.63 | 0.83 | 0.87 | 0.95 | 0.94 | 0.98 | 1.00 | 1.00 | 0.92 | 0.91 | 0.91 | 0.96 | 0.64 |
| hand_stereo | 0.61 | 0.97 | 0.98 | 0.99 | 0.99 | 1.00 | 1.00 | 1.00 | 0.99 | 0.99 | 0.98 | 1.00 | 0.85 |
| wavlm | 0.75 | 0.28 | 0.87 | 0.96 | 0.98 | 0.97 | 1.00 | 0.00 | 0.91 | 0.90 | 0.78 | 0.66 | 0.74 |
| wavlm_echo | 0.75 | 0.28 | 0.86 | 0.96 | 0.98 | 0.97 | 1.00 | 0.00 | 0.91 | 0.90 | 0.79 | 0.67 | 0.74 |
| wavlm_stereo | 0.75 | 0.32 | 0.87 | 0.97 | 0.98 | 0.98 | 1.00 | 0.00 | 0.93 | 0.91 | 0.81 | 0.67 | 0.77 |

## Test split, Level 2

| features | macro | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape |
|---|---|---|---|---|---|---|---|
| cosacorr | 0.42 | 0.82 | 0.81 | 0.89 | 0.83 | 0.90 | 0.78 |
| hand_mono | 0.44 | 0.83 | 0.82 | 0.97 | 1.00 | 1.00 | 0.71 |
| hand_stereo | 0.58 | 0.53 | 0.53 | 0.82 | 0.83 | 1.00 | 0.43 |
| wavlm | 0.64 | 0.52 | 0.33 | 0.77 | 1.00 | 1.00 | 0.65 |
| wavlm_echo | 0.65 | 0.50 | 0.32 | 0.78 | 1.00 | 1.00 | 0.58 |
| wavlm_stereo | 0.66 | 0.47 | 0.27 | 0.74 | 1.00 | 1.00 | 0.59 |

## Val vs test macro

| features | split | macro | level |
|---|---|---|---|
| cosacorr | val | 0.62 | L1 |
| cosacorr | test | 0.63 | L1 |
| hand_mono | val | 0.63 | L1 |
| hand_mono | test | 0.63 | L1 |
| hand_stereo | val | 0.61 | L1 |
| hand_stereo | test | 0.61 | L1 |
| wavlm | val | 0.73 | L1 |
| wavlm | test | 0.75 | L1 |
| wavlm_echo | val | 0.74 | L1 |
| wavlm_echo | test | 0.75 | L1 |
| wavlm_stereo | val | 0.73 | L1 |
| wavlm_stereo | test | 0.75 | L1 |
| cosacorr | val | 0.54 | L2 |
| cosacorr | test | 0.42 | L2 |
| hand_mono | val | 0.40 | L2 |
| hand_mono | test | 0.44 | L2 |
| hand_stereo | val | 0.55 | L2 |
| hand_stereo | test | 0.58 | L2 |
| wavlm | val | 0.64 | L2 |
| wavlm | test | 0.64 | L2 |
| wavlm_echo | val | 0.66 | L2 |
| wavlm_echo | test | 0.65 | L2 |
| wavlm_stereo | val | 0.65 | L2 |
| wavlm_stereo | test | 0.66 | L2 |

## Cascade, test, hand_mono (rows = truth, row-normalised)

| truth | 1 take + plugin | 2+ takes | not doubled |
|---|---|---|---|
| 1 take + plugin | 0.15 | 0.80 | 0.05 |
| 2+ takes | 0.02 | 0.96 | 0.02 |
| not doubled | 0.08 | 0.77 | 0.16 |

## Cascade, test, wavlm (rows = truth, row-normalised)

| truth | 1 take + plugin | 2+ takes | not doubled |
|---|---|---|---|
| 1 take + plugin | 0.50 | 0.46 | 0.04 |
| 2+ takes | 0.21 | 0.75 | 0.04 |
| not doubled | 0.13 | 0.30 | 0.58 |

## Cascade, test, wavlm_stereo (rows = truth, row-normalised)

| truth | 1 take + plugin | 2+ takes | not doubled |
|---|---|---|---|
| 1 take + plugin | 0.56 | 0.41 | 0.03 |
| 2+ takes | 0.24 | 0.73 | 0.03 |
| not doubled | 0.15 | 0.31 | 0.55 |

## Level 1 by stereo pan mode (test, share predicted 'sounds doubled')

| pan_mode | group | cosacorr | hand_mono | hand_stereo | wavlm | wavlm_echo | wavlm_stereo |
|---|---|---|---|---|---|---|---|
| center | single | 0.66 | 0.84 | 0.97 | 0.26 | 0.26 | 0.30 |
| main_center | adt | 0.78 | 0.97 | 1.00 | 0.94 | 0.94 | 0.96 |
| main_center | adt_tape | 0.69 | 0.83 | 0.97 | 0.75 | 0.74 | 0.79 |
| main_center | quiet_adt | 0.80 | 0.93 | 0.99 | 0.72 | 0.75 | 0.78 |
| main_center | quiet_real | 0.95 | 1.00 | 1.00 | 0.53 | 0.53 | 0.53 |
| main_center | real_unison | 0.87 | 0.99 | 1.00 | 0.98 | 0.98 | 0.98 |
| main_center | single | 0.60 | 0.80 | 0.95 | 0.24 | 0.23 | 0.28 |
| pair | adt_pair | 0.86 | 0.94 | 0.99 | 0.98 | 0.98 | 0.98 |
| pair | quiet_adt | 0.76 | 0.93 | 0.98 | 0.85 | 0.86 | 0.90 |
| pair | single | 0.62 | 0.82 | 0.95 | 0.34 | 0.33 | 0.39 |
| split_backing | adt | 0.81 | 0.92 | 1.00 | 0.97 | 0.97 | 0.97 |
| split_backing | adt_tape | 0.96 | 0.99 | 1.00 | 0.98 | 0.97 | 0.98 |
| split_backing | real_octave | 0.50 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| split_backing | real_unison | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| split_backing | single | 0.66 | 0.84 | 0.98 | 0.43 | 0.43 | 0.45 |
| stacked | adt | 0.89 | 0.95 | 0.99 | 0.96 | 0.96 | 0.97 |
| stacked | adt_tape | 0.83 | 0.92 | 0.99 | 0.96 | 0.96 | 0.97 |
| stacked | chorus | 0.81 | 0.89 | 0.97 | 0.93 | 0.93 | 0.95 |
| stacked | chorus_borderline | 0.80 | 0.93 | 1.00 | 0.96 | 0.96 | 0.98 |
| stacked | quiet_adt | 0.81 | 0.90 | 0.98 | 0.79 | 0.79 | 0.81 |
| stacked | quiet_real | 0.77 | 0.96 | 1.00 | 0.68 | 0.69 | 0.69 |
| stacked | real_octave | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| stacked | real_unclear | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 |
| stacked | real_unison | 0.93 | 0.98 | 1.00 | 0.97 | 0.97 | 0.97 |
| stacked | single | 0.73 | 0.84 | 0.98 | 0.34 | 0.34 | 0.38 |
| wide | chorus | 0.80 | 0.86 | 0.98 | 0.84 | 0.83 | 0.83 |
| wide | chorus_borderline | 0.89 | 0.89 | 0.99 | 0.88 | 0.88 | 0.88 |
| wide | single | 0.61 | 0.83 | 0.98 | 0.26 | 0.26 | 0.29 |

## Level 1 detection vs layer level (test; -18..-12 dB is the borderline quiet band)

| level_bin | group | cosacorr | hand_mono | hand_stereo | wavlm | wavlm_echo | wavlm_stereo |
|---|---|---|---|---|---|---|---|
| [-18.0, -15.0) | adt | 0.85 | 0.92 | 0.99 | 0.74 | 0.74 | 0.76 |
| [-18.0, -15.0) | real | 0.61 | 0.95 | 1.00 | 0.29 | 0.31 | 0.32 |
| [-15.0, -12.0) | adt | 0.74 | 0.90 | 0.97 | 0.84 | 0.86 | 0.89 |
| [-15.0, -12.0) | real | 0.95 | 0.98 | 1.00 | 1.00 | 1.00 | 1.00 |
| [-12.0, -9.0) | adt | 0.76 | 0.91 | 0.98 | 0.87 | 0.87 | 0.90 |
| [-12.0, -9.0) | real | 0.69 | 0.96 | 1.00 | 0.88 | 0.88 | 0.89 |
| [-9.0, -6.0) | adt | 0.88 | 0.98 | 1.00 | 0.97 | 0.97 | 0.98 |
| [-9.0, -6.0) | real | 0.92 | 1.00 | 1.00 | 0.97 | 0.97 | 0.98 |
| [-6.0, -3.0) | adt | 0.91 | 0.95 | 0.99 | 0.99 | 0.99 | 0.99 |
| [-6.0, -3.0) | real | 0.96 | 0.97 | 1.00 | 0.98 | 0.98 | 0.98 |
| [-3.0, 1.5) | adt | 0.86 | 0.95 | 1.00 | 0.99 | 0.99 | 0.99 |
| [-3.0, 1.5) | real | 0.96 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 |

## Single false alarms vs the take's leakage (test; leak = level while silent vs singing)

| leak_bin | mean | size | features |
|---|---|---|---|
| (-100, -40] | 0.86 | 657 | cosacorr |
| (-40, -30] | 0.74 | 3802 | cosacorr |
| (-30, -25] | 0.46 | 2018 | cosacorr |
| (-25, -20] | 0.68 | 1990 | cosacorr |
| (-20, 0] | 0.66 | 553 | cosacorr |
| (-100, -40] | 0.89 | 657 | hand_mono |
| (-40, -30] | 0.82 | 3802 | hand_mono |
| (-30, -25] | 0.75 | 2018 | hand_mono |
| (-25, -20] | 0.92 | 1990 | hand_mono |
| (-20, 0] | 0.92 | 553 | hand_mono |
| (-100, -40] | 0.98 | 657 | hand_stereo |
| (-40, -30] | 0.98 | 3802 | hand_stereo |
| (-30, -25] | 0.93 | 2018 | hand_stereo |
| (-25, -20] | 0.99 | 1990 | hand_stereo |
| (-20, 0] | 1.00 | 553 | hand_stereo |
| (-100, -40] | 0.34 | 657 | wavlm |
| (-40, -30] | 0.33 | 3802 | wavlm |
| (-30, -25] | 0.30 | 2018 | wavlm |
| (-25, -20] | 0.19 | 1990 | wavlm |
| (-20, 0] | 0.15 | 553 | wavlm |
| (-100, -40] | 0.33 | 657 | wavlm_echo |
| (-40, -30] | 0.32 | 3802 | wavlm_echo |
| (-30, -25] | 0.30 | 2018 | wavlm_echo |
| (-25, -20] | 0.20 | 1990 | wavlm_echo |
| (-20, 0] | 0.15 | 553 | wavlm_echo |
| (-100, -40] | 0.39 | 657 | wavlm_stereo |
| (-40, -30] | 0.37 | 3802 | wavlm_stereo |
| (-30, -25] | 0.34 | 2018 | wavlm_stereo |
| (-25, -20] | 0.24 | 1990 | wavlm_stereo |
| (-20, 0] | 0.17 | 553 | wavlm_stereo |

## Selected settings

| features | C_L1 | C_L2 | val_macro_L1 | val_macro_L2 |
|---|---|---|---|---|
| cosacorr | 1.000 | 1.000 | 0.570 | 0.609 |
| hand_mono | 1.000 | 0.001 | 0.607 | 0.524 |
| hand_stereo | 0.001 | 1.000 | 0.649 | 0.653 |
| wavlm | 0.001 | 0.100 | 0.778 | 0.717 |
| wavlm_echo | 0.001 | 0.100 | 0.777 | 0.720 |
| wavlm_stereo | 0.001 | 0.100 | 0.782 | 0.705 |
