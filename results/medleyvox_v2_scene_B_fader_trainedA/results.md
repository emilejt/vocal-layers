# Baselines with hierarchical labels (realistic scene, rung B_fader, detector trained on rung A)

Level 1: does it sound doubled (ADT + real doubles) vs not (single + chorus). Level 2, on truly doubled windows: 2+ recorded takes vs 1 take + plugin. Numbers are shares of windows; for single / chorus (Level 1) and ADT (Level 2) lower is better, for the doubles higher is better. 'macro' = mean correct rate over the main conditions (single, chorus, adt, adt_pair, real_unison; octave/unclear are too small), so it does not depend on how much of each condition the data has. Tape-style ADT is never trained on. Borderline (intense chorus, quiet doubles) is never trained on.

## Headline: leave-one-song-out, Level 1 = share predicted 'sounds doubled'

| features | macro | single | chorus | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape | chorus_borderline | quiet_adt | quiet_real | silence_fa |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wavlm | 0.74 | 0.27 | 0.67 | 0.87 | 0.93 | 0.87 | 0.82 | 0.37 | 0.82 | 0.81 | 0.48 | 0.39 | 0.55 |
| hand_mono | 0.63 | 0.72 | 0.79 | 0.89 | 0.86 | 0.90 | 0.79 | 0.79 | 0.89 | 0.88 | 0.77 | 0.70 | 0.63 |
| wavlm_stereo | 0.75 | 0.30 | 0.67 | 0.89 | 0.93 | 0.89 | 0.85 | 0.50 | 0.84 | 0.79 | 0.52 | 0.40 | 0.57 |

## Leave-one-song-out, Level 2 = share predicted '2+ takes' (on truly doubled windows)

| features | macro | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape |
|---|---|---|---|---|---|---|---|
| wavlm | 0.62 | 0.41 | 0.29 | 0.57 | 0.62 | 0.87 | 0.39 |
| hand_mono | 0.50 | 0.67 | 0.62 | 0.79 | 0.76 | 1.00 | 0.59 |
| wavlm_stereo | 0.66 | 0.33 | 0.22 | 0.52 | 0.62 | 0.75 | 0.30 |

Per-song spread (mean and sd over held-out songs, Level 1):

| features | single_mean | single_std | chorus_mean | chorus_std | real_unison_mean | real_unison_std | adt_mean | adt_std |
|---|---|---|---|---|---|---|---|---|
| hand_mono | 0.72 | 0.14 | 0.80 | 0.16 | 0.89 | 0.09 | 0.89 | 0.08 |
| wavlm | 0.28 | 0.15 | 0.71 | 0.10 | 0.91 | 0.09 | 0.87 | 0.10 |
| wavlm_stereo | 0.31 | 0.15 | 0.69 | 0.10 | 0.92 | 0.08 | 0.89 | 0.08 |

## Test split (4 songs), Level 1

| features | macro | single | chorus | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape | chorus_borderline | quiet_adt | quiet_real | silence_fa |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cosacorr | 0.62 | 0.67 | 0.78 | 0.83 | 0.83 | 0.89 | 0.52 | 1.00 | 0.82 | 0.84 | 0.73 | 0.76 | 0.51 |
| hand_mono | 0.63 | 0.83 | 0.86 | 0.94 | 0.92 | 0.98 | 0.87 | 1.00 | 0.91 | 0.90 | 0.89 | 0.97 | 0.63 |
| hand_stereo | 0.61 | 0.97 | 0.97 | 0.99 | 0.99 | 1.00 | 1.00 | 1.00 | 0.99 | 0.99 | 0.98 | 1.00 | 0.84 |
| wavlm | 0.75 | 0.28 | 0.79 | 0.93 | 0.96 | 0.95 | 0.83 | 0.00 | 0.87 | 0.87 | 0.50 | 0.46 | 0.72 |
| wavlm_echo | 0.75 | 0.28 | 0.79 | 0.93 | 0.95 | 0.95 | 0.87 | 0.00 | 0.86 | 0.87 | 0.51 | 0.46 | 0.72 |
| wavlm_stereo | 0.75 | 0.32 | 0.80 | 0.95 | 0.96 | 0.96 | 0.91 | 0.00 | 0.88 | 0.88 | 0.54 | 0.47 | 0.75 |

## Test split, Level 2

| features | macro | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape |
|---|---|---|---|---|---|---|---|
| cosacorr | 0.43 | 0.81 | 0.77 | 0.87 | 0.87 | 1.00 | 0.77 |
| hand_mono | 0.43 | 0.85 | 0.82 | 0.96 | 0.83 | 1.00 | 0.71 |
| hand_stereo | 0.56 | 0.54 | 0.56 | 0.78 | 0.52 | 1.00 | 0.44 |
| wavlm | 0.59 | 0.56 | 0.43 | 0.78 | 1.00 | 1.00 | 0.62 |
| wavlm_echo | 0.61 | 0.54 | 0.41 | 0.79 | 1.00 | 1.00 | 0.57 |
| wavlm_stereo | 0.63 | 0.51 | 0.36 | 0.75 | 1.00 | 1.00 | 0.58 |

## Val vs test macro

| features | split | macro | level |
|---|---|---|---|
| cosacorr | val | 0.60 | L1 |
| cosacorr | test | 0.62 | L1 |
| hand_mono | val | 0.63 | L1 |
| hand_mono | test | 0.63 | L1 |
| hand_stereo | val | 0.61 | L1 |
| hand_stereo | test | 0.61 | L1 |
| wavlm | val | 0.73 | L1 |
| wavlm | test | 0.75 | L1 |
| wavlm_echo | val | 0.73 | L1 |
| wavlm_echo | test | 0.75 | L1 |
| wavlm_stereo | val | 0.73 | L1 |
| wavlm_stereo | test | 0.75 | L1 |
| cosacorr | val | 0.54 | L2 |
| cosacorr | test | 0.43 | L2 |
| hand_mono | val | 0.40 | L2 |
| hand_mono | test | 0.43 | L2 |
| hand_stereo | val | 0.52 | L2 |
| hand_stereo | test | 0.56 | L2 |
| wavlm | val | 0.63 | L2 |
| wavlm | test | 0.59 | L2 |
| wavlm_echo | val | 0.65 | L2 |
| wavlm_echo | test | 0.61 | L2 |
| wavlm_stereo | val | 0.64 | L2 |
| wavlm_stereo | test | 0.63 | L2 |

## Cascade, test, hand_mono (rows = truth, row-normalised)

| truth | 1 take + plugin | 2+ takes | not doubled |
|---|---|---|---|
| 1 take + plugin | 0.13 | 0.81 | 0.06 |
| 2+ takes | 0.04 | 0.94 | 0.02 |
| not doubled | 0.08 | 0.76 | 0.16 |

## Cascade, test, wavlm (rows = truth, row-normalised)

| truth | 1 take + plugin | 2+ takes | not doubled |
|---|---|---|---|
| 1 take + plugin | 0.45 | 0.49 | 0.06 |
| 2+ takes | 0.21 | 0.73 | 0.06 |
| not doubled | 0.11 | 0.30 | 0.60 |

## Cascade, test, wavlm_stereo (rows = truth, row-normalised)

| truth | 1 take + plugin | 2+ takes | not doubled |
|---|---|---|---|
| 1 take + plugin | 0.51 | 0.44 | 0.05 |
| 2+ takes | 0.23 | 0.72 | 0.05 |
| not doubled | 0.12 | 0.31 | 0.56 |

## Level 1 by stereo pan mode (test, share predicted 'sounds doubled')

| pan_mode | group | cosacorr | hand_mono | hand_stereo | wavlm | wavlm_echo | wavlm_stereo |
|---|---|---|---|---|---|---|---|
| center | single | 0.66 | 0.84 | 0.97 | 0.26 | 0.26 | 0.30 |
| main_center | adt | 0.75 | 0.95 | 0.99 | 0.92 | 0.92 | 0.95 |
| main_center | adt_tape | 0.66 | 0.80 | 0.97 | 0.64 | 0.61 | 0.66 |
| main_center | quiet_adt | 0.83 | 0.86 | 0.99 | 0.55 | 0.57 | 0.58 |
| main_center | quiet_real | 0.95 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 |
| main_center | real_unison | 0.82 | 0.99 | 1.00 | 0.94 | 0.95 | 0.96 |
| main_center | single | 0.60 | 0.80 | 0.95 | 0.21 | 0.21 | 0.27 |
| pair | adt_pair | 0.83 | 0.92 | 0.99 | 0.96 | 0.95 | 0.96 |
| pair | quiet_adt | 0.63 | 0.91 | 0.98 | 0.72 | 0.72 | 0.75 |
| pair | single | 0.62 | 0.83 | 0.95 | 0.34 | 0.34 | 0.38 |
| split_backing | adt | 0.83 | 0.91 | 1.00 | 1.00 | 1.00 | 1.00 |
| split_backing | adt_tape | 0.97 | 0.99 | 1.00 | 0.99 | 0.98 | 0.99 |
| split_backing | real_octave | 0.42 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| split_backing | real_unison | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.97 |
| split_backing | single | 0.67 | 0.84 | 0.99 | 0.43 | 0.43 | 0.45 |
| stacked | adt | 0.85 | 0.95 | 0.99 | 0.92 | 0.92 | 0.94 |
| stacked | adt_tape | 0.82 | 0.92 | 0.99 | 0.92 | 0.92 | 0.94 |
| stacked | chorus | 0.81 | 0.88 | 0.97 | 0.90 | 0.90 | 0.92 |
| stacked | chorus_borderline | 0.79 | 0.93 | 1.00 | 0.96 | 0.95 | 0.96 |
| stacked | quiet_adt | 0.73 | 0.89 | 0.98 | 0.44 | 0.45 | 0.49 |
| stacked | quiet_real | 0.73 | 0.96 | 1.00 | 0.52 | 0.52 | 0.53 |
| stacked | real_octave | 0.64 | 0.73 | 1.00 | 0.64 | 0.73 | 0.82 |
| stacked | real_unclear | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 |
| stacked | real_unison | 0.90 | 0.98 | 1.00 | 0.95 | 0.94 | 0.95 |
| stacked | single | 0.73 | 0.84 | 0.98 | 0.34 | 0.34 | 0.38 |
| wide | chorus | 0.76 | 0.84 | 0.97 | 0.74 | 0.73 | 0.74 |
| wide | chorus_borderline | 0.86 | 0.89 | 0.99 | 0.84 | 0.84 | 0.84 |
| wide | single | 0.61 | 0.82 | 0.97 | 0.27 | 0.26 | 0.29 |

## Level 1 detection vs layer level (test; -18..-12 dB is the borderline quiet band)

| level_bin | group | cosacorr | hand_mono | hand_stereo | wavlm | wavlm_echo | wavlm_stereo |
|---|---|---|---|---|---|---|---|
| [-18.0, -15.0) | adt | 0.78 | 0.92 | 0.99 | 0.44 | 0.45 | 0.47 |
| [-18.0, -15.0) | real | 0.61 | 0.95 | 1.00 | 0.01 | 0.01 | 0.01 |
| [-15.0, -12.0) | adt | 0.67 | 0.85 | 0.97 | 0.57 | 0.58 | 0.63 |
| [-15.0, -12.0) | real | 0.89 | 0.99 | 1.00 | 0.86 | 0.86 | 0.89 |
| [-12.0, -9.0) | adt | 0.69 | 0.88 | 0.97 | 0.78 | 0.78 | 0.82 |
| [-12.0, -9.0) | real | 0.63 | 0.92 | 0.98 | 0.80 | 0.79 | 0.84 |
| [-9.0, -6.0) | adt | 0.83 | 0.96 | 0.99 | 0.92 | 0.92 | 0.95 |
| [-9.0, -6.0) | real | 0.89 | 0.99 | 1.00 | 0.92 | 0.92 | 0.94 |
| [-6.0, -3.0) | adt | 0.90 | 0.94 | 0.98 | 0.99 | 0.99 | 0.99 |
| [-6.0, -3.0) | real | 0.92 | 0.98 | 1.00 | 0.98 | 0.98 | 0.98 |
| [-3.0, 1.5) | adt | 0.86 | 0.95 | 1.00 | 1.00 | 1.00 | 1.00 |
| [-3.0, 1.5) | real | 0.96 | 0.99 | 1.00 | 1.00 | 1.00 | 0.99 |

## Single false alarms vs the take's leakage (test; leak = level while silent vs singing)

| leak_bin | mean | size | features |
|---|---|---|---|
| (-100, -40] | 0.86 | 657 | cosacorr |
| (-40, -30] | 0.74 | 3802 | cosacorr |
| (-30, -25] | 0.46 | 2018 | cosacorr |
| (-25, -20] | 0.68 | 1990 | cosacorr |
| (-20, 0] | 0.66 | 553 | cosacorr |
| (-100, -40] | 0.90 | 657 | hand_mono |
| (-40, -30] | 0.81 | 3802 | hand_mono |
| (-30, -25] | 0.75 | 2018 | hand_mono |
| (-25, -20] | 0.91 | 1990 | hand_mono |
| (-20, 0] | 0.91 | 553 | hand_mono |
| (-100, -40] | 0.98 | 657 | hand_stereo |
| (-40, -30] | 0.97 | 3802 | hand_stereo |
| (-30, -25] | 0.93 | 2018 | hand_stereo |
| (-25, -20] | 0.99 | 1990 | hand_stereo |
| (-20, 0] | 1.00 | 553 | hand_stereo |
| (-100, -40] | 0.33 | 657 | wavlm |
| (-40, -30] | 0.33 | 3802 | wavlm |
| (-30, -25] | 0.30 | 2018 | wavlm |
| (-25, -20] | 0.19 | 1990 | wavlm |
| (-20, 0] | 0.15 | 553 | wavlm |
| (-100, -40] | 0.33 | 657 | wavlm_echo |
| (-40, -30] | 0.32 | 3802 | wavlm_echo |
| (-30, -25] | 0.30 | 2018 | wavlm_echo |
| (-25, -20] | 0.20 | 1990 | wavlm_echo |
| (-20, 0] | 0.15 | 553 | wavlm_echo |
| (-100, -40] | 0.40 | 657 | wavlm_stereo |
| (-40, -30] | 0.37 | 3802 | wavlm_stereo |
| (-30, -25] | 0.33 | 2018 | wavlm_stereo |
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
