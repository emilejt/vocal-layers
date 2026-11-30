# Baselines with hierarchical labels (realistic scene, rung D_htdemucs, detector trained on rung A)

Level 1: does it sound doubled (ADT + real doubles) vs not (single + chorus). Level 2, on truly doubled windows: 2+ recorded takes vs 1 take + plugin. Numbers are shares of windows; for single / chorus (Level 1) and ADT (Level 2) lower is better, for the doubles higher is better. 'macro' = mean correct rate over the main conditions (single, chorus, adt, adt_pair, real_unison; octave/unclear are too small), so it does not depend on how much of each condition the data has. Tape-style ADT is never trained on. Borderline (intense chorus, quiet doubles) is never trained on.

## Headline: leave-one-song-out, Level 1 = share predicted 'sounds doubled'

| features | macro | single | chorus | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape | chorus_borderline | quiet_adt | quiet_real | silence_fa |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wavlm | 0.72 | 0.33 | 0.77 | 0.87 | 0.92 | 0.92 | 0.90 | 0.23 | 0.84 | 0.86 | 0.69 | 0.60 | 0.47 |
| hand_mono | 0.63 | 0.71 | 0.84 | 0.90 | 0.90 | 0.91 | 0.77 | 0.79 | 0.88 | 0.90 | 0.82 | 0.86 | 0.41 |
| wavlm_stereo | 0.72 | 0.38 | 0.76 | 0.89 | 0.91 | 0.93 | 0.91 | 0.31 | 0.87 | 0.85 | 0.74 | 0.67 | 0.50 |

## Leave-one-song-out, Level 2 = share predicted '2+ takes' (on truly doubled windows)

| features | macro | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape |
|---|---|---|---|---|---|---|---|
| wavlm | 0.62 | 0.34 | 0.27 | 0.47 | 0.53 | 0.60 | 0.35 |
| hand_mono | 0.44 | 0.77 | 0.77 | 0.85 | 0.78 | 0.98 | 0.65 |
| wavlm_stereo | 0.64 | 0.30 | 0.22 | 0.45 | 0.53 | 0.38 | 0.29 |

Per-song spread (mean and sd over held-out songs, Level 1):

| features | single_mean | single_std | chorus_mean | chorus_std | real_unison_mean | real_unison_std | adt_mean | adt_std |
|---|---|---|---|---|---|---|---|---|
| hand_mono | 0.70 | 0.13 | 0.82 | 0.13 | 0.89 | 0.15 | 0.89 | 0.08 |
| wavlm | 0.37 | 0.18 | 0.80 | 0.12 | 0.94 | 0.07 | 0.87 | 0.09 |
| wavlm_stereo | 0.42 | 0.18 | 0.79 | 0.12 | 0.95 | 0.07 | 0.90 | 0.09 |

## Test split (4 songs), Level 1

| features | macro | single | chorus | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape | chorus_borderline | quiet_adt | quiet_real | silence_fa |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cosacorr | 0.62 | 0.64 | 0.77 | 0.81 | 0.83 | 0.87 | 0.52 | 0.20 | 0.79 | 0.82 | 0.76 | 0.77 | 0.29 |
| hand_mono | 0.63 | 0.82 | 0.89 | 0.96 | 0.95 | 0.98 | 1.00 | 0.80 | 0.94 | 0.90 | 0.88 | 0.99 | 0.42 |
| hand_stereo | 0.61 | 0.96 | 0.98 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 1.00 | 0.98 | 0.99 | 0.59 |
| wavlm | 0.72 | 0.41 | 0.90 | 0.94 | 0.98 | 0.97 | 0.83 | 0.00 | 0.89 | 0.95 | 0.83 | 0.69 | 0.60 |
| wavlm_echo | 0.72 | 0.39 | 0.90 | 0.93 | 0.98 | 0.97 | 0.83 | 0.00 | 0.89 | 0.94 | 0.82 | 0.69 | 0.60 |
| wavlm_stereo | 0.71 | 0.47 | 0.90 | 0.95 | 0.99 | 0.98 | 0.83 | 0.00 | 0.91 | 0.95 | 0.85 | 0.72 | 0.65 |

## Test split, Level 2

| features | macro | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape |
|---|---|---|---|---|---|---|---|
| cosacorr | 0.42 | 0.79 | 0.82 | 0.87 | 0.91 | 0.80 | 0.75 |
| hand_mono | 0.40 | 0.86 | 0.89 | 0.96 | 0.74 | 1.00 | 0.75 |
| hand_stereo | 0.54 | 0.62 | 0.60 | 0.85 | 0.61 | 0.80 | 0.42 |
| wavlm | 0.64 | 0.42 | 0.30 | 0.65 | 1.00 | 1.00 | 0.51 |
| wavlm_echo | 0.65 | 0.42 | 0.33 | 0.69 | 1.00 | 1.00 | 0.50 |
| wavlm_stereo | 0.68 | 0.37 | 0.24 | 0.63 | 1.00 | 1.00 | 0.46 |

## Val vs test macro

| features | split | macro | level |
|---|---|---|---|
| cosacorr | val | 0.61 | L1 |
| cosacorr | test | 0.62 | L1 |
| hand_mono | val | 0.63 | L1 |
| hand_mono | test | 0.63 | L1 |
| hand_stereo | val | 0.61 | L1 |
| hand_stereo | test | 0.61 | L1 |
| wavlm | val | 0.71 | L1 |
| wavlm | test | 0.72 | L1 |
| wavlm_echo | val | 0.71 | L1 |
| wavlm_echo | test | 0.72 | L1 |
| wavlm_stereo | val | 0.71 | L1 |
| wavlm_stereo | test | 0.71 | L1 |
| cosacorr | val | 0.58 | L2 |
| cosacorr | test | 0.42 | L2 |
| hand_mono | val | 0.39 | L2 |
| hand_mono | test | 0.40 | L2 |
| hand_stereo | val | 0.52 | L2 |
| hand_stereo | test | 0.54 | L2 |
| wavlm | val | 0.61 | L2 |
| wavlm | test | 0.64 | L2 |
| wavlm_echo | val | 0.62 | L2 |
| wavlm_echo | test | 0.65 | L2 |
| wavlm_stereo | val | 0.61 | L2 |
| wavlm_stereo | test | 0.68 | L2 |

## Cascade, test, hand_mono (rows = truth, row-normalised)

| truth | 1 take + plugin | 2+ takes | not doubled |
|---|---|---|---|
| 1 take + plugin | 0.12 | 0.83 | 0.04 |
| 2+ takes | 0.04 | 0.93 | 0.03 |
| not doubled | 0.08 | 0.76 | 0.17 |

## Cascade, test, wavlm (rows = truth, row-normalised)

| truth | 1 take + plugin | 2+ takes | not doubled |
|---|---|---|---|
| 1 take + plugin | 0.58 | 0.37 | 0.05 |
| 2+ takes | 0.33 | 0.64 | 0.04 |
| not doubled | 0.20 | 0.33 | 0.47 |

## Cascade, test, wavlm_stereo (rows = truth, row-normalised)

| truth | 1 take + plugin | 2+ takes | not doubled |
|---|---|---|---|
| 1 take + plugin | 0.64 | 0.32 | 0.04 |
| 2+ takes | 0.34 | 0.62 | 0.04 |
| not doubled | 0.23 | 0.34 | 0.43 |

## Level 1 by stereo pan mode (test, share predicted 'sounds doubled')

| pan_mode | group | cosacorr | hand_mono | hand_stereo | wavlm | wavlm_echo | wavlm_stereo |
|---|---|---|---|---|---|---|---|
| center | single | 0.64 | 0.82 | 0.96 | 0.37 | 0.35 | 0.43 |
| main_center | adt | 0.76 | 0.96 | 1.00 | 0.93 | 0.92 | 0.95 |
| main_center | adt_tape | 0.61 | 0.89 | 0.99 | 0.80 | 0.78 | 0.82 |
| main_center | quiet_adt | 0.81 | 0.93 | 0.96 | 0.76 | 0.76 | 0.79 |
| main_center | quiet_real | 0.89 | 1.00 | 1.00 | 0.74 | 0.74 | 0.79 |
| main_center | real_unison | 0.80 | 0.94 | 0.99 | 0.96 | 0.95 | 0.97 |
| main_center | single | 0.56 | 0.73 | 0.94 | 0.43 | 0.41 | 0.48 |
| pair | adt_pair | 0.83 | 0.95 | 1.00 | 0.98 | 0.98 | 0.99 |
| pair | quiet_adt | 0.69 | 0.93 | 0.98 | 0.88 | 0.87 | 0.88 |
| pair | single | 0.65 | 0.79 | 0.95 | 0.55 | 0.54 | 0.60 |
| split_backing | adt | 0.74 | 0.94 | 1.00 | 0.98 | 0.98 | 0.97 |
| split_backing | adt_tape | 0.91 | 0.97 | 1.00 | 0.97 | 0.96 | 0.96 |
| split_backing | real_octave | 0.58 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| split_backing | real_unison | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 0.96 |
| split_backing | single | 0.57 | 0.78 | 0.98 | 0.51 | 0.50 | 0.55 |
| stacked | adt | 0.84 | 0.96 | 1.00 | 0.93 | 0.93 | 0.95 |
| stacked | adt_tape | 0.81 | 0.94 | 0.99 | 0.90 | 0.90 | 0.92 |
| stacked | chorus | 0.77 | 0.89 | 0.96 | 0.96 | 0.96 | 0.97 |
| stacked | chorus_borderline | 0.73 | 0.92 | 0.99 | 0.97 | 0.97 | 0.97 |
| stacked | quiet_adt | 0.77 | 0.85 | 0.99 | 0.84 | 0.82 | 0.86 |
| stacked | quiet_real | 0.75 | 0.99 | 0.99 | 0.68 | 0.68 | 0.72 |
| stacked | real_octave | 0.45 | 1.00 | 1.00 | 0.64 | 0.64 | 0.64 |
| stacked | real_unclear | 0.20 | 0.80 | 1.00 | 0.00 | 0.00 | 0.00 |
| stacked | real_unison | 0.88 | 0.98 | 1.00 | 0.98 | 0.97 | 0.98 |
| stacked | single | 0.69 | 0.84 | 0.97 | 0.49 | 0.46 | 0.54 |
| wide | chorus | 0.78 | 0.90 | 0.99 | 0.87 | 0.86 | 0.87 |
| wide | chorus_borderline | 0.86 | 0.89 | 1.00 | 0.93 | 0.93 | 0.94 |
| wide | single | 0.59 | 0.82 | 0.96 | 0.42 | 0.39 | 0.46 |

## Level 1 detection vs layer level (test; -18..-12 dB is the borderline quiet band)

| level_bin | group | cosacorr | hand_mono | hand_stereo | wavlm | wavlm_echo | wavlm_stereo |
|---|---|---|---|---|---|---|---|
| [-18.0, -15.0) | adt | 0.80 | 0.88 | 0.99 | 0.78 | 0.76 | 0.81 |
| [-18.0, -15.0) | real | 0.60 | 0.99 | 1.00 | 0.35 | 0.35 | 0.43 |
| [-15.0, -12.0) | adt | 0.72 | 0.87 | 0.97 | 0.90 | 0.90 | 0.91 |
| [-15.0, -12.0) | real | 0.93 | 0.99 | 0.99 | 1.00 | 1.00 | 1.00 |
| [-12.0, -9.0) | adt | 0.68 | 0.95 | 0.99 | 0.83 | 0.82 | 0.88 |
| [-12.0, -9.0) | real | 0.64 | 0.98 | 1.00 | 0.88 | 0.86 | 0.90 |
| [-9.0, -6.0) | adt | 0.87 | 0.96 | 1.00 | 0.98 | 0.97 | 0.99 |
| [-9.0, -6.0) | real | 0.88 | 0.96 | 0.99 | 0.97 | 0.95 | 0.97 |
| [-6.0, -3.0) | adt | 0.86 | 0.94 | 1.00 | 0.99 | 0.99 | 0.99 |
| [-6.0, -3.0) | real | 0.90 | 0.97 | 0.99 | 0.99 | 0.99 | 0.99 |
| [-3.0, 1.5) | adt | 0.83 | 0.96 | 1.00 | 0.97 | 0.96 | 0.97 |
| [-3.0, 1.5) | real | 0.93 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 |

## Single false alarms vs the take's leakage (test; leak = level while silent vs singing)

| leak_bin | mean | size | features |
|---|---|---|---|
| (-100, -40] | 0.83 | 657 | cosacorr |
| (-40, -30] | 0.70 | 3802 | cosacorr |
| (-30, -25] | 0.45 | 2018 | cosacorr |
| (-25, -20] | 0.65 | 1990 | cosacorr |
| (-20, 0] | 0.65 | 553 | cosacorr |
| (-100, -40] | 0.81 | 657 | hand_mono |
| (-40, -30] | 0.78 | 3802 | hand_mono |
| (-30, -25] | 0.77 | 2018 | hand_mono |
| (-25, -20] | 0.89 | 1990 | hand_mono |
| (-20, 0] | 0.95 | 553 | hand_mono |
| (-100, -40] | 0.97 | 657 | hand_stereo |
| (-40, -30] | 0.96 | 3802 | hand_stereo |
| (-30, -25] | 0.93 | 2018 | hand_stereo |
| (-25, -20] | 0.99 | 1990 | hand_stereo |
| (-20, 0] | 0.99 | 553 | hand_stereo |
| (-100, -40] | 0.33 | 657 | wavlm |
| (-40, -30] | 0.44 | 3802 | wavlm |
| (-30, -25] | 0.42 | 2018 | wavlm |
| (-25, -20] | 0.41 | 1990 | wavlm |
| (-20, 0] | 0.28 | 553 | wavlm |
| (-100, -40] | 0.31 | 657 | wavlm_echo |
| (-40, -30] | 0.41 | 3802 | wavlm_echo |
| (-30, -25] | 0.41 | 2018 | wavlm_echo |
| (-25, -20] | 0.39 | 1990 | wavlm_echo |
| (-20, 0] | 0.27 | 553 | wavlm_echo |
| (-100, -40] | 0.38 | 657 | wavlm_stereo |
| (-40, -30] | 0.51 | 3802 | wavlm_stereo |
| (-30, -25] | 0.46 | 2018 | wavlm_stereo |
| (-25, -20] | 0.46 | 1990 | wavlm_stereo |
| (-20, 0] | 0.33 | 553 | wavlm_stereo |

## Selected settings

| features | C_L1 | C_L2 | val_macro_L1 | val_macro_L2 |
|---|---|---|---|---|
| cosacorr | 1.000 | 1.000 | 0.570 | 0.609 |
| hand_mono | 1.000 | 0.001 | 0.607 | 0.524 |
| hand_stereo | 0.001 | 1.000 | 0.649 | 0.653 |
| wavlm | 0.001 | 0.100 | 0.778 | 0.717 |
| wavlm_echo | 0.001 | 0.100 | 0.777 | 0.720 |
| wavlm_stereo | 0.001 | 0.100 | 0.782 | 0.705 |
