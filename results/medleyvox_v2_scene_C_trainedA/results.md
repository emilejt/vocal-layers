# Baselines with hierarchical labels (realistic scene, rung C, detector trained on rung A)

Level 1: does it sound doubled (ADT + real doubles) vs not (single + chorus). Level 2, on truly doubled windows: 2+ recorded takes vs 1 take + plugin. Numbers are shares of windows; for single / chorus (Level 1) and ADT (Level 2) lower is better, for the doubles higher is better. 'macro' = mean correct rate over the main conditions (single, chorus, adt, adt_pair, real_unison; octave/unclear are too small), so it does not depend on how much of each condition the data has. Tape-style ADT is never trained on. Borderline (intense chorus, quiet doubles) is never trained on.

## Headline: leave-one-song-out, Level 1 = share predicted 'sounds doubled'

| features | macro | single | chorus | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape | chorus_borderline | quiet_adt | quiet_real | silence_fa |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wavlm | 0.63 | 0.37 | 0.56 | 0.69 | 0.71 | 0.71 | 0.50 | 0.48 | 0.59 | 0.68 | 0.55 | 0.55 | 0.38 |
| hand_mono | 0.60 | 0.92 | 0.92 | 0.95 | 0.90 | 0.96 | 0.93 | 1.00 | 0.94 | 0.96 | 0.91 | 0.90 | 0.90 |
| wavlm_stereo | 0.64 | 0.43 | 0.59 | 0.74 | 0.71 | 0.75 | 0.60 | 0.60 | 0.64 | 0.71 | 0.64 | 0.60 | 0.41 |

## Leave-one-song-out, Level 2 = share predicted '2+ takes' (on truly doubled windows)

| features | macro | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape |
|---|---|---|---|---|---|---|---|
| wavlm | 0.63 | 0.25 | 0.27 | 0.42 | 0.50 | 0.87 | 0.30 |
| hand_mono | 0.41 | 0.82 | 0.84 | 0.88 | 0.82 | 0.94 | 0.72 |
| wavlm_stereo | 0.64 | 0.26 | 0.25 | 0.42 | 0.51 | 0.75 | 0.27 |

Per-song spread (mean and sd over held-out songs, Level 1):

| features | single_mean | single_std | chorus_mean | chorus_std | real_unison_mean | real_unison_std | adt_mean | adt_std |
|---|---|---|---|---|---|---|---|---|
| hand_mono | 0.91 | 0.05 | 0.92 | 0.07 | 0.98 | 0.03 | 0.94 | 0.06 |
| wavlm | 0.37 | 0.16 | 0.57 | 0.16 | 0.72 | 0.24 | 0.69 | 0.18 |
| wavlm_stereo | 0.44 | 0.16 | 0.59 | 0.15 | 0.75 | 0.23 | 0.75 | 0.15 |

## Test split (4 songs), Level 1

| features | macro | single | chorus | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape | chorus_borderline | quiet_adt | quiet_real | silence_fa |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cosacorr | 0.59 | 0.91 | 0.91 | 0.94 | 0.87 | 0.94 | 0.83 | 1.00 | 0.92 | 0.94 | 0.91 | 0.81 | 0.90 |
| hand_mono | 0.60 | 0.90 | 0.90 | 0.96 | 0.89 | 0.94 | 0.96 | 1.00 | 0.96 | 0.99 | 0.91 | 0.92 | 0.89 |
| hand_stereo | 0.60 | 1.00 | 1.00 | 1.00 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 0.99 |
| wavlm | 0.66 | 0.57 | 0.77 | 0.89 | 0.86 | 0.89 | 0.96 | 1.00 | 0.83 | 0.92 | 0.71 | 0.62 | 0.66 |
| wavlm_echo | 0.66 | 0.55 | 0.74 | 0.86 | 0.84 | 0.89 | 0.87 | 1.00 | 0.81 | 0.91 | 0.70 | 0.63 | 0.64 |
| wavlm_stereo | 0.65 | 0.64 | 0.82 | 0.92 | 0.89 | 0.92 | 1.00 | 1.00 | 0.87 | 0.94 | 0.76 | 0.65 | 0.73 |

## Test split, Level 2

| features | macro | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape |
|---|---|---|---|---|---|---|---|
| cosacorr | 0.36 | 0.97 | 0.92 | 0.95 | 1.00 | 1.00 | 0.96 |
| hand_mono | 0.35 | 0.96 | 0.96 | 0.96 | 1.00 | 1.00 | 0.91 |
| hand_stereo | 0.44 | 0.87 | 0.72 | 0.91 | 0.61 | 0.50 | 0.69 |
| wavlm | 0.53 | 0.62 | 0.52 | 0.74 | 1.00 | 1.00 | 0.64 |
| wavlm_echo | 0.53 | 0.64 | 0.52 | 0.76 | 1.00 | 1.00 | 0.63 |
| wavlm_stereo | 0.54 | 0.64 | 0.49 | 0.75 | 1.00 | 1.00 | 0.64 |

## Val vs test macro

| features | split | macro | level |
|---|---|---|---|
| cosacorr | val | 0.57 | L1 |
| cosacorr | test | 0.59 | L1 |
| hand_mono | val | 0.59 | L1 |
| hand_mono | test | 0.60 | L1 |
| hand_stereo | val | 0.60 | L1 |
| hand_stereo | test | 0.60 | L1 |
| wavlm | val | 0.65 | L1 |
| wavlm | test | 0.66 | L1 |
| wavlm_echo | val | 0.64 | L1 |
| wavlm_echo | test | 0.66 | L1 |
| wavlm_stereo | val | 0.64 | L1 |
| wavlm_stereo | test | 0.65 | L1 |
| cosacorr | val | 0.41 | L2 |
| cosacorr | test | 0.36 | L2 |
| hand_mono | val | 0.38 | L2 |
| hand_mono | test | 0.35 | L2 |
| hand_stereo | val | 0.47 | L2 |
| hand_stereo | test | 0.44 | L2 |
| wavlm | val | 0.60 | L2 |
| wavlm | test | 0.53 | L2 |
| wavlm_echo | val | 0.58 | L2 |
| wavlm_echo | test | 0.53 | L2 |
| wavlm_stereo | val | 0.57 | L2 |
| wavlm_stereo | test | 0.54 | L2 |

## Cascade, test, hand_mono (rows = truth, row-normalised)

| truth | 1 take + plugin | 2+ takes | not doubled |
|---|---|---|---|
| 1 take + plugin | 0.04 | 0.90 | 0.06 |
| 2+ takes | 0.03 | 0.91 | 0.06 |
| not doubled | 0.04 | 0.87 | 0.10 |

## Cascade, test, wavlm (rows = truth, row-normalised)

| truth | 1 take + plugin | 2+ takes | not doubled |
|---|---|---|---|
| 1 take + plugin | 0.36 | 0.53 | 0.12 |
| 2+ takes | 0.22 | 0.67 | 0.11 |
| not doubled | 0.14 | 0.47 | 0.38 |

## Cascade, test, wavlm_stereo (rows = truth, row-normalised)

| truth | 1 take + plugin | 2+ takes | not doubled |
|---|---|---|---|
| 1 take + plugin | 0.36 | 0.56 | 0.08 |
| 2+ takes | 0.22 | 0.71 | 0.08 |
| not doubled | 0.15 | 0.53 | 0.32 |

## Level 1 by stereo pan mode (test, share predicted 'sounds doubled')

| pan_mode | group | cosacorr | hand_mono | hand_stereo | wavlm | wavlm_echo | wavlm_stereo |
|---|---|---|---|---|---|---|---|
| center | single | 0.91 | 0.91 | 1.00 | 0.56 | 0.54 | 0.63 |
| main_center | adt | 0.95 | 0.97 | 1.00 | 0.83 | 0.81 | 0.89 |
| main_center | adt_tape | 0.87 | 0.92 | 0.99 | 0.82 | 0.78 | 0.83 |
| main_center | quiet_adt | 0.89 | 0.93 | 1.00 | 0.61 | 0.62 | 0.65 |
| main_center | quiet_real | 0.89 | 0.89 | 1.00 | 0.42 | 0.47 | 0.47 |
| main_center | real_unison | 0.94 | 0.87 | 1.00 | 0.90 | 0.90 | 0.93 |
| main_center | single | 0.97 | 0.93 | 1.00 | 0.35 | 0.33 | 0.42 |
| pair | adt_pair | 0.87 | 0.89 | 0.99 | 0.86 | 0.84 | 0.89 |
| pair | quiet_adt | 0.87 | 0.94 | 1.00 | 0.90 | 0.89 | 0.91 |
| pair | single | 0.93 | 0.90 | 1.00 | 0.79 | 0.76 | 0.83 |
| split_backing | adt | 0.98 | 0.98 | 1.00 | 0.92 | 0.93 | 0.94 |
| split_backing | adt_tape | 0.93 | 0.96 | 1.00 | 0.86 | 0.87 | 0.91 |
| split_backing | real_octave | 1.00 | 1.00 | 1.00 | 0.92 | 0.92 | 1.00 |
| split_backing | real_unison | 0.97 | 1.00 | 1.00 | 0.97 | 0.93 | 0.93 |
| split_backing | single | 0.88 | 0.85 | 1.00 | 0.59 | 0.56 | 0.60 |
| stacked | adt | 0.93 | 0.95 | 1.00 | 0.90 | 0.87 | 0.93 |
| stacked | adt_tape | 0.94 | 0.98 | 1.00 | 0.82 | 0.80 | 0.86 |
| stacked | chorus | 0.88 | 0.85 | 1.00 | 0.73 | 0.70 | 0.80 |
| stacked | chorus_borderline | 0.97 | 0.98 | 1.00 | 0.96 | 0.95 | 0.97 |
| stacked | quiet_adt | 0.92 | 0.90 | 0.99 | 0.69 | 0.68 | 0.76 |
| stacked | quiet_real | 0.80 | 0.92 | 0.99 | 0.65 | 0.65 | 0.67 |
| stacked | real_octave | 0.64 | 0.91 | 1.00 | 1.00 | 0.82 | 1.00 |
| stacked | real_unclear | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| stacked | real_unison | 0.94 | 0.95 | 1.00 | 0.88 | 0.88 | 0.92 |
| stacked | single | 0.92 | 0.89 | 1.00 | 0.57 | 0.55 | 0.66 |
| wide | chorus | 0.93 | 0.93 | 1.00 | 0.79 | 0.77 | 0.83 |
| wide | chorus_borderline | 0.93 | 0.99 | 1.00 | 0.90 | 0.89 | 0.92 |
| wide | single | 0.89 | 0.89 | 1.00 | 0.63 | 0.60 | 0.69 |

## Level 1 detection vs layer level (test; -18..-12 dB is the borderline quiet band)

| level_bin | group | cosacorr | hand_mono | hand_stereo | wavlm | wavlm_echo | wavlm_stereo |
|---|---|---|---|---|---|---|---|
| [-18.0, -15.0) | adt | 0.92 | 0.91 | 1.00 | 0.68 | 0.67 | 0.75 |
| [-18.0, -15.0) | real | 0.64 | 0.88 | 1.00 | 0.24 | 0.25 | 0.29 |
| [-15.0, -12.0) | adt | 0.89 | 0.91 | 0.99 | 0.75 | 0.74 | 0.78 |
| [-15.0, -12.0) | real | 0.96 | 0.95 | 0.98 | 0.98 | 0.98 | 0.98 |
| [-12.0, -9.0) | adt | 0.91 | 0.94 | 0.99 | 0.79 | 0.75 | 0.85 |
| [-12.0, -9.0) | real | 0.96 | 0.98 | 1.00 | 0.77 | 0.77 | 0.83 |
| [-9.0, -6.0) | adt | 0.90 | 0.94 | 1.00 | 0.88 | 0.85 | 0.93 |
| [-9.0, -6.0) | real | 0.95 | 0.89 | 1.00 | 0.95 | 0.95 | 0.96 |
| [-6.0, -3.0) | adt | 0.98 | 0.97 | 1.00 | 0.92 | 0.91 | 0.94 |
| [-6.0, -3.0) | real | 0.93 | 0.94 | 1.00 | 0.89 | 0.87 | 0.92 |
| [-3.0, 1.5) | adt | 0.92 | 0.94 | 1.00 | 0.91 | 0.90 | 0.93 |
| [-3.0, 1.5) | real | 0.93 | 0.97 | 1.00 | 0.88 | 0.89 | 0.91 |

## Single false alarms vs the take's leakage (test; leak = level while silent vs singing)

| leak_bin | mean | size | features |
|---|---|---|---|
| (-100, -40] | 0.94 | 657 | cosacorr |
| (-40, -30] | 0.94 | 3802 | cosacorr |
| (-30, -25] | 0.84 | 2018 | cosacorr |
| (-25, -20] | 0.90 | 1990 | cosacorr |
| (-20, 0] | 0.93 | 553 | cosacorr |
| (-100, -40] | 0.93 | 657 | hand_mono |
| (-40, -30] | 0.91 | 3802 | hand_mono |
| (-30, -25] | 0.90 | 2018 | hand_mono |
| (-25, -20] | 0.89 | 1990 | hand_mono |
| (-20, 0] | 0.91 | 553 | hand_mono |
| (-100, -40] | 1.00 | 657 | hand_stereo |
| (-40, -30] | 1.00 | 3802 | hand_stereo |
| (-30, -25] | 1.00 | 2018 | hand_stereo |
| (-25, -20] | 1.00 | 1990 | hand_stereo |
| (-20, 0] | 0.99 | 553 | hand_stereo |
| (-100, -40] | 0.49 | 657 | wavlm |
| (-40, -30] | 0.57 | 3802 | wavlm |
| (-30, -25] | 0.63 | 2018 | wavlm |
| (-25, -20] | 0.56 | 1990 | wavlm |
| (-20, 0] | 0.48 | 553 | wavlm |
| (-100, -40] | 0.46 | 657 | wavlm_echo |
| (-40, -30] | 0.54 | 3802 | wavlm_echo |
| (-30, -25] | 0.62 | 2018 | wavlm_echo |
| (-25, -20] | 0.54 | 1990 | wavlm_echo |
| (-20, 0] | 0.48 | 553 | wavlm_echo |
| (-100, -40] | 0.58 | 657 | wavlm_stereo |
| (-40, -30] | 0.65 | 3802 | wavlm_stereo |
| (-30, -25] | 0.69 | 2018 | wavlm_stereo |
| (-25, -20] | 0.63 | 1990 | wavlm_stereo |
| (-20, 0] | 0.55 | 553 | wavlm_stereo |

## Selected settings

| features | C_L1 | C_L2 | val_macro_L1 | val_macro_L2 |
|---|---|---|---|---|
| cosacorr | 1.000 | 1.000 | 0.570 | 0.609 |
| hand_mono | 1.000 | 0.001 | 0.607 | 0.524 |
| hand_stereo | 0.001 | 1.000 | 0.649 | 0.653 |
| wavlm | 0.001 | 0.100 | 0.778 | 0.717 |
| wavlm_echo | 0.001 | 0.100 | 0.777 | 0.720 |
| wavlm_stereo | 0.001 | 0.100 | 0.782 | 0.705 |
