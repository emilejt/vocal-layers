# Baselines with hierarchical labels (realistic scene, rung C_fader, detector trained on rung A)

Level 1: does it sound doubled (ADT + real doubles) vs not (single + chorus). Level 2, on truly doubled windows: 2+ recorded takes vs 1 take + plugin. Numbers are shares of windows; for single / chorus (Level 1) and ADT (Level 2) lower is better, for the doubles higher is better. 'macro' = mean correct rate over the main conditions (single, chorus, adt, adt_pair, real_unison; octave/unclear are too small), so it does not depend on how much of each condition the data has. Tape-style ADT is never trained on. Borderline (intense chorus, quiet doubles) is never trained on.

## Headline: leave-one-song-out, Level 1 = share predicted 'sounds doubled'

| features | macro | single | chorus | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape | chorus_borderline | quiet_adt | quiet_real | silence_fa |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wavlm | 0.61 | 0.37 | 0.52 | 0.64 | 0.67 | 0.65 | 0.45 | 0.46 | 0.55 | 0.64 | 0.45 | 0.44 | 0.37 |
| hand_mono | 0.59 | 0.92 | 0.91 | 0.94 | 0.89 | 0.95 | 0.93 | 1.00 | 0.94 | 0.96 | 0.91 | 0.89 | 0.90 |
| wavlm_stereo | 0.62 | 0.43 | 0.57 | 0.70 | 0.69 | 0.70 | 0.54 | 0.54 | 0.61 | 0.68 | 0.55 | 0.49 | 0.40 |

## Leave-one-song-out, Level 2 = share predicted '2+ takes' (on truly doubled windows)

| features | macro | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape |
|---|---|---|---|---|---|---|---|
| wavlm | 0.62 | 0.27 | 0.31 | 0.44 | 0.53 | 0.87 | 0.33 |
| hand_mono | 0.40 | 0.84 | 0.85 | 0.88 | 0.81 | 0.94 | 0.76 |
| wavlm_stereo | 0.62 | 0.28 | 0.29 | 0.44 | 0.53 | 0.75 | 0.30 |

Per-song spread (mean and sd over held-out songs, Level 1):

| features | single_mean | single_std | chorus_mean | chorus_std | real_unison_mean | real_unison_std | adt_mean | adt_std |
|---|---|---|---|---|---|---|---|---|
| hand_mono | 0.91 | 0.05 | 0.91 | 0.07 | 0.97 | 0.04 | 0.93 | 0.06 |
| wavlm | 0.37 | 0.16 | 0.54 | 0.16 | 0.68 | 0.24 | 0.64 | 0.19 |
| wavlm_stereo | 0.43 | 0.16 | 0.57 | 0.15 | 0.72 | 0.23 | 0.70 | 0.16 |

## Test split (4 songs), Level 1

| features | macro | single | chorus | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape | chorus_borderline | quiet_adt | quiet_real | silence_fa |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cosacorr | 0.58 | 0.91 | 0.91 | 0.94 | 0.87 | 0.93 | 0.87 | 1.00 | 0.93 | 0.94 | 0.91 | 0.79 | 0.90 |
| hand_mono | 0.59 | 0.90 | 0.90 | 0.96 | 0.89 | 0.93 | 0.96 | 1.00 | 0.95 | 0.99 | 0.91 | 0.91 | 0.89 |
| hand_stereo | 0.60 | 1.00 | 0.99 | 1.00 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 |
| wavlm | 0.65 | 0.57 | 0.72 | 0.85 | 0.84 | 0.86 | 0.83 | 1.00 | 0.80 | 0.90 | 0.60 | 0.43 | 0.66 |
| wavlm_echo | 0.65 | 0.55 | 0.70 | 0.83 | 0.82 | 0.83 | 0.74 | 1.00 | 0.78 | 0.88 | 0.59 | 0.44 | 0.63 |
| wavlm_stereo | 0.65 | 0.64 | 0.78 | 0.89 | 0.87 | 0.89 | 0.91 | 1.00 | 0.84 | 0.91 | 0.69 | 0.49 | 0.72 |

## Test split, Level 2

| features | macro | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape |
|---|---|---|---|---|---|---|---|
| cosacorr | 0.36 | 0.97 | 0.92 | 0.96 | 1.00 | 1.00 | 0.96 |
| hand_mono | 0.35 | 0.96 | 0.96 | 0.97 | 1.00 | 1.00 | 0.92 |
| hand_stereo | 0.42 | 0.88 | 0.76 | 0.91 | 0.61 | 0.50 | 0.72 |
| wavlm | 0.50 | 0.66 | 0.57 | 0.73 | 1.00 | 1.00 | 0.65 |
| wavlm_echo | 0.50 | 0.69 | 0.57 | 0.76 | 1.00 | 1.00 | 0.65 |
| wavlm_stereo | 0.50 | 0.68 | 0.56 | 0.76 | 1.00 | 1.00 | 0.66 |

## Val vs test macro

| features | split | macro | level |
|---|---|---|---|
| cosacorr | val | 0.57 | L1 |
| cosacorr | test | 0.58 | L1 |
| hand_mono | val | 0.58 | L1 |
| hand_mono | test | 0.59 | L1 |
| hand_stereo | val | 0.59 | L1 |
| hand_stereo | test | 0.60 | L1 |
| wavlm | val | 0.63 | L1 |
| wavlm | test | 0.65 | L1 |
| wavlm_echo | val | 0.63 | L1 |
| wavlm_echo | test | 0.65 | L1 |
| wavlm_stereo | val | 0.63 | L1 |
| wavlm_stereo | test | 0.65 | L1 |
| cosacorr | val | 0.41 | L2 |
| cosacorr | test | 0.36 | L2 |
| hand_mono | val | 0.37 | L2 |
| hand_mono | test | 0.35 | L2 |
| hand_stereo | val | 0.46 | L2 |
| hand_stereo | test | 0.42 | L2 |
| wavlm | val | 0.59 | L2 |
| wavlm | test | 0.50 | L2 |
| wavlm_echo | val | 0.58 | L2 |
| wavlm_echo | test | 0.50 | L2 |
| wavlm_stereo | val | 0.58 | L2 |
| wavlm_stereo | test | 0.50 | L2 |

## Cascade, test, hand_mono (rows = truth, row-normalised)

| truth | 1 take + plugin | 2+ takes | not doubled |
|---|---|---|---|
| 1 take + plugin | 0.04 | 0.90 | 0.06 |
| 2+ takes | 0.03 | 0.90 | 0.07 |
| not doubled | 0.04 | 0.87 | 0.10 |

## Cascade, test, wavlm (rows = truth, row-normalised)

| truth | 1 take + plugin | 2+ takes | not doubled |
|---|---|---|---|
| 1 take + plugin | 0.30 | 0.54 | 0.15 |
| 2+ takes | 0.23 | 0.63 | 0.14 |
| not doubled | 0.13 | 0.48 | 0.40 |

## Cascade, test, wavlm_stereo (rows = truth, row-normalised)

| truth | 1 take + plugin | 2+ takes | not doubled |
|---|---|---|---|
| 1 take + plugin | 0.31 | 0.58 | 0.11 |
| 2+ takes | 0.22 | 0.67 | 0.10 |
| not doubled | 0.14 | 0.53 | 0.33 |

## Level 1 by stereo pan mode (test, share predicted 'sounds doubled')

| pan_mode | group | cosacorr | hand_mono | hand_stereo | wavlm | wavlm_echo | wavlm_stereo |
|---|---|---|---|---|---|---|---|
| center | single | 0.91 | 0.91 | 1.00 | 0.56 | 0.54 | 0.63 |
| main_center | adt | 0.96 | 0.96 | 1.00 | 0.80 | 0.77 | 0.86 |
| main_center | adt_tape | 0.89 | 0.92 | 0.98 | 0.77 | 0.70 | 0.80 |
| main_center | quiet_adt | 0.87 | 0.93 | 1.00 | 0.57 | 0.60 | 0.64 |
| main_center | quiet_real | 0.79 | 0.89 | 1.00 | 0.21 | 0.21 | 0.21 |
| main_center | real_unison | 0.91 | 0.85 | 1.00 | 0.84 | 0.84 | 0.89 |
| main_center | single | 0.97 | 0.93 | 1.00 | 0.35 | 0.32 | 0.41 |
| pair | adt_pair | 0.87 | 0.89 | 0.99 | 0.84 | 0.82 | 0.87 |
| pair | quiet_adt | 0.91 | 0.97 | 1.00 | 0.86 | 0.86 | 0.89 |
| pair | single | 0.93 | 0.90 | 1.00 | 0.80 | 0.77 | 0.84 |
| split_backing | adt | 0.98 | 0.99 | 1.00 | 0.90 | 0.90 | 0.92 |
| split_backing | adt_tape | 0.95 | 0.94 | 1.00 | 0.87 | 0.88 | 0.91 |
| split_backing | real_octave | 1.00 | 1.00 | 1.00 | 0.92 | 0.75 | 1.00 |
| split_backing | real_unison | 0.97 | 1.00 | 1.00 | 1.00 | 0.93 | 0.93 |
| split_backing | single | 0.88 | 0.86 | 1.00 | 0.58 | 0.51 | 0.59 |
| stacked | adt | 0.93 | 0.95 | 1.00 | 0.86 | 0.83 | 0.90 |
| stacked | adt_tape | 0.93 | 0.97 | 1.00 | 0.78 | 0.76 | 0.82 |
| stacked | chorus | 0.88 | 0.83 | 0.99 | 0.70 | 0.68 | 0.77 |
| stacked | chorus_borderline | 0.97 | 0.98 | 1.00 | 0.96 | 0.94 | 0.96 |
| stacked | quiet_adt | 0.92 | 0.89 | 1.00 | 0.56 | 0.53 | 0.66 |
| stacked | quiet_real | 0.80 | 0.91 | 1.00 | 0.46 | 0.47 | 0.53 |
| stacked | real_octave | 0.73 | 0.91 | 1.00 | 0.73 | 0.73 | 0.82 |
| stacked | real_unclear | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| stacked | real_unison | 0.93 | 0.95 | 1.00 | 0.85 | 0.82 | 0.89 |
| stacked | single | 0.92 | 0.89 | 1.00 | 0.56 | 0.54 | 0.66 |
| wide | chorus | 0.93 | 0.93 | 1.00 | 0.73 | 0.71 | 0.79 |
| wide | chorus_borderline | 0.92 | 0.99 | 1.00 | 0.87 | 0.86 | 0.89 |
| wide | single | 0.89 | 0.89 | 1.00 | 0.63 | 0.60 | 0.69 |

## Level 1 detection vs layer level (test; -18..-12 dB is the borderline quiet band)

| level_bin | group | cosacorr | hand_mono | hand_stereo | wavlm | wavlm_echo | wavlm_stereo |
|---|---|---|---|---|---|---|---|
| [-18.0, -15.0) | adt | 0.92 | 0.91 | 1.00 | 0.59 | 0.56 | 0.68 |
| [-18.0, -15.0) | real | 0.60 | 0.85 | 1.00 | 0.08 | 0.08 | 0.11 |
| [-15.0, -12.0) | adt | 0.90 | 0.89 | 1.00 | 0.62 | 0.62 | 0.70 |
| [-15.0, -12.0) | real | 0.98 | 0.96 | 1.00 | 0.75 | 0.77 | 0.84 |
| [-12.0, -9.0) | adt | 0.91 | 0.93 | 0.99 | 0.72 | 0.68 | 0.78 |
| [-12.0, -9.0) | real | 0.94 | 0.93 | 1.00 | 0.62 | 0.62 | 0.69 |
| [-9.0, -6.0) | adt | 0.90 | 0.93 | 1.00 | 0.82 | 0.79 | 0.88 |
| [-9.0, -6.0) | real | 0.93 | 0.89 | 1.00 | 0.86 | 0.82 | 0.92 |
| [-6.0, -3.0) | adt | 0.99 | 0.97 | 1.00 | 0.92 | 0.91 | 0.94 |
| [-6.0, -3.0) | real | 0.93 | 0.93 | 1.00 | 0.90 | 0.86 | 0.93 |
| [-3.0, 1.5) | adt | 0.92 | 0.94 | 1.00 | 0.90 | 0.88 | 0.93 |
| [-3.0, 1.5) | real | 0.93 | 0.97 | 1.00 | 0.90 | 0.90 | 0.90 |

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
| (-20, 0] | 0.47 | 553 | wavlm |
| (-100, -40] | 0.46 | 657 | wavlm_echo |
| (-40, -30] | 0.54 | 3802 | wavlm_echo |
| (-30, -25] | 0.62 | 2018 | wavlm_echo |
| (-25, -20] | 0.54 | 1990 | wavlm_echo |
| (-20, 0] | 0.47 | 553 | wavlm_echo |
| (-100, -40] | 0.58 | 657 | wavlm_stereo |
| (-40, -30] | 0.65 | 3802 | wavlm_stereo |
| (-30, -25] | 0.69 | 2018 | wavlm_stereo |
| (-25, -20] | 0.62 | 1990 | wavlm_stereo |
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
