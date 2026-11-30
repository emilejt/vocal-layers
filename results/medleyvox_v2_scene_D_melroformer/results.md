# Baselines with hierarchical labels (realistic scene, rung D_melroformer)

Level 1: does it sound doubled (ADT + real doubles) vs not (single + chorus). Level 2, on truly doubled windows: 2+ recorded takes vs 1 take + plugin. Numbers are shares of windows; for single / chorus (Level 1) and ADT (Level 2) lower is better, for the doubles higher is better. 'macro' = mean correct rate over the main conditions (single, chorus, adt, adt_pair, real_unison; octave/unclear are too small), so it does not depend on how much of each condition the data has. Tape-style ADT is never trained on. Borderline (intense chorus, quiet doubles) is never trained on.

## Headline: leave-one-song-out, Level 1 = share predicted 'sounds doubled'

| features | macro | single | chorus | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape | chorus_borderline | quiet_adt | quiet_real | silence_fa |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wavlm | 0.76 | 0.08 | 0.52 | 0.79 | 0.84 | 0.75 | 0.52 | 0.04 | 0.71 | 0.74 | 0.28 | 0.38 | 0.31 |
| hand_mono | 0.65 | 0.25 | 0.51 | 0.64 | 0.71 | 0.66 | 0.54 | 0.31 | 0.61 | 0.63 | 0.44 | 0.53 | 0.42 |
| wavlm_stereo | 0.77 | 0.08 | 0.45 | 0.81 | 0.83 | 0.77 | 0.61 | 0.04 | 0.72 | 0.68 | 0.28 | 0.40 | 0.30 |

## Leave-one-song-out, Level 2 = share predicted '2+ takes' (on truly doubled windows)

| features | macro | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape |
|---|---|---|---|---|---|---|---|
| wavlm | 0.66 | 0.28 | 0.23 | 0.49 | 0.63 | 0.25 | 0.30 |
| hand_mono | 0.61 | 0.37 | 0.32 | 0.51 | 0.70 | 0.94 | 0.26 |
| wavlm_stereo | 0.69 | 0.28 | 0.15 | 0.49 | 0.65 | 0.48 | 0.28 |

Per-song spread (mean and sd over held-out songs, Level 1):

| features | single_mean | single_std | chorus_mean | chorus_std | real_unison_mean | real_unison_std | adt_mean | adt_std |
|---|---|---|---|---|---|---|---|---|
| hand_mono | 0.24 | 0.09 | 0.52 | 0.15 | 0.67 | 0.21 | 0.64 | 0.17 |
| wavlm | 0.10 | 0.10 | 0.56 | 0.15 | 0.77 | 0.15 | 0.80 | 0.12 |
| wavlm_stereo | 0.10 | 0.10 | 0.49 | 0.12 | 0.79 | 0.15 | 0.80 | 0.12 |

## Test split (4 songs), Level 1

| features | macro | single | chorus | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape | chorus_borderline | quiet_adt | quiet_real | silence_fa |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cosacorr | 0.65 | 0.41 | 0.68 | 0.72 | 0.79 | 0.81 | 0.52 | 0.00 | 0.68 | 0.69 | 0.63 | 0.61 | 0.32 |
| hand_mono | 0.68 | 0.43 | 0.71 | 0.82 | 0.86 | 0.89 | 0.30 | 0.00 | 0.75 | 0.73 | 0.67 | 0.92 | 0.35 |
| hand_stereo | 0.69 | 0.40 | 0.69 | 0.80 | 0.86 | 0.87 | 0.39 | 0.00 | 0.75 | 0.77 | 0.67 | 0.70 | 0.36 |
| wavlm | 0.78 | 0.13 | 0.69 | 0.91 | 0.91 | 0.92 | 0.52 | 0.00 | 0.77 | 0.84 | 0.42 | 0.74 | 0.29 |
| wavlm_echo | 0.78 | 0.13 | 0.68 | 0.90 | 0.91 | 0.91 | 0.52 | 0.00 | 0.76 | 0.82 | 0.42 | 0.74 | 0.28 |
| wavlm_stereo | 0.78 | 0.13 | 0.65 | 0.91 | 0.88 | 0.91 | 0.52 | 0.00 | 0.79 | 0.82 | 0.43 | 0.79 | 0.26 |

## Test split, Level 2

| features | macro | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape |
|---|---|---|---|---|---|---|---|
| cosacorr | 0.46 | 0.67 | 0.72 | 0.77 | 0.87 | 1.00 | 0.60 |
| hand_mono | 0.57 | 0.56 | 0.49 | 0.74 | 0.61 | 1.00 | 0.38 |
| hand_stereo | 0.59 | 0.57 | 0.38 | 0.72 | 0.83 | 1.00 | 0.39 |
| wavlm | 0.59 | 0.47 | 0.47 | 0.72 | 0.91 | 1.00 | 0.47 |
| wavlm_echo | 0.61 | 0.47 | 0.44 | 0.74 | 0.83 | 1.00 | 0.44 |
| wavlm_stereo | 0.64 | 0.43 | 0.38 | 0.73 | 0.83 | 1.00 | 0.44 |

## Val vs test macro

| features | split | macro | level |
|---|---|---|---|
| cosacorr | val | 0.60 | L1 |
| cosacorr | test | 0.65 | L1 |
| hand_mono | val | 0.64 | L1 |
| hand_mono | test | 0.68 | L1 |
| hand_stereo | val | 0.64 | L1 |
| hand_stereo | test | 0.69 | L1 |
| wavlm | val | 0.76 | L1 |
| wavlm | test | 0.78 | L1 |
| wavlm_echo | val | 0.76 | L1 |
| wavlm_echo | test | 0.78 | L1 |
| wavlm_stereo | val | 0.76 | L1 |
| wavlm_stereo | test | 0.78 | L1 |
| cosacorr | val | 0.63 | L2 |
| cosacorr | test | 0.46 | L2 |
| hand_mono | val | 0.58 | L2 |
| hand_mono | test | 0.57 | L2 |
| hand_stereo | val | 0.62 | L2 |
| hand_stereo | test | 0.59 | L2 |
| wavlm | val | 0.65 | L2 |
| wavlm | test | 0.59 | L2 |
| wavlm_echo | val | 0.66 | L2 |
| wavlm_echo | test | 0.61 | L2 |
| wavlm_stereo | val | 0.66 | L2 |
| wavlm_stereo | test | 0.64 | L2 |

## Cascade, test, hand_mono (rows = truth, row-normalised)

| truth | 1 take + plugin | 2+ takes | not doubled |
|---|---|---|---|
| 1 take + plugin | 0.36 | 0.47 | 0.17 |
| 2+ takes | 0.21 | 0.66 | 0.13 |
| not doubled | 0.19 | 0.31 | 0.51 |

## Cascade, test, wavlm (rows = truth, row-normalised)

| truth | 1 take + plugin | 2+ takes | not doubled |
|---|---|---|---|
| 1 take + plugin | 0.48 | 0.43 | 0.09 |
| 2+ takes | 0.25 | 0.65 | 0.10 |
| not doubled | 0.11 | 0.16 | 0.73 |

## Cascade, test, wavlm_stereo (rows = truth, row-normalised)

| truth | 1 take + plugin | 2+ takes | not doubled |
|---|---|---|---|
| 1 take + plugin | 0.53 | 0.38 | 0.09 |
| 2+ takes | 0.24 | 0.64 | 0.11 |
| not doubled | 0.11 | 0.14 | 0.74 |

## Level 1 by stereo pan mode (test, share predicted 'sounds doubled')

| pan_mode | group | cosacorr | hand_mono | hand_stereo | wavlm | wavlm_echo | wavlm_stereo |
|---|---|---|---|---|---|---|---|
| center | single | 0.41 | 0.42 | 0.39 | 0.11 | 0.10 | 0.11 |
| main_center | adt | 0.66 | 0.80 | 0.86 | 0.94 | 0.94 | 0.95 |
| main_center | adt_tape | 0.52 | 0.53 | 0.62 | 0.64 | 0.63 | 0.66 |
| main_center | quiet_adt | 0.67 | 0.61 | 0.62 | 0.34 | 0.34 | 0.35 |
| main_center | quiet_real | 0.68 | 0.89 | 1.00 | 0.74 | 0.74 | 0.74 |
| main_center | real_unison | 0.70 | 0.85 | 0.94 | 0.90 | 0.90 | 0.92 |
| main_center | single | 0.43 | 0.38 | 0.36 | 0.26 | 0.24 | 0.29 |
| pair | adt_pair | 0.79 | 0.86 | 0.86 | 0.91 | 0.91 | 0.88 |
| pair | quiet_adt | 0.60 | 0.72 | 0.70 | 0.44 | 0.43 | 0.42 |
| pair | single | 0.44 | 0.39 | 0.47 | 0.18 | 0.19 | 0.21 |
| split_backing | adt | 0.64 | 0.78 | 0.90 | 0.97 | 0.93 | 0.97 |
| split_backing | adt_tape | 0.81 | 0.92 | 0.97 | 0.83 | 0.82 | 0.83 |
| split_backing | real_octave | 0.33 | 0.42 | 0.75 | 1.00 | 1.00 | 1.00 |
| split_backing | real_unison | 1.00 | 0.99 | 1.00 | 0.94 | 0.94 | 0.88 |
| split_backing | single | 0.35 | 0.53 | 0.66 | 0.18 | 0.18 | 0.25 |
| stacked | adt | 0.76 | 0.83 | 0.76 | 0.89 | 0.89 | 0.89 |
| stacked | adt_tape | 0.70 | 0.77 | 0.70 | 0.80 | 0.80 | 0.83 |
| stacked | chorus | 0.70 | 0.80 | 0.65 | 0.82 | 0.81 | 0.82 |
| stacked | chorus_borderline | 0.68 | 0.78 | 0.76 | 0.91 | 0.91 | 0.92 |
| stacked | quiet_adt | 0.62 | 0.68 | 0.68 | 0.43 | 0.44 | 0.46 |
| stacked | quiet_real | 0.60 | 0.93 | 0.66 | 0.74 | 0.74 | 0.80 |
| stacked | real_octave | 0.73 | 0.18 | 0.00 | 0.00 | 0.00 | 0.00 |
| stacked | real_unclear | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| stacked | real_unison | 0.82 | 0.90 | 0.83 | 0.92 | 0.91 | 0.90 |
| stacked | single | 0.47 | 0.46 | 0.45 | 0.17 | 0.18 | 0.18 |
| wide | chorus | 0.66 | 0.67 | 0.71 | 0.63 | 0.61 | 0.56 |
| wide | chorus_borderline | 0.69 | 0.72 | 0.77 | 0.80 | 0.79 | 0.78 |
| wide | single | 0.36 | 0.40 | 0.39 | 0.12 | 0.12 | 0.13 |

## Level 1 detection vs layer level (test; -18..-12 dB is the borderline quiet band)

| level_bin | group | cosacorr | hand_mono | hand_stereo | wavlm | wavlm_echo | wavlm_stereo |
|---|---|---|---|---|---|---|---|
| [-18.0, -15.0) | adt | 0.63 | 0.67 | 0.68 | 0.40 | 0.40 | 0.44 |
| [-18.0, -15.0) | real | 0.36 | 0.96 | 0.68 | 0.67 | 0.67 | 0.75 |
| [-15.0, -12.0) | adt | 0.63 | 0.68 | 0.67 | 0.45 | 0.44 | 0.43 |
| [-15.0, -12.0) | real | 0.84 | 0.89 | 0.72 | 0.80 | 0.80 | 0.83 |
| [-12.0, -9.0) | adt | 0.52 | 0.73 | 0.72 | 0.79 | 0.77 | 0.80 |
| [-12.0, -9.0) | real | 0.60 | 0.86 | 0.89 | 0.91 | 0.88 | 0.90 |
| [-9.0, -6.0) | adt | 0.78 | 0.78 | 0.75 | 0.88 | 0.88 | 0.87 |
| [-9.0, -6.0) | real | 0.80 | 0.88 | 0.86 | 0.91 | 0.91 | 0.89 |
| [-6.0, -3.0) | adt | 0.82 | 0.88 | 0.85 | 0.96 | 0.96 | 0.96 |
| [-6.0, -3.0) | real | 0.83 | 0.87 | 0.83 | 0.90 | 0.90 | 0.89 |
| [-3.0, 1.5) | adt | 0.77 | 0.88 | 0.89 | 0.97 | 0.97 | 0.96 |
| [-3.0, 1.5) | real | 0.88 | 0.95 | 0.94 | 0.96 | 0.94 | 0.95 |

## Single false alarms vs the take's leakage (test; leak = level while silent vs singing)

| leak_bin | mean | size | features |
|---|---|---|---|
| (-100, -40] | 0.63 | 657 | cosacorr |
| (-40, -30] | 0.47 | 3802 | cosacorr |
| (-30, -25] | 0.27 | 2018 | cosacorr |
| (-25, -20] | 0.40 | 1990 | cosacorr |
| (-20, 0] | 0.35 | 553 | cosacorr |
| (-100, -40] | 0.45 | 657 | hand_mono |
| (-40, -30] | 0.38 | 3802 | hand_mono |
| (-30, -25] | 0.40 | 2018 | hand_mono |
| (-25, -20] | 0.54 | 1990 | hand_mono |
| (-20, 0] | 0.41 | 553 | hand_mono |
| (-100, -40] | 0.41 | 657 | hand_stereo |
| (-40, -30] | 0.39 | 3802 | hand_stereo |
| (-30, -25] | 0.36 | 2018 | hand_stereo |
| (-25, -20] | 0.50 | 1990 | hand_stereo |
| (-20, 0] | 0.34 | 553 | hand_stereo |
| (-100, -40] | 0.14 | 657 | wavlm |
| (-40, -30] | 0.07 | 3802 | wavlm |
| (-30, -25] | 0.12 | 2018 | wavlm |
| (-25, -20] | 0.20 | 1990 | wavlm |
| (-20, 0] | 0.32 | 553 | wavlm |
| (-100, -40] | 0.13 | 657 | wavlm_echo |
| (-40, -30] | 0.07 | 3802 | wavlm_echo |
| (-30, -25] | 0.13 | 2018 | wavlm_echo |
| (-25, -20] | 0.20 | 1990 | wavlm_echo |
| (-20, 0] | 0.31 | 553 | wavlm_echo |
| (-100, -40] | 0.12 | 657 | wavlm_stereo |
| (-40, -30] | 0.07 | 3802 | wavlm_stereo |
| (-30, -25] | 0.13 | 2018 | wavlm_stereo |
| (-25, -20] | 0.21 | 1990 | wavlm_stereo |
| (-20, 0] | 0.32 | 553 | wavlm_stereo |

## Selected settings

| features | C_L1 | C_L2 | val_macro_L1 | val_macro_L2 |
|---|---|---|---|---|
| cosacorr | 0.010 | 0.010 | 0.603 | 0.631 |
| hand_mono | 0.100 | 0.001 | 0.638 | 0.580 |
| hand_stereo | 1.000 | 0.001 | 0.639 | 0.620 |
| wavlm | 0.001 | 1.000 | 0.762 | 0.649 |
| wavlm_echo | 0.001 | 0.100 | 0.759 | 0.663 |
| wavlm_stereo | 0.001 | 0.100 | 0.760 | 0.664 |
