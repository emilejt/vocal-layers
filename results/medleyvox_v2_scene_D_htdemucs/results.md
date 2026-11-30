# Baselines with hierarchical labels (realistic scene, rung D_htdemucs)

Level 1: does it sound doubled (ADT + real doubles) vs not (single + chorus). Level 2, on truly doubled windows: 2+ recorded takes vs 1 take + plugin. Numbers are shares of windows; for single / chorus (Level 1) and ADT (Level 2) lower is better, for the doubles higher is better. 'macro' = mean correct rate over the main conditions (single, chorus, adt, adt_pair, real_unison; octave/unclear are too small), so it does not depend on how much of each condition the data has. Tape-style ADT is never trained on. Borderline (intense chorus, quiet doubles) is never trained on.

## Headline: leave-one-song-out, Level 1 = share predicted 'sounds doubled'

| features | macro | single | chorus | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape | chorus_borderline | quiet_adt | quiet_real | silence_fa |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wavlm | 0.76 | 0.08 | 0.53 | 0.77 | 0.84 | 0.79 | 0.63 | 0.00 | 0.67 | 0.72 | 0.31 | 0.40 | 0.34 |
| hand_mono | 0.64 | 0.26 | 0.50 | 0.65 | 0.69 | 0.64 | 0.46 | 0.40 | 0.61 | 0.67 | 0.45 | 0.55 | 0.36 |
| wavlm_stereo | 0.76 | 0.08 | 0.48 | 0.78 | 0.81 | 0.79 | 0.64 | 0.00 | 0.68 | 0.67 | 0.32 | 0.40 | 0.36 |

## Leave-one-song-out, Level 2 = share predicted '2+ takes' (on truly doubled windows)

| features | macro | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape |
|---|---|---|---|---|---|---|---|
| wavlm | 0.67 | 0.25 | 0.17 | 0.43 | 0.32 | 0.46 | 0.29 |
| hand_mono | 0.60 | 0.37 | 0.32 | 0.48 | 0.56 | 0.92 | 0.25 |
| wavlm_stereo | 0.68 | 0.25 | 0.13 | 0.43 | 0.31 | 0.46 | 0.29 |

Per-song spread (mean and sd over held-out songs, Level 1):

| features | single_mean | single_std | chorus_mean | chorus_std | real_unison_mean | real_unison_std | adt_mean | adt_std |
|---|---|---|---|---|---|---|---|---|
| hand_mono | 0.25 | 0.10 | 0.50 | 0.15 | 0.68 | 0.19 | 0.65 | 0.18 |
| wavlm | 0.09 | 0.10 | 0.55 | 0.11 | 0.77 | 0.20 | 0.77 | 0.14 |
| wavlm_stereo | 0.10 | 0.11 | 0.50 | 0.10 | 0.77 | 0.14 | 0.78 | 0.13 |

## Test split (4 songs), Level 1

| features | macro | single | chorus | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape | chorus_borderline | quiet_adt | quiet_real | silence_fa |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cosacorr | 0.64 | 0.42 | 0.68 | 0.72 | 0.77 | 0.79 | 0.48 | 0.00 | 0.71 | 0.67 | 0.63 | 0.60 | 0.30 |
| hand_mono | 0.68 | 0.42 | 0.68 | 0.80 | 0.83 | 0.86 | 0.57 | 0.00 | 0.74 | 0.72 | 0.64 | 0.79 | 0.35 |
| hand_stereo | 0.68 | 0.40 | 0.71 | 0.81 | 0.86 | 0.83 | 0.61 | 0.00 | 0.74 | 0.78 | 0.65 | 0.73 | 0.36 |
| wavlm | 0.78 | 0.07 | 0.62 | 0.83 | 0.91 | 0.85 | 0.52 | 0.00 | 0.71 | 0.82 | 0.37 | 0.44 | 0.27 |
| wavlm_echo | 0.78 | 0.07 | 0.62 | 0.83 | 0.92 | 0.85 | 0.52 | 0.00 | 0.71 | 0.83 | 0.37 | 0.43 | 0.27 |
| wavlm_stereo | 0.78 | 0.07 | 0.58 | 0.83 | 0.89 | 0.85 | 0.52 | 0.00 | 0.70 | 0.79 | 0.37 | 0.46 | 0.29 |

## Test split, Level 2

| features | macro | adt | adt_pair | real_unison | real_octave | real_unclear | adt_tape |
|---|---|---|---|---|---|---|---|
| cosacorr | 0.46 | 0.67 | 0.71 | 0.76 | 0.87 | 0.70 | 0.61 |
| hand_mono | 0.58 | 0.52 | 0.46 | 0.70 | 0.52 | 1.00 | 0.36 |
| hand_stereo | 0.60 | 0.55 | 0.39 | 0.73 | 0.74 | 1.00 | 0.34 |
| wavlm | 0.66 | 0.42 | 0.31 | 0.70 | 0.78 | 1.00 | 0.43 |
| wavlm_echo | 0.67 | 0.42 | 0.32 | 0.74 | 0.91 | 1.00 | 0.42 |
| wavlm_stereo | 0.66 | 0.41 | 0.30 | 0.69 | 0.83 | 1.00 | 0.41 |

## Val vs test macro

| features | split | macro | level |
|---|---|---|---|
| cosacorr | val | 0.59 | L1 |
| cosacorr | test | 0.64 | L1 |
| hand_mono | val | 0.61 | L1 |
| hand_mono | test | 0.68 | L1 |
| hand_stereo | val | 0.62 | L1 |
| hand_stereo | test | 0.68 | L1 |
| wavlm | val | 0.73 | L1 |
| wavlm | test | 0.78 | L1 |
| wavlm_echo | val | 0.73 | L1 |
| wavlm_echo | test | 0.78 | L1 |
| wavlm_stereo | val | 0.73 | L1 |
| wavlm_stereo | test | 0.78 | L1 |
| cosacorr | val | 0.64 | L2 |
| cosacorr | test | 0.46 | L2 |
| hand_mono | val | 0.58 | L2 |
| hand_mono | test | 0.58 | L2 |
| hand_stereo | val | 0.61 | L2 |
| hand_stereo | test | 0.60 | L2 |
| wavlm | val | 0.67 | L2 |
| wavlm | test | 0.66 | L2 |
| wavlm_echo | val | 0.68 | L2 |
| wavlm_echo | test | 0.67 | L2 |
| wavlm_stereo | val | 0.66 | L2 |
| wavlm_stereo | test | 0.66 | L2 |

## Cascade, test, hand_mono (rows = truth, row-normalised)

| truth | 1 take + plugin | 2+ takes | not doubled |
|---|---|---|---|
| 1 take + plugin | 0.38 | 0.42 | 0.19 |
| 2+ takes | 0.23 | 0.62 | 0.15 |
| not doubled | 0.17 | 0.31 | 0.52 |

## Cascade, test, wavlm (rows = truth, row-normalised)

| truth | 1 take + plugin | 2+ takes | not doubled |
|---|---|---|---|
| 1 take + plugin | 0.52 | 0.33 | 0.15 |
| 2+ takes | 0.25 | 0.59 | 0.16 |
| not doubled | 0.09 | 0.12 | 0.80 |

## Cascade, test, wavlm_stereo (rows = truth, row-normalised)

| truth | 1 take + plugin | 2+ takes | not doubled |
|---|---|---|---|
| 1 take + plugin | 0.52 | 0.32 | 0.16 |
| 2+ takes | 0.25 | 0.58 | 0.17 |
| not doubled | 0.08 | 0.11 | 0.81 |

## Level 1 by stereo pan mode (test, share predicted 'sounds doubled')

| pan_mode | group | cosacorr | hand_mono | hand_stereo | wavlm | wavlm_echo | wavlm_stereo |
|---|---|---|---|---|---|---|---|
| center | single | 0.42 | 0.41 | 0.38 | 0.06 | 0.06 | 0.06 |
| main_center | adt | 0.67 | 0.73 | 0.81 | 0.83 | 0.83 | 0.82 |
| main_center | adt_tape | 0.53 | 0.56 | 0.60 | 0.55 | 0.55 | 0.54 |
| main_center | quiet_adt | 0.61 | 0.60 | 0.65 | 0.44 | 0.44 | 0.44 |
| main_center | quiet_real | 0.68 | 1.00 | 1.00 | 0.32 | 0.37 | 0.32 |
| main_center | real_unison | 0.66 | 0.76 | 0.81 | 0.79 | 0.78 | 0.78 |
| main_center | single | 0.40 | 0.37 | 0.33 | 0.05 | 0.05 | 0.05 |
| pair | adt_pair | 0.77 | 0.83 | 0.86 | 0.91 | 0.92 | 0.89 |
| pair | quiet_adt | 0.59 | 0.66 | 0.61 | 0.46 | 0.46 | 0.42 |
| pair | single | 0.43 | 0.35 | 0.31 | 0.14 | 0.14 | 0.15 |
| split_backing | adt | 0.65 | 0.73 | 0.82 | 0.93 | 0.92 | 0.91 |
| split_backing | adt_tape | 0.88 | 0.92 | 0.96 | 0.84 | 0.84 | 0.79 |
| split_backing | real_octave | 0.50 | 0.67 | 0.83 | 1.00 | 1.00 | 1.00 |
| split_backing | real_unison | 0.97 | 0.96 | 1.00 | 1.00 | 0.97 | 0.88 |
| split_backing | single | 0.34 | 0.36 | 0.53 | 0.29 | 0.29 | 0.25 |
| stacked | adt | 0.75 | 0.83 | 0.80 | 0.81 | 0.81 | 0.82 |
| stacked | adt_tape | 0.70 | 0.74 | 0.70 | 0.72 | 0.72 | 0.73 |
| stacked | chorus | 0.69 | 0.74 | 0.69 | 0.71 | 0.70 | 0.72 |
| stacked | chorus_borderline | 0.66 | 0.71 | 0.72 | 0.94 | 0.94 | 0.95 |
| stacked | quiet_adt | 0.64 | 0.65 | 0.65 | 0.33 | 0.33 | 0.34 |
| stacked | quiet_real | 0.58 | 0.76 | 0.69 | 0.46 | 0.44 | 0.47 |
| stacked | real_octave | 0.45 | 0.45 | 0.36 | 0.00 | 0.00 | 0.00 |
| stacked | real_unclear | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| stacked | real_unison | 0.82 | 0.89 | 0.82 | 0.86 | 0.87 | 0.87 |
| stacked | single | 0.47 | 0.48 | 0.46 | 0.09 | 0.08 | 0.08 |
| wide | chorus | 0.67 | 0.65 | 0.72 | 0.58 | 0.58 | 0.51 |
| wide | chorus_borderline | 0.67 | 0.72 | 0.80 | 0.76 | 0.78 | 0.73 |
| wide | single | 0.35 | 0.38 | 0.38 | 0.04 | 0.04 | 0.04 |

## Level 1 detection vs layer level (test; -18..-12 dB is the borderline quiet band)

| level_bin | group | cosacorr | hand_mono | hand_stereo | wavlm | wavlm_echo | wavlm_stereo |
|---|---|---|---|---|---|---|---|
| [-18.0, -15.0) | adt | 0.65 | 0.63 | 0.65 | 0.27 | 0.27 | 0.28 |
| [-18.0, -15.0) | real | 0.33 | 0.77 | 0.72 | 0.17 | 0.19 | 0.17 |
| [-15.0, -12.0) | adt | 0.60 | 0.66 | 0.64 | 0.50 | 0.50 | 0.49 |
| [-15.0, -12.0) | real | 0.84 | 0.80 | 0.74 | 0.69 | 0.65 | 0.72 |
| [-12.0, -9.0) | adt | 0.53 | 0.73 | 0.75 | 0.62 | 0.62 | 0.62 |
| [-12.0, -9.0) | real | 0.49 | 0.75 | 0.66 | 0.61 | 0.61 | 0.65 |
| [-9.0, -6.0) | adt | 0.77 | 0.78 | 0.77 | 0.83 | 0.83 | 0.84 |
| [-9.0, -6.0) | real | 0.77 | 0.83 | 0.84 | 0.81 | 0.80 | 0.80 |
| [-6.0, -3.0) | adt | 0.81 | 0.86 | 0.87 | 0.94 | 0.95 | 0.93 |
| [-6.0, -3.0) | real | 0.83 | 0.86 | 0.79 | 0.93 | 0.93 | 0.93 |
| [-3.0, 1.5) | adt | 0.76 | 0.84 | 0.86 | 0.93 | 0.93 | 0.91 |
| [-3.0, 1.5) | real | 0.90 | 0.96 | 0.97 | 0.91 | 0.90 | 0.87 |

## Single false alarms vs the take's leakage (test; leak = level while silent vs singing)

| leak_bin | mean | size | features |
|---|---|---|---|
| (-100, -40] | 0.61 | 657 | cosacorr |
| (-40, -30] | 0.46 | 3802 | cosacorr |
| (-30, -25] | 0.28 | 2018 | cosacorr |
| (-25, -20] | 0.42 | 1990 | cosacorr |
| (-20, 0] | 0.38 | 553 | cosacorr |
| (-100, -40] | 0.39 | 657 | hand_mono |
| (-40, -30] | 0.37 | 3802 | hand_mono |
| (-30, -25] | 0.42 | 2018 | hand_mono |
| (-25, -20] | 0.52 | 1990 | hand_mono |
| (-20, 0] | 0.39 | 553 | hand_mono |
| (-100, -40] | 0.39 | 657 | hand_stereo |
| (-40, -30] | 0.36 | 3802 | hand_stereo |
| (-30, -25] | 0.41 | 2018 | hand_stereo |
| (-25, -20] | 0.48 | 1990 | hand_stereo |
| (-20, 0] | 0.33 | 553 | hand_stereo |
| (-100, -40] | 0.08 | 657 | wavlm |
| (-40, -30] | 0.05 | 3802 | wavlm |
| (-30, -25] | 0.11 | 2018 | wavlm |
| (-25, -20] | 0.05 | 1990 | wavlm |
| (-20, 0] | 0.09 | 553 | wavlm |
| (-100, -40] | 0.08 | 657 | wavlm_echo |
| (-40, -30] | 0.05 | 3802 | wavlm_echo |
| (-30, -25] | 0.11 | 2018 | wavlm_echo |
| (-25, -20] | 0.05 | 1990 | wavlm_echo |
| (-20, 0] | 0.09 | 553 | wavlm_echo |
| (-100, -40] | 0.08 | 657 | wavlm_stereo |
| (-40, -30] | 0.05 | 3802 | wavlm_stereo |
| (-30, -25] | 0.11 | 2018 | wavlm_stereo |
| (-25, -20] | 0.05 | 1990 | wavlm_stereo |
| (-20, 0] | 0.09 | 553 | wavlm_stereo |

## Selected settings

| features | C_L1 | C_L2 | val_macro_L1 | val_macro_L2 |
|---|---|---|---|---|
| cosacorr | 0.010 | 0.010 | 0.590 | 0.637 |
| hand_mono | 0.100 | 0.001 | 0.606 | 0.574 |
| hand_stereo | 1.000 | 0.001 | 0.623 | 0.614 |
| wavlm | 0.001 | 1.000 | 0.726 | 0.668 |
| wavlm_echo | 0.001 | 1.000 | 0.728 | 0.681 |
| wavlm_stereo | 0.001 | 1.000 | 0.730 | 0.661 |
