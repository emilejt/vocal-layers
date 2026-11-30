# Realistic-scene ladder (medleyvox_v2)

A = clean v1 | B = + DiffVox vocal chain | C = B + MoisesDB accompaniment | D_* = C, then the vocal stem (Mel-Band RoFormer / HT-Demucs). Same examples, windows and labels on every rung.
clean-trained = the rung A detector tested on the rung; retrained = trained and tested on the rung.
Level 1 = share called 'sounds doubled' (single / chorus / silence_fa: lower is better). Level 2 = share called '2+ takes' on truly doubled windows (adt: lower is better).

## wavlm: Level 1, leave-one-song-out pooled

| rung | train | macro | single | chorus | adt | adt_pair | real_unison | real_octave | adt_tape | chorus_borderline | quiet_adt | quiet_real | silence_fa |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | - | 0.79 | 0.08 | 0.46 | 0.83 | 0.90 | 0.79 | 0.63 | 0.72 | 0.73 | 0.24 | 0.29 | 0.35 |
| B | clean-trained | 0.75 | 0.28 | 0.76 | 0.92 | 0.95 | 0.94 | 0.91 | 0.87 | 0.85 | 0.69 | 0.62 | 0.57 |
| B | retrained | 0.78 | 0.07 | 0.41 | 0.79 | 0.83 | 0.78 | 0.58 | 0.66 | 0.57 | 0.32 | 0.36 | 0.35 |
| C | clean-trained | 0.63 | 0.37 | 0.56 | 0.69 | 0.71 | 0.71 | 0.50 | 0.59 | 0.68 | 0.55 | 0.55 | 0.38 |
| C | retrained | 0.65 | 0.20 | 0.50 | 0.64 | 0.66 | 0.64 | 0.43 | 0.54 | 0.53 | 0.35 | 0.48 | 0.24 |
| D_melroformer | clean-trained | 0.75 | 0.21 | 0.69 | 0.88 | 0.90 | 0.90 | 0.88 | 0.83 | 0.82 | 0.60 | 0.60 | 0.40 |
| D_melroformer | retrained | 0.76 | 0.08 | 0.52 | 0.79 | 0.84 | 0.75 | 0.52 | 0.71 | 0.74 | 0.28 | 0.38 | 0.31 |
| D_htdemucs | clean-trained | 0.72 | 0.33 | 0.77 | 0.87 | 0.92 | 0.92 | 0.90 | 0.84 | 0.86 | 0.69 | 0.60 | 0.47 |
| D_htdemucs | retrained | 0.76 | 0.08 | 0.53 | 0.77 | 0.84 | 0.79 | 0.63 | 0.67 | 0.72 | 0.31 | 0.40 | 0.34 |

## wavlm: Level 2, leave-one-song-out pooled

| rung | train | macro | adt | adt_pair | real_unison | adt_tape |
|---|---|---|---|---|---|---|
| A | - | 0.72 | 0.23 | 0.15 | 0.53 | 0.25 |
| B | clean-trained | 0.64 | 0.38 | 0.25 | 0.55 | 0.39 |
| B | retrained | 0.70 | 0.22 | 0.15 | 0.46 | 0.28 |
| C | clean-trained | 0.63 | 0.25 | 0.27 | 0.42 | 0.30 |
| C | retrained | 0.53 | 0.33 | 0.37 | 0.29 | 0.30 |
| D_melroformer | clean-trained | 0.67 | 0.33 | 0.18 | 0.52 | 0.34 |
| D_melroformer | retrained | 0.66 | 0.28 | 0.23 | 0.49 | 0.30 |
| D_htdemucs | clean-trained | 0.62 | 0.34 | 0.27 | 0.47 | 0.35 |
| D_htdemucs | retrained | 0.67 | 0.25 | 0.17 | 0.43 | 0.29 |

## wavlm_stereo: Level 1, leave-one-song-out pooled

| rung | train | macro | single | chorus | adt | adt_pair | real_unison | real_octave | adt_tape | chorus_borderline | quiet_adt | quiet_real | silence_fa |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | - | 0.80 | 0.08 | 0.45 | 0.83 | 0.89 | 0.79 | 0.64 | 0.74 | 0.70 | 0.26 | 0.29 | 0.36 |
| B | clean-trained | 0.76 | 0.30 | 0.74 | 0.94 | 0.95 | 0.95 | 0.90 | 0.89 | 0.82 | 0.72 | 0.66 | 0.59 |
| B | retrained | 0.80 | 0.07 | 0.36 | 0.82 | 0.80 | 0.81 | 0.57 | 0.69 | 0.48 | 0.35 | 0.36 | 0.34 |
| C | clean-trained | 0.64 | 0.43 | 0.59 | 0.74 | 0.71 | 0.75 | 0.60 | 0.64 | 0.71 | 0.64 | 0.60 | 0.41 |
| C | retrained | 0.66 | 0.19 | 0.49 | 0.66 | 0.65 | 0.66 | 0.47 | 0.54 | 0.52 | 0.34 | 0.50 | 0.24 |
| D_melroformer | clean-trained | 0.76 | 0.25 | 0.69 | 0.91 | 0.90 | 0.93 | 0.89 | 0.86 | 0.82 | 0.66 | 0.65 | 0.42 |
| D_melroformer | retrained | 0.77 | 0.08 | 0.45 | 0.81 | 0.83 | 0.77 | 0.61 | 0.72 | 0.68 | 0.28 | 0.40 | 0.30 |
| D_htdemucs | clean-trained | 0.72 | 0.38 | 0.76 | 0.89 | 0.91 | 0.93 | 0.91 | 0.87 | 0.85 | 0.74 | 0.67 | 0.50 |
| D_htdemucs | retrained | 0.76 | 0.08 | 0.48 | 0.78 | 0.81 | 0.79 | 0.64 | 0.68 | 0.67 | 0.32 | 0.40 | 0.36 |

## wavlm_stereo: Level 2, leave-one-song-out pooled

| rung | train | macro | adt | adt_pair | real_unison | adt_tape |
|---|---|---|---|---|---|---|
| A | - | 0.73 | 0.23 | 0.10 | 0.54 | 0.23 |
| B | clean-trained | 0.67 | 0.32 | 0.18 | 0.51 | 0.30 |
| B | retrained | 0.71 | 0.23 | 0.13 | 0.49 | 0.25 |
| C | clean-trained | 0.64 | 0.26 | 0.25 | 0.42 | 0.27 |
| C | retrained | 0.54 | 0.34 | 0.33 | 0.28 | 0.28 |
| D_melroformer | clean-trained | 0.68 | 0.31 | 0.16 | 0.51 | 0.31 |
| D_melroformer | retrained | 0.69 | 0.28 | 0.15 | 0.49 | 0.28 |
| D_htdemucs | clean-trained | 0.64 | 0.30 | 0.22 | 0.45 | 0.29 |
| D_htdemucs | retrained | 0.68 | 0.25 | 0.13 | 0.43 | 0.29 |

## hand_mono: Level 1, leave-one-song-out pooled

| rung | train | macro | single | chorus | adt | adt_pair | real_unison | real_octave | adt_tape | chorus_borderline | quiet_adt | quiet_real | silence_fa |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | - | 0.64 | 0.29 | 0.46 | 0.67 | 0.68 | 0.63 | 0.53 | 0.68 | 0.62 | 0.40 | 0.31 | 0.42 |
| B | clean-trained | 0.64 | 0.72 | 0.82 | 0.91 | 0.88 | 0.93 | 0.82 | 0.91 | 0.90 | 0.83 | 0.82 | 0.63 |
| B | retrained | 0.65 | 0.30 | 0.48 | 0.70 | 0.71 | 0.62 | 0.55 | 0.65 | 0.58 | 0.49 | 0.54 | 0.47 |
| C | clean-trained | 0.60 | 0.92 | 0.92 | 0.95 | 0.90 | 0.96 | 0.93 | 0.94 | 0.96 | 0.91 | 0.90 | 0.90 |
| C | retrained | 0.54 | 0.41 | 0.48 | 0.54 | 0.57 | 0.50 | 0.38 | 0.58 | 0.51 | 0.49 | 0.51 | 0.18 |
| D_melroformer | clean-trained | 0.64 | 0.54 | 0.70 | 0.80 | 0.80 | 0.84 | 0.76 | 0.79 | 0.81 | 0.66 | 0.60 | 0.38 |
| D_melroformer | retrained | 0.65 | 0.25 | 0.51 | 0.64 | 0.71 | 0.66 | 0.54 | 0.61 | 0.63 | 0.44 | 0.53 | 0.42 |
| D_htdemucs | clean-trained | 0.63 | 0.71 | 0.84 | 0.90 | 0.90 | 0.91 | 0.77 | 0.88 | 0.90 | 0.82 | 0.86 | 0.41 |
| D_htdemucs | retrained | 0.64 | 0.26 | 0.50 | 0.65 | 0.69 | 0.64 | 0.46 | 0.61 | 0.67 | 0.45 | 0.55 | 0.36 |

## hand_mono: Level 2, leave-one-song-out pooled

| rung | train | macro | adt | adt_pair | real_unison | adt_tape |
|---|---|---|---|---|---|---|
| A | - | 0.61 | 0.36 | 0.29 | 0.50 | 0.28 |
| B | clean-trained | 0.52 | 0.64 | 0.61 | 0.81 | 0.58 |
| B | retrained | 0.64 | 0.33 | 0.30 | 0.54 | 0.31 |
| C | clean-trained | 0.41 | 0.82 | 0.84 | 0.88 | 0.72 |
| C | retrained | 0.53 | 0.44 | 0.39 | 0.41 | 0.34 |
| D_melroformer | clean-trained | 0.44 | 0.80 | 0.80 | 0.91 | 0.71 |
| D_melroformer | retrained | 0.61 | 0.37 | 0.32 | 0.51 | 0.26 |
| D_htdemucs | clean-trained | 0.44 | 0.77 | 0.77 | 0.85 | 0.65 |
| D_htdemucs | retrained | 0.60 | 0.37 | 0.32 | 0.48 | 0.25 |

## wavlm: Level 1 detection vs layer level (test split, 4 songs)

| group | level_bin | A  | B clean | B re | C clean | C re | D_melroformer clean | D_melroformer re | D_htdemucs clean | D_htdemucs re |
|---|---|---|---|---|---|---|---|---|---|---|
| adt | [-18.0, -15.0) | 0.16 | 0.74 | 0.40 | 0.68 | 0.45 | 0.69 | 0.40 | 0.78 | 0.27 |
| adt | [-15.0, -12.0) | 0.20 | 0.84 | 0.52 | 0.75 | 0.42 | 0.82 | 0.45 | 0.90 | 0.50 |
| adt | [-12.0, -9.0) | 0.61 | 0.87 | 0.71 | 0.79 | 0.59 | 0.82 | 0.79 | 0.83 | 0.62 |
| adt | [-9.0, -6.0) | 0.86 | 0.97 | 0.89 | 0.88 | 0.66 | 0.98 | 0.88 | 0.98 | 0.83 |
| adt | [-6.0, -3.0) | 0.99 | 0.99 | 0.97 | 0.92 | 0.72 | 1.00 | 0.96 | 0.99 | 0.94 |
| adt | [-3.0, 1.5) | 0.99 | 0.99 | 0.95 | 0.91 | 0.81 | 0.99 | 0.97 | 0.97 | 0.93 |
| real | [-18.0, -15.0) | 0.00 | 0.29 | 0.25 | 0.24 | 0.63 | 0.28 | 0.67 | 0.35 | 0.17 |
| real | [-15.0, -12.0) | 0.15 | 1.00 | 0.80 | 0.98 | 0.86 | 0.91 | 0.80 | 1.00 | 0.69 |
| real | [-12.0, -9.0) | 0.35 | 0.88 | 0.73 | 0.77 | 0.74 | 0.90 | 0.91 | 0.88 | 0.61 |
| real | [-9.0, -6.0) | 0.79 | 0.97 | 0.93 | 0.95 | 0.65 | 0.97 | 0.91 | 0.97 | 0.81 |
| real | [-6.0, -3.0) | 0.96 | 0.98 | 0.90 | 0.89 | 0.77 | 0.98 | 0.90 | 0.99 | 0.93 |
| real | [-3.0, 1.5) | 0.98 | 1.00 | 0.96 | 0.88 | 0.74 | 0.98 | 0.96 | 1.00 | 0.91 |
