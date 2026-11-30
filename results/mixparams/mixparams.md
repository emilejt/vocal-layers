# MixParams: vocal layers in real mixes

644 vocal tracks, 88 mixes, 13 songs; 618 tracks in 85 mixes with a lead reference. Levels in dB relative to the mix's reference lead (raw LUFS + fader; approximate).

## Calibration

- Reference lead centred in 94% of 85 mixes.
- Mixes with a named lead double: 39 of 85 (6 songs); doubles per mix: {1: 24, 2: 9, 3: 2, 5: 2, 6: 2}.
- Lead-double level vs the lead: median -9.3 dB over 70 tracks; median of the per-song medians -4.5 dB (per song below). Split into the recorded level (raw LUFS vs the lead's, median -2.9 dB) and the fader (median -3.9 dB).
- A single lead double is centred in 75% of the 24 mixes with one; with 2+ doubles, a mirrored L/R pair in 53% of 15.
- Mixes with a mirror-panned pair of layers (pan p and -p, |p| >= 30): 47 of 85.
- Backing doubles matched to their source track: 66 pairs in 19 mixes; opposite sides 91%; level vs the source: median -0.1 dB.

## Lead doubles per song

| song_name | tracks | mixes | median_rel_db |
|---|---|---|---|
| I'd Like To Know | 6 | 6 | -4.3 |
| Lolita | 5 | 5 | -1.1 |
| Not Alone | 17 | 8 | -18.3 |
| Red To Blue | 7 | 7 | -4.1 |
| Under A Covered Sky | 27 | 6 | -10.3 |
| Vermont | 8 | 7 | -4.7 |

## Roles

| role | tracks | songs | mixes |
|---|---|---|---|
| bg | 315 | 11 | 71 |
| bg_double | 67 | 3 | 20 |
| gang | 48 | 1 | 12 |
| lead | 118 | 13 | 85 |
| lead_double | 70 | 6 | 39 |

## Pan buckets (|pan|, share of tracks per role)

| role | centre (0) | 1-29 | 30-69 | 70-99 | hard (100) | n |
|---|---|---|---|---|---|---|
| bg | 0.21 | 0.09 | 0.29 | 0.10 | 0.31 | 315 |
| bg_double | 0.00 | 0.06 | 0.48 | 0.13 | 0.33 | 67 |
| gang | 0.10 | 0.04 | 0.29 | 0.10 | 0.46 | 48 |
| lead | 0.84 | 0.04 | 0.08 | 0.02 | 0.03 | 118 |
| lead_double | 0.34 | 0.13 | 0.23 | 0.01 | 0.29 | 70 |

## Level relative to the lead (dB, non-reference tracks)

| role | count | mean | std | min | 10% | 25% | 50% | 75% | 90% | max | median_with_makeup |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bg | 315.0 | -4.4 | 7.0 | -25.6 | -12.5 | -8.8 | -4.7 | -0.6 | 2.7 | 29.4 | -8.1 |
| bg_double | 67.0 | -5.5 | 7.1 | -23.4 | -15.8 | -10.8 | -4.5 | -0.3 | 1.4 | 14.6 | -8.7 |
| gang | 48.0 | -8.6 | 6.1 | -18.9 | -16.0 | -11.9 | -9.3 | -5.0 | -1.2 | 7.6 | -11.8 |
| lead | 33.0 | -6.6 | 6.0 | -23.1 | -13.4 | -8.7 | -5.0 | -2.6 | -0.7 | -0.4 | -6.9 |
| lead_double | 70.0 | -9.2 | 7.6 | -25.0 | -19.5 | -15.4 | -9.3 | -3.9 | -0.4 | 7.2 | -9.3 |
