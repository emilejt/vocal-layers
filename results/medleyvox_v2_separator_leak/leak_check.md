# Separator training-data check (medleyvox_v2)

Written 2026-11-30 by scripts/5_evaluate/separator_leak.py from the frozen results in results/.

Leaked = in MUSDB18 (train split, MedleyDB part): CelestialShore_DieForUs, FacesOnFilm_WaitingForGa, HeladoNegro_MitadDelMundo, Meaxic_TakeAStep, NightPanther_Fire.
Other = the remaining 11 leave-one-song-out songs, not in MUSDB18 (not necessarily unheard: HT-Demucs was also trained on unidentified songs, and RoFormer's training data is unknown).

C -> D gain in per-song macro (WavLM, Level 1, leave-one-song-out); difference = leaked - other [95% CI, 5000 bootstrap resamples within each group].

| separator | detector | leaked songs | other songs | difference [95% CI] | D macro: other / all |
|---|---|---|---|---|---|
| RoFormer | retrained | +0.118 | +0.098 | +0.019 [-0.041, +0.085] | 0.747 / 0.750 |
| HT-Demucs | retrained | +0.111 | +0.095 | +0.017 [-0.048, +0.085] | 0.743 / 0.745 |
| RoFormer | clean-trained | +0.109 | +0.106 | +0.003 [-0.048, +0.059] | 0.746 / 0.745 |
| HT-Demucs | clean-trained | +0.069 | +0.057 | +0.012 [-0.051, +0.083] | 0.696 / 0.698 |

Bound (RoFormer, retrained): if the leaked songs gained the CI's upper end (+0.085) more than clean songs, the 16-song mean is lifted by at most 5/16 x 0.085 = 0.026.
