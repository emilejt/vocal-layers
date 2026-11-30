# WavLM layer per rung (medleyvox_v2)

Written 2026-11-30 by scripts/5_evaluate/wavlm_layers.py. The layer is picked on the val split (Level 1 macro, each layer at its best C); a clean-trained run (_trainedA) uses rung A's layer. match = the recomputed val macro and C equal the frozen results.md (Selected settings, wavlm).

## Val macro (Level 1) per layer

| training rung | selected | layer 3 | layer 6 | layer 9 | layer 12 |
|---|---|---|---|---|---|
| A | 3 | 0.778 | 0.729 | 0.701 | 0.699 |
| B | 3 | 0.760 | 0.735 | 0.700 | 0.695 |
| C | 9 | 0.617 | 0.623 | 0.643 | 0.610 |
| D_melroformer | 6 | 0.761 | 0.762 | 0.740 | 0.709 |
| D_htdemucs | 3 | 0.726 | 0.726 | 0.706 | 0.688 |
| B_fader | 3 | 0.743 | 0.703 | 0.658 | 0.677 |
| C_fader | 9 | 0.585 | 0.602 | 0.627 | 0.596 |
| D_melroformer_fader | 6 | 0.734 | 0.735 | 0.722 | 0.683 |

## Frozen runs

| run | train_rung | frozen_val_macro | frozen_C | wavlm_layer | val_macro | C | match |
|---|---|---|---|---|---|---|---|
| medleyvox_v2_scene_B | B | 0.76 | 0.01 | 3 | 0.76 | 0.01 | True |
| medleyvox_v2_scene_B_fader | B_fader | 0.743 | 0.001 | 3 | 0.743 | 0.001 | True |
| medleyvox_v2_scene_B_fader_trainedA | A | 0.778 | 0.001 | 3 | 0.778 | 0.001 | True |
| medleyvox_v2_scene_B_trainedA | A | 0.778 | 0.001 | 3 | 0.778 | 0.001 | True |
| medleyvox_v2_scene_C | C | 0.643 | 0.001 | 9 | 0.643 | 0.001 | True |
| medleyvox_v2_scene_C_fader | C_fader | 0.627 | 0.001 | 9 | 0.627 | 0.001 | True |
| medleyvox_v2_scene_C_fader_trainedA | A | 0.778 | 0.001 | 3 | 0.778 | 0.001 | True |
| medleyvox_v2_scene_C_trainedA | A | 0.778 | 0.001 | 3 | 0.778 | 0.001 | True |
| medleyvox_v2_scene_D_htdemucs | D_htdemucs | 0.726 | 0.001 | 3 | 0.726 | 0.001 | True |
| medleyvox_v2_scene_D_htdemucs_trainedA | A | 0.778 | 0.001 | 3 | 0.778 | 0.001 | True |
| medleyvox_v2_scene_D_melroformer | D_melroformer | 0.762 | 0.001 | 6 | 0.762 | 0.001 | True |
| medleyvox_v2_scene_D_melroformer_fader | D_melroformer_fader | 0.735 | 0.001 | 6 | 0.735 | 0.001 | True |
| medleyvox_v2_scene_D_melroformer_trainedA | A | 0.778 | 0.001 | 3 | 0.778 | 0.001 | True |
| medleyvox_v2_v1 | A | 0.778 | 0.001 | 3 | 0.778 | 0.001 | True |
