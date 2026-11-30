# v0 baseline detectors on clean vocals

Target per 1 s window (label = central 0.25 s): layered (artificial / real / octave double) vs not layered (single, chorus). Oracle VAD (silence from the labels). Quantile-normalised features + logistic regression, class-balanced; C (and WavLM layer) picked on val; probabilities median-smoothed over 3 windows; threshold 0.5.

Windows: train 28878, val 13568, test 16713.

## Test, overall (smoothed)

| features | input | C | balanced_acc | f1_layered | error_rate | miss_rate | false_alarm_rate |
|---|---|---|---|---|---|---|---|
| cosacorr | cosacorr | 1.000 | 0.629 | 0.507 | 0.449 | 0.189 | 0.553 |
| hand_mono | hand_mono | 0.001 | 0.662 | 0.533 | 0.385 | 0.231 | 0.446 |
| hand_stereo | hand_stereo | 1.000 | 0.784 | 0.681 | 0.200 | 0.254 | 0.178 |
| wavlm | wavlm_L3 | 0.001 | 0.887 | 0.815 | 0.115 | 0.110 | 0.117 |
| wavlm_stereo | wavlm_stereo | 0.010 | 0.898 | 0.845 | 0.091 | 0.128 | 0.077 |

## Test, share of windows predicted LAYERED per true condition

single and chorus should be low (false alarms), the doubles high (detections).

| features | single | chorus | double_artificial | double_real | double_octave |
|---|---|---|---|---|---|
| cosacorr | 0.492 | 0.694 | 0.792 | 0.887 | 0.488 |
| hand_mono | 0.370 | 0.622 | 0.741 | 0.870 | 0.674 |
| hand_stereo | 0.079 | 0.405 | 0.723 | 0.829 | 0.605 |
| wavlm | 0.012 | 0.359 | 0.892 | 0.886 | 0.837 |
| wavlm_stereo | 0.011 | 0.228 | 0.869 | 0.877 | 0.930 |

## Val vs test (smoothed)

| features | split | balanced_acc | error_rate |
|---|---|---|---|
| cosacorr | val | 0.638 | 0.289 |
| cosacorr | test | 0.629 | 0.449 |
| hand_mono | val | 0.657 | 0.328 |
| hand_mono | test | 0.662 | 0.385 |
| hand_stereo | val | 0.803 | 0.164 |
| hand_stereo | test | 0.784 | 0.200 |
| wavlm | val | 0.829 | 0.181 |
| wavlm | test | 0.887 | 0.115 |
| wavlm_stereo | val | 0.856 | 0.140 |
| wavlm_stereo | test | 0.898 | 0.091 |

## Effect of smoothing (test)

| features | windows | balanced_acc | error_rate |
|---|---|---|---|
| cosacorr | raw | 0.627 | 0.448 |
| cosacorr | smoothed | 0.629 | 0.449 |
| hand_mono | raw | 0.653 | 0.392 |
| hand_mono | smoothed | 0.662 | 0.385 |
| hand_stereo | raw | 0.777 | 0.209 |
| hand_stereo | smoothed | 0.784 | 0.200 |
| wavlm | raw | 0.884 | 0.117 |
| wavlm | smoothed | 0.887 | 0.115 |
| wavlm_stereo | raw | 0.893 | 0.096 |
| wavlm_stereo | smoothed | 0.898 | 0.091 |

## 4-class diagnostic, test, hand_stereo (rows = truth, row-normalised)

| truth | single | chorus | double_artificial | double_real |
|---|---|---|---|---|
| single | 0.791 | 0.110 | 0.023 | 0.076 |
| chorus | 0.169 | 0.569 | 0.072 | 0.191 |
| double_artificial | 0.191 | 0.129 | 0.297 | 0.383 |
| double_real | 0.086 | 0.117 | 0.054 | 0.742 |

## 4-class diagnostic, test, wavlm_stereo (rows = truth, row-normalised)

| truth | single | chorus | double_artificial | double_real |
|---|---|---|---|---|
| single | 0.964 | 0.024 | 0.003 | 0.009 |
| chorus | 0.031 | 0.782 | 0.097 | 0.090 |
| double_artificial | 0.012 | 0.189 | 0.640 | 0.158 |
| double_real | 0.028 | 0.096 | 0.122 | 0.754 |

## Test, share predicted LAYERED by stereo pan mode

stacked = both voices centred (no stereo cue).

| features | pan_mode | chorus | double_artificial | double_octave | double_real | single |
|---|---|---|---|---|---|---|
| cosacorr | center |  |  |  |  | 0.501 |
| cosacorr | main_center |  | 0.755 |  | 0.834 | 0.534 |
| cosacorr | split |  | 0.787 | 0.429 | 0.909 | 0.359 |
| cosacorr | stacked | 0.760 | 0.830 | 0.545 | 0.939 | 0.469 |
| cosacorr | wide | 0.665 |  |  |  | 0.487 |
| hand_mono | center |  |  |  |  | 0.367 |
| hand_mono | main_center |  | 0.696 |  | 0.831 | 0.402 |
| hand_mono | split |  | 0.760 | 0.714 | 0.844 | 0.312 |
| hand_mono | stacked | 0.649 | 0.769 | 0.636 | 0.956 | 0.362 |
| hand_mono | wide | 0.611 |  |  |  | 0.382 |
| hand_stereo | center |  |  |  |  | 0.075 |
| hand_stereo | main_center |  | 0.950 |  | 0.986 | 0.109 |
| hand_stereo | split |  | 0.998 | 1.000 | 1.000 | 0.099 |
| hand_stereo | stacked | 0.237 | 0.327 | 0.227 | 0.395 | 0.058 |
| hand_stereo | wide | 0.480 |  |  |  | 0.080 |
| wavlm | center |  |  |  |  | 0.004 |
| wavlm | main_center |  | 0.829 |  | 0.864 | 0.030 |
| wavlm | split |  | 0.913 | 0.810 | 0.926 | 0.026 |
| wavlm | stacked | 0.630 | 0.937 | 0.864 | 0.872 | 0.041 |
| wavlm | wide | 0.239 |  |  |  | 0.002 |
| wavlm_stereo | center |  |  |  |  | 0.003 |
| wavlm_stereo | main_center |  | 0.876 |  | 0.912 | 0.031 |
| wavlm_stereo | split |  | 0.936 | 0.905 | 0.955 | 0.045 |
| wavlm_stereo | stacked | 0.353 | 0.818 | 0.955 | 0.733 | 0.024 |
| wavlm_stereo | wide | 0.172 |  |  |  | 0.004 |

## Test, per song

| features | song_id | n | balanced_acc | pct_layered[double_real] | pct_layered[chorus] | pct_layered[single] |
|---|---|---|---|---|---|---|
| cosacorr | Cayetana_MissThing | 2879 | 0.602 | 0.978 | 0.887 | 0.701 |
| cosacorr | Meaxic_TakeAStep | 3283 | 0.622 | 0.875 | 0.791 | 0.529 |
| cosacorr | PeterMatthewBauer_YouAlwaysLookForSomeoneLost | 2313 | 0.609 | 1.000 | 0.455 | 0.223 |
| cosacorr | Torres_NewSkin | 8238 | 0.636 | 0.853 | 0.653 | 0.484 |
| hand_mono | Cayetana_MissThing | 2879 | 0.657 | 0.823 | 0.723 | 0.454 |
| hand_mono | Meaxic_TakeAStep | 3283 | 0.659 | 0.860 | 0.728 | 0.367 |
| hand_mono | PeterMatthewBauer_YouAlwaysLookForSomeoneLost | 2313 | 0.639 | 0.929 | 0.369 | 0.139 |
| hand_mono | Torres_NewSkin | 8238 | 0.659 | 0.892 | 0.610 | 0.409 |
| hand_stereo | Cayetana_MissThing | 2879 | 0.760 | 0.931 | 0.490 | 0.074 |
| hand_stereo | Meaxic_TakeAStep | 3283 | 0.745 | 0.853 | 0.542 | 0.154 |
| hand_stereo | PeterMatthewBauer_YouAlwaysLookForSomeoneLost | 2313 | 0.772 | 1.000 | 0.105 | 0.023 |
| hand_stereo | Torres_NewSkin | 8238 | 0.801 | 0.771 | 0.396 | 0.075 |
| wavlm | Cayetana_MissThing | 2879 | 0.878 | 0.996 | 0.601 | 0.009 |
| wavlm | Meaxic_TakeAStep | 3283 | 0.859 | 0.688 | 0.242 | 0.005 |
| wavlm | PeterMatthewBauer_YouAlwaysLookForSomeoneLost | 2313 | 0.913 | 0.714 | 0.443 | 0.009 |
| wavlm | Torres_NewSkin | 8238 | 0.899 | 0.941 | 0.316 | 0.017 |
| wavlm_stereo | Cayetana_MissThing | 2879 | 0.892 | 0.991 | 0.328 | 0.002 |
| wavlm_stereo | Meaxic_TakeAStep | 3283 | 0.859 | 0.691 | 0.183 | 0.005 |
| wavlm_stereo | PeterMatthewBauer_YouAlwaysLookForSomeoneLost | 2313 | 0.936 | 1.000 | 0.309 | 0.014 |
| wavlm_stereo | Torres_NewSkin | 8238 | 0.910 | 0.917 | 0.195 | 0.015 |

## Leave-one-song-out (clean songs with layered windows; mean over songs)

| features | songs | bal_acc_mean | bal_acc_std | real_double_detect | chorus_false_alarm | single_false_alarm |
|---|---|---|---|---|---|---|
| hand_stereo | 16 | 0.814 | 0.041 | 0.865 | 0.251 | 0.072 |
| wavlm_stereo | 16 | 0.891 | 0.042 | 0.924 | 0.273 | 0.055 |

| features | song_id | balanced_acc | pct_layered[double_real] | pct_layered[double_artificial] | pct_layered[chorus] | pct_layered[single] |
|---|---|---|---|---|---|---|
| hand_stereo | CassandraJenkins_PerfectDay | 0.853 | 0.795 | 0.750 | 0.125 | 0.036 |
| hand_stereo | CatMartino_IPromise | 0.813 | 0.650 | 0.797 | 0.224 | 0.129 |
| hand_stereo | Cayetana_MissThing | 0.772 | 0.926 | 0.586 | 0.390 | 0.064 |
| hand_stereo | CelestialShore_DieForUs | 0.830 | 0.863 | 0.715 | 0.114 | 0.094 |
| hand_stereo | FacesOnFilm_WaitingForGa | 0.782 | 0.796 | 0.644 | 0.227 | 0.082 |
| hand_stereo | FilthyBird_IdLikeToKnow | 0.776 | 0.852 | 0.515 | 0.153 | 0.044 |
| hand_stereo | HeladoNegro_MitadDelMundo | 0.878 |  | 0.868 | 0.233 | 0.057 |
| hand_stereo | LizNelson_Rainfall | 0.809 |  | 0.724 | 0.260 | 0.049 |
| hand_stereo | Meaxic_TakeAStep | 0.763 | 0.809 | 0.762 | 0.461 | 0.110 |
| hand_stereo | MidnightBlue_HuntingSeason | 0.791 |  | 0.741 | 0.565 | 0.052 |
| hand_stereo | MutualBenefit_NotForNothing | 0.775 | 0.977 | 0.720 | 0.333 | 0.164 |
| hand_stereo | NightPanther_Fire | 0.832 | 0.919 | 0.682 | 0.189 | 0.031 |
| hand_stereo | PatternIsMovement_SaveMe | 0.887 | 1.000 | 0.805 | 0.072 | 0.029 |
| hand_stereo | PeterMatthewBauer_YouAlwaysLookForSomeoneLost | 0.781 | 1.000 | 0.607 | 0.086 | 0.042 |
| hand_stereo | TheTonTons_Lush | 0.871 | 0.885 | 0.888 | 0.243 | 0.113 |
| hand_stereo | Torres_NewSkin | 0.808 | 0.768 | 0.761 | 0.342 | 0.064 |
| wavlm_stereo | CassandraJenkins_PerfectDay | 0.876 | 0.868 | 0.812 | 0.189 | 0.039 |
| wavlm_stereo | CatMartino_IPromise | 0.780 | 0.967 | 0.938 | 0.522 | 0.328 |
| wavlm_stereo | Cayetana_MissThing | 0.928 | 0.983 | 0.898 | 0.262 | 0.003 |
| wavlm_stereo | CelestialShore_DieForUs | 0.878 | 0.896 | 0.845 | 0.195 | 0.051 |
| wavlm_stereo | FacesOnFilm_WaitingForGa | 0.881 | 0.933 | 0.914 | 0.352 | 0.084 |
| wavlm_stereo | FilthyBird_IdLikeToKnow | 0.913 | 0.813 | 0.900 | 0.163 | 0.017 |
| wavlm_stereo | HeladoNegro_MitadDelMundo | 0.900 |  | 0.933 | 0.299 | 0.015 |
| wavlm_stereo | LizNelson_Rainfall | 0.887 |  | 0.813 | 0.138 | 0.001 |
| wavlm_stereo | Meaxic_TakeAStep | 0.860 | 0.695 | 0.856 | 0.241 | 0.005 |
| wavlm_stereo | MidnightBlue_HuntingSeason | 0.916 |  | 0.881 | 0.229 | 0.002 |
| wavlm_stereo | MutualBenefit_NotForNothing | 0.923 | 1.000 | 0.953 | 0.286 | 0.032 |
| wavlm_stereo | NightPanther_Fire | 0.923 | 0.948 | 0.908 | 0.239 | 0.010 |
| wavlm_stereo | PatternIsMovement_SaveMe | 0.825 | 1.000 | 0.974 | 0.498 | 0.246 |
| wavlm_stereo | PeterMatthewBauer_YouAlwaysLookForSomeoneLost | 0.926 | 1.000 | 0.949 | 0.303 | 0.010 |
| wavlm_stereo | TheTonTons_Lush | 0.926 | 0.992 | 0.931 | 0.298 | 0.018 |
| wavlm_stereo | Torres_NewSkin | 0.920 | 0.922 | 0.888 | 0.147 | 0.019 |

## Files

- metrics_overall.csv, metrics_test_per_song.csv, metrics_test_per_pan_mode.csv
- predictions_test_<features>.csv (per window), confusion4_test_*.csv, timelines/*.png
