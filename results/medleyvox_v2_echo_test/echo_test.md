# Shared-noise echo, controlled test (medleyvox_v2)

Written 2026-11-30 by scripts/4_features/echo_test.py. Each copy is added at 0 dB to a dry take; values are per-take medians over 1 s windows, then the median and IQR over takes. 'at the delay' = strongest whitened 2.5-7.5 kHz autocorrelation within 30 +- 5 ms; 'peak' = its maximum over 8-60 ms (the echo_peak feature).

| copy (30 ms) | what | takes | echo at the delay (25-35 ms): median [IQR] | echo peak, 8-60 ms: median [IQR] | peak lag (ms) |
|---|---|---|---|---|---|
| single | the take alone | 20 | 0.027 [0.023, 0.029] | 0.048 [0.044, 0.063] | 9.6 |
| delay | pure 30 ms delay | 20 | 0.313 [0.306, 0.318] | 0.313 [0.306, 0.318] | 30.0 |
| delay_drift_1ms | 30 ms +- 1 ms slow drift, no pitch shift | 20 | 0.161 [0.127, 0.178] | 0.164 [0.129, 0.178] | 29.8 |
| delay_drift_2ms | 30 ms +- 2 ms drift, no pitch shift | 20 | 0.130 [0.099, 0.152] | 0.132 [0.105, 0.152] | 29.5 |
| delay_pitch_10c | 30 ms + 10-cent pitch shift, no drift | 20 | 0.026 [0.025, 0.031] | 0.051 [0.041, 0.057] | 9.8 |
| adt_ours | the generator's ADT: 30 ms + 10-cent pitch shift + 1 ms drift | 20 | 0.028 [0.026, 0.033] | 0.055 [0.043, 0.061] | 9.8 |
| tape_adt | tape-style ADT: 30 ms, +-2.5 ms varispeed modulation, 10 kHz low-pass | 20 | 0.069 [0.061, 0.082] | 0.081 [0.069, 0.096] | 29.1 |
| two_real_takes | a same-singer real double, layer re-levelled to the main take | 20 | 0.023 [0.022, 0.027] | 0.046 [0.042, 0.053] | 9.5 |
