# Vocal doubles detection: labelled dataset and v0 baselines

Date: 2026-11-22. Status: first end-to-end run on clean vocals. Nobody has listened to the generated audio or
labels yet (listening checklist in `outputs/previews/medleyvox_v1/previews.csv`).

## 1. Goal

The project detects **vocal layering decisions** in finished songs. This first stage targets **doubles**: the same
part sung (or copied) again on top of itself. The detector must say **when** the voice is doubled, not just
whether an excerpt contains a double. Its output is therefore a **timeline** (a label for each short time slice),
not one label per excerpt.

Telling harmony from unison comes later. Nothing built here prevents it.

## 2. Source data: MedleyVox

[MedleyVox](https://zenodo.org/records/7984549) (Jeon et al., ICASSP 2023) cuts 23 MedleyDB songs into short
vocal-only segments (CC BY-NC-SA 4.0, non-commercial research only). Each segment comes with:

- `gt` files: one isolated, dry, mono 44.1 kHz voice each (the raw multitrack recordings),
- official labels: **unison** (same melody, possibly an octave apart), **duet**, or **rest** (main voice + 2–5 others),
  plus the number of distinct singers.

It was chosen as the primary dataset because every voice is isolated and labelled, so who sings when is known
exactly. MoisesDB (secondary) often has premixed backing-vocal stacks and doubles hidden inside the lead stem, so its
labels are weak.

Facts that shaped the design:

- Same-singer unison segments are **real doubles**: 190 segments from 17 songs.
- Segments **overlap in song time**, so the same audio appears in several segments. Data is split **by song**, and
  overlapping segments are removed (section 3.6).
- MedleyDB flags **7 songs as having bleed** (other sounds leaking into a voice's microphone).
- "Unison" includes **octave unison**, so octave doubles have to be found by pitch analysis.

## 3. Building the labelled dataset (`scripts/2_generate/generate_medleyvox.py`)

### 3.1 One recipe for every condition

Every generated example is

> **mix = main take + an added layer that is switched on and off over time.**

| condition | added layer |
|---|---|
| `single` | none |
| `double_artificial` (ADT) | a delayed, slightly detuned copy of the main take |
| `chorus` | the wet signal of a chorus effect applied to the main take |
| `double_real` | the second real take from a unison segment |

The layer is switched on/off **only in pauses between phrases** (pauses of at least 200 ms, with 20 ms
fades centred in the pause), the way a producer doubles some lines and not others. In 20% of multi-phrase
examples the layer stays on throughout; otherwise each phrase is randomly on or off, with at least one of each.
Because the generator decides when the layer is on, **the labels come out automatically**.

Two consequences of this design:

- `single`, `double_artificial` and `chorus` are made from **the same takes**. The only difference between them
  is the added layer, so a detector cannot use singer identity as a shortcut.
- For real doubles, the same audio exists with and without the second take: regions where the layer is switched
  off are true single-voice regions of the same performance.

### 3.2 Settings

All ranges live in `src/vocal_layers/conditions.py`; random values are drawn per example (seeded by example ID).

| condition | settings |
|---|---|
| artificial double | delay 15–45 ms, drifting slowly by up to ±2 ms (new random target every 4 s); static detune ±3–12 cents; layer 0 to −6 dB below the main take. Static detune plus the pitch wobble caused by the drift stays within **±15 cents** (the largest drawn was 13.9). |
| chorus | rate 0.3–1.5 Hz, depth 0.1–0.4, centre delay 7–20 ms, feedback 0–0.15; wet signal −8 to −2 dB below the main take |
| real double | second take 0 to −6 dB below the main take (same range as the artificial double, so loudness is not a cue) |

Each mix is normalised so the sung parts sit at −20 dBFS RMS (peaks ≤ 0.98).

Checks done: mix = main + layer to within rounding; the artificial double's delay measures as set (17.0 ms
measured vs 17.1 ms set, on a noise burst); the pitch shifter adds no latency; the chorus wet signal can be
recomputed from the saved main take to −55 dB, which the stereo rendering in section 4.2 relies on.

### 3.3 Timeline labels

Each example has a list of time regions (`start_s, end_s, label, params`), saved as CSV plus an Audacity label
file. Labels:

| label | meaning |
|---|---|
| `silence` | nobody sings |
| `single` | exactly one voice |
| `double_artificial`, `chorus`, `double_real` | main take + that layer |
| `double_octave` | real double where the second take is an octave away |
| `double_unclear` | real double where pitch was too unclear to call unison vs octave |
| `ignore` | not trustworthy (bleed songs, see 3.5) |

**Who sings when** is decided per take with a loudness threshold (10 ms frames). The raw takes have a noise floor
around −45 to −60 dBFS, so the threshold is the higher of *30 dB below the take's peak* and *12 dB above its
noise floor*. Gaps under 150 ms are filled, blips under 80 ms dropped, and regions under 100 ms merged into a
neighbour.

### 3.4 Unison vs octave

For each doubled region of a real double, a coarse pYIN pitch track of both takes gives the share of frames at
unison (within ±150 cents) and at an octave (1200 ± 150 cents). A region is `double_octave` or `double_real` if
that share is at least 50%. Regions too short to judge use the whole segment's verdict. (torchcrepe was not usable
because torchaudio fails to load in this environment; the coarse pYIN settings are about 30× faster than the
defaults and accurate enough for this decision.)

**Finding:** all 17 same-singer unison songs are plain unison. The only octave material is the 2
**different-singer** unison songs (Helado Negro: male + male; Peter Matthew Bauer: female + male), about 0.6 min
in total. Different-singer unison is still treated as a real double (two people singing the same part).

### 3.5 Bleed rule

A `single` label must always mean one truly isolated voice. Takes from the 7 bleed songs therefore never produce
`single`, `double_artificial` or `chorus` examples. Their unison segments are used as real doubles with the
layer always on, and everything that is not two voices together is labelled `ignore`.

### 3.6 Avoiding duplicate audio

Per take (or per pair of takes for real doubles), only segments that don't overlap in song time are kept. This
leaves **536 isolated takes** (each giving single, artificial and chorus versions) and **189 real-double
segments**.

### 3.7 Split by song

The split was drawn once with constraints (bleed songs always in train; val and test each get at least 2 songs
with same-singer unison; test gets one of the two different-singer songs). CelestialShore_DieForUs was then moved
from train to val so validation has enough real doubles. The split is stored in `configs/splits_medleyvox.csv`.

| split | songs |
|---|---|
| test | Cayetana_MissThing, Meaxic_TakeAStep, PeterMatthewBauer_YouAlwaysLookForSomeoneLost, Torres_NewSkin |
| val | CelestialShore_DieForUs, FacesOnFilm_WaitingForGa, LizNelson_Rainfall, PatternIsMovement_SaveMe |
| train | the other 15 (including the 7 bleed songs) |

### 3.8 Result

1,797 examples, 3.2 GB of mono FLAC (mix, main, layer), in `<generated_root>/medleyvox_v1/`. Tables:
`data/medleyvox_v1_index.csv` (one row per example) and `data/medleyvox_v1_regions.csv` (one row per region).

Minutes per label:

| label | train | val | test |
|---|---|---|---|
| single | 62.5 | 28.8 | 34.6 |
| double_artificial | 23.2 | 11.8 | 15.1 |
| chorus | 22.7 | 12.4 | 15.0 |
| double_real | 10.9 | 3.3 | 4.5 |
| double_octave | 0.4 | 0 | 0.2 |
| silence | 30.3 | 14.6 | 16.8 |
| ignore / unclear | 1.5 | 0 | 0.04 |

Listening previews (`scripts/2_generate/make_previews.py`, in `outputs/previews/medleyvox_v1/`): 4 random examples per
kind, plus two fixed phrases (female and male) rendered at the middle, the edges and beyond the range of every
artificial-double and chorus setting, to judge whether the ranges sound realistic.

## 4. The detection task

### 4.1 Target

Per time slice: **layered** (two or more voices, or a copy acting as one) vs **not layered**.

- **Layered:** `double_artificial`, `double_real`, `double_octave`. Artificial doubles count as layered: in a
  finished song they are a doubling decision, and listeners hear them as a double.
- **Not layered:** `single` and `chorus`. A chorus is one voice with processing. The project is about arrangement
  decisions; processing (EQ, compression, effects) is what prior work such as MixAgent already covers. Chorus is
  therefore the hardest negative, not something to detect.
- `silence` is taken from the labels (an "oracle" voice-activity detector, reasonable on clean vocals);
  `ignore` and `double_unclear` are left out.

This mirrors the singer-diarization paper (Suda et al. 2022), whose overlap detector also classifies each frame
as no singer / one / several.

### 4.2 Windows and stereo rendering

- **Windows:** 1 s of audio every 0.25 s. A window's label is the majority label of its central 0.25 s, so the
  predicted timeline has 0.25 s resolution.
- **Stereo:** the generated set is mono, but the target is finished stereo mixes, so each example is rendered to
  stereo when features are computed (deterministic per example):
  - doubles (artificial and real), with equal probability: *stacked* (both voices centred), *main_center* (layer
    panned to one side), *split* (main and layer on opposite sides); pan width 0.3–1.0, constant-power;
  - chorus: 1/3 *stacked* (mono chorus), 2/3 *wide* (a second wet signal with a different LFO rate on the
    right, switched on and off like the original);
  - singles: centred.

  The stacked cases matter: they have no stereo cue at all, so they show what each detector can do from the
  sound alone. Without them, "wide means doubled" would be a free shortcut.

## 5. Features (`src/vocal_layers/features.py`, `scripts/4_features/extract_features.py`)

### 5.1 Level invariance (the CountNet lesson)

Stöter et al. (CountNet) found that overall energy alone predicts how many people are speaking. In this data,
doubled passages are 1–3 dB louder than single ones. Every hand-crafted feature is therefore built from ratios or
normalised correlations, with no absolute-loudness feature. The embedding path removes level differences with a
slow automatic gain (1 s moving RMS).

### 5.2 Hand-crafted, mono (64 values per window, from the mid channel)

- **Cosacorr** (Suda et al. 2022, eq. 2–3), 13 values. For each 10 ms frame: take the autocorrelation of a
  100 ms frame, find the start of each pitch period, and compare the shape of periods 2–9 with period 1 (cosine
  distance, after resampling to the same length, weighted by relative power). One voice repeats the same period
  shape; two voices at slightly different pitches make it drift. Per window, the features are the mean and variance
  of the summed score, the mean of each of the 8 scores, the autocorrelation peak height (mean, spread) and the voiced
  share.
- **MFCC** 1–20 (mean and spread; c0 left out because it carries level).
- **Spectral flatness** (mean, spread) and **spectral contrast** (7 bands).
- **Envelope modulation**: share of energy fluctuation at 2–8 Hz and 9–20 Hz (beating between voices).

### 5.3 Hand-crafted, stereo (17 values per window)

- Inter-channel coherence in 4 frequency bands (0–0.5, 0.5–2, 2–5, 5–8 kHz).
- Level difference between channels per band (mean and spread over time).
- Side-to-mid energy ratio (mean and spread).
- Left/right cross-correlation at lag 0, and its **asymmetry** between +lag and −lag over 2–50 ms (largest value
  and its lag). A voice's own periodicity gives symmetric peaks; a delayed copy panned to one side gives a
  one-sided peak. The first version used the raw peak, which fired on centred singles (0.88) because of the pitch
  period; the asymmetry is 0 for every single and up to 0.66 for split artificial doubles.

### 5.4 Pretrained embedding: WavLM Base+

WavLM's pretraining mixes overlapping speech into its input on purpose, which is close to this problem. Input is
the mid channel at 16 kHz, after the slow automatic gain. Per window, the features are the mean and spread of the
hidden states of layers 3, 6, 9 and 12 (1,536 values per layer); the layer is chosen on validation. It runs at about
12–15× realtime on this CPU (no GPU). `transformers` is pinned below 4.47 because newer versions need torch ≥ 2.6
and the environment has torch 2.2.2.

## 6. Detectors (`scripts/5_evaluate/baseline.py`)

- **Model:** quantile normalisation (each feature mapped to a normal distribution) followed by class-balanced
  logistic regression. The quantile step was added because Cosacorr is heavy-tailed: on mono features it raised
  validation balanced accuracy from 0.595 to 0.647. Gradient boosting reached 0.683 on the same features, so a
  nonlinear model would gain more.
- **Selection:** regularisation strength C ∈ {0.001, 0.01, 0.1, 1} (and the WavLM layer) chosen on validation.
- **Timeline:** predicted probabilities median-smoothed over 3 neighbouring windows (0.75 s), threshold 0.5.
- **Feature sets compared:** Cosacorr only; all hand-crafted mono; hand-crafted mono + stereo; WavLM; WavLM +
  hand-crafted stereo.
- **Evaluation:** train → test, plus **leave-one-song-out** over the 16 clean songs (train on all others, test on
  the held-out one), because the test set holds only 4 songs.

**Balanced accuracy** = the average of (share of layered windows caught) and (share of non-layered windows
correctly left alone). 0.5 is chance, 1.0 is perfect; unlike plain accuracy it is not inflated by the many single
windows.

Evaluated windows: train 28,878, val 13,568, test 16,713.

## 7. Results

### 7.1 Test set (4 songs, smoothed)

| features | balanced acc. | error rate | single → layered | chorus → layered | artificial detected | real detected |
|---|---|---|---|---|---|---|
| Cosacorr only | 0.63 | 0.45 | 49% | 69% | 79% | 89% |
| hand-crafted, mono | 0.66 | 0.39 | 37% | 62% | 74% | 87% |
| hand-crafted + stereo | 0.78 | 0.20 | 8% | 41% | 72% | 83% |
| WavLM (mono, layer 3) | 0.89 | 0.12 | 1% | 36% | 89% | 89% |
| **WavLM + stereo** | **0.90** | **0.09** | **1%** | **23%** | **87%** | **88%** |

"single → layered" and "chorus → layered" are false alarms (lower is better); "detected" columns are hits.
Octave doubles have only 43 test windows and are not interpreted.

### 7.2 Leave-one-song-out (16 clean songs)

| features | balanced acc. (mean ± sd) | real double detected | chorus → layered | single → layered |
|---|---|---|---|---|
| hand-crafted + stereo | 0.81 ± 0.04 | 87% | 25% | 7% |
| WavLM + stereo | 0.89 ± 0.04 | 92% | 27% | 6% |

### 7.3 By stereo pan mode (test, share predicted layered)

| features | pan mode | chorus | artificial | real | single |
|---|---|---|---|---|---|
| hand-crafted + stereo | stacked (no stereo cue) | 24% | 33% | 40% | 6% |
| hand-crafted + stereo | panned (main_center / split) | — | 95–100% | 99–100% | 10–11% |
| hand-crafted + stereo | wide chorus | 48% | — | — | — |
| WavLM (mono) | stacked | 63% | 94% | 87% | 4% |
| WavLM (mono) | wide chorus | 24% | — | — | — |
| WavLM + stereo | stacked | 35% | 82% | 73% | 2% |
| WavLM + stereo | panned | — | 88–94% | 91–96% | 3–5% |
| WavLM + stereo | wide chorus | 17% | — | — | — |

### 7.4 Which conditions get confused (4-class diagnostic, test, rows = truth)

WavLM + stereo:

| truth \ predicted | single | chorus | artificial | real |
|---|---|---|---|---|
| single | **0.96** | 0.02 | 0.00 | 0.01 |
| chorus | 0.03 | **0.78** | 0.10 | 0.09 |
| artificial double | 0.01 | 0.19 | **0.64** | 0.16 |
| real double | 0.03 | 0.10 | 0.12 | **0.75** |

Hand-crafted + stereo gets only 30% of artificial doubles right in this 4-way setting (19% → single, 13% →
chorus, 38% → real).

### 7.5 Other observations

- WavLM's best layer is an early one: on validation, layer 3 scored 0.83, layer 6 0.82, layer 9 0.79, layer 12
  0.74.
- Smoothing over 3 windows helps only slightly (+0.003 to +0.009 balanced accuracy).
- WavLM scored higher on test than on validation (0.90 vs 0.86), so the validation songs are harder;
  leave-one-song-out (0.89) confirms the test number is not a lucky split.
- Per song, the weakest real-double detection on test is Meaxic_TakeAStep (69%). In leave-one-song-out,
  CatMartino_IPromise (33%) and PatternIsMovement_SaveMe (25%) have unusually high single false alarms with
  WavLM; both are worth a listen.
- Compute: hand-crafted features 4 min, WavLM 31 min, training and evaluation about 10 min (8-core CPU).

## 8. What the results show

1. **Clean doubles can be detected and located in time.** The best detector gets 9 in 10 voiced windows right
   at 0.25 s resolution, almost never flags a lone voice (1%), and holds up across songs (0.89 ± 0.04).
2. **Cosacorr picks up "more than one periodic source," not "two singers."** It is the best hand-crafted mono
   feature (single-feature AUC up to 0.67, highest for the later periods), but with both voices centred it scores
   chorus exactly like a double (median 0.042 vs 0.042–0.047, against 0.023 for a single). A chorus adds a
   modulated, delayed copy, which breaks periodicity just as a second voice does. On its own it cannot separate
   the two, and it is much weaker on this task than on the paper's different-singer unison.
3. **Hand-crafted stereo features mostly detect panning.** Panned doubles are caught 95–100% of the time, centred
   ones only 33–40%. In real mixes, where reverb and stereo effects also create width, this cue will be weaker.
4. **WavLM hears doubles without any stereo cue.** On its own (mono) it catches 87–94% of centred doubles. That the
   best layer is an early one suggests it relies on low-level acoustic properties of overlapping voices, which fits
   its overlap-aware pretraining. Adding the stereo features lowers centred-double detection to 73–82%: the
   combined model leans on width when it can, which is another reason to make the stereo scene realistic.
5. **Chorus is the remaining confusion.** In mono, WavLM calls 63% of centred chorus windows doubled; stereo cuts
   this to 35%, and a wide stereo chorus drops to 17%. Artificial doubles sit between chorus and real doubles
   (19% and 16% confusion in the 4-class check), which makes sense: an ADT is a delayed copy, like a chorus,
   meant to sound like a second take.
6. **More data or nonlinear models would help the hand-crafted route.** Gradient boosting beat logistic
   regression on mono features (0.683 vs 0.647 validation).

## 9. Limitations

- Clean, dry vocals with no instruments, reverb or mix processing. Finished songs will be harder.
- The stereo scene follows the generator's own panning rules; singles are always centred with no stereo effects, so the
  stereo cue is optimistic.
- Silence comes from the labels (oracle voice-activity detection).
- Real doubles come from 19 songs (17 same-singer, 2 different-singer; about 19 min), and the test set has
  unison real doubles from only 3 songs plus 1 octave song. Leave-one-song-out reduces but does not remove that uncertainty.
- Octave doubles are too few to evaluate (0.6 min in total).
- Labels are automatic and not yet checked by ear.
- Logistic regression on 1 s windows has no memory of the wider context; the median filter is a minimal
  stand-in for a sequence model.

## 10. Next steps

1. **Listening pass** on the previews and on mistakes (`predictions_test_<features>.csv`, `timelines/*.png`).
2. **Target the chorus confusion:** a chorus delay wobbles with a regular rhythm (its LFO); two real takes drift
   randomly. A feature measuring how regular the delay modulation is should separate them.
3. **Realistic scene:** reverb, compression and accompaniment (MoisesDB) under the vocals, then the same test after
   source separation (done in v2).
4. **Sequence model** (BiLSTM, as in Suda et al.) instead of per-window logistic regression and a median filter.
5. A **MedleyVox audit**: delay and pitch statistics of the real doubles, which would show whether the
   artificial-double and chorus ranges match them.

## 11. Reproduce

Note (2026-11-23): v0 can no longer be reproduced. The generator and detectors changed for v1, and the v0 audio
and features were deleted. The results and listening verdicts are frozen in `results/medleyvox_v1_v0/`. The
commands below are kept as a record of how v0 was made.

```
uv run scripts/1_data/build_manifest_medleyvox.py
uv run scripts/2_generate/generate_medleyvox.py              # ~1,800 examples, 3.2 GB
uv run scripts/2_generate/make_previews.py                   # listening previews + checklist
uv run scripts/4_features/extract_features.py --what hand     # ~4 min
uv run scripts/4_features/extract_features.py --what wavlm    # ~31 min on CPU
uv run scripts/5_evaluate/baseline.py --loso                  # ~10 min -> outputs/baselines/medleyvox_v1_v0/results.md
```

Settings used for the dataset are saved in `data/medleyvox_v1_settings.json`.

## References

- H. Suda, D. Saito, S. Fukayama, T. Nakano, M. Goto. *Singer Diarization for Polyphonic Music With Unison
  Singing.* IEEE/ACM TASLP 30, 2022. (Cosacorr; no/one/several-singer overlap detection.)
- F.-R. Stöter, S. Chakrabarty, B. Edler, E. Habets. *Classification vs. Regression in Supervised Learning for
  Single Channel Speaker Count Estimation* (CountNet), arXiv:1712.04555. (Level normalisation; counting from
  per-source activity.)
- C. Jeon et al. *MedleyVox: An Evaluation Dataset for Multiple Singing Voices Separation.* ICASSP 2023.
- S. Chen et al. *WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing.* IEEE JSTSP,
  2022.
