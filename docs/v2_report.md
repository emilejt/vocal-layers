# Vocal doubles detection: v2 (realistic-scene ladder)

Date: 2026-11-27. Follows `docs/v1_report.md` (same dataset medleyvox_v2, same labels, same detectors, same metrics).
v1 was measured on clean, isolated, dry vocals. v2 asks how much of that survives in a realistic scene, adding one
factor at a time, and whether "separate first, then detect" works.

## 1. Summary

Leave-one-song-out over 16 songs, WavLM mono, Level 1 macro score (v1 on clean vocals: **0.79**):

| rung | what is added | retrained | clean-trained |
|---|---|---|---|
| A | clean v1 | 0.79 | 0.79 |
| B | + real vocal processing (DiffVox presets: EQ, compression, delay, reverb) | 0.78 | 0.75 |
| C | + accompaniment (MoisesDB) | **0.65** | 0.63 |
| D | C, then vocal stem from Mel-Band RoFormer | **0.76** | 0.75 |
| D | C, then vocal stem from HT-Demucs | 0.76 | 0.72 |

- **Vocal processing costs almost nothing** once the detector has seen processed vocals (−0.01, within noise).
- **Accompaniment is the expensive step** (−0.14 from B; 15 of 16 songs get worse).
- **Separation recovers most of it**: +0.10 over C (15 of 16 songs improve), ending 0.03 below B. A double stays in
  the separated vocal stem and the detector still finds it. "Separate, then detect" works on this data.
- **A detector trained only on clean vocals** still reaches 0.75 on RoFormer stems, but it is biased toward
  "doubled": the reverb and delay of real processing read as extra voices (false alarms on singles 0.08 → 0.21–0.37).
  Training on processed vocals removes that bias completely (singles back to 0.07–0.08 on B and D).
- **The separator matters only for the clean-trained detector**: RoFormer beats HT-Demucs by 0.05 macro (16/16
  songs) and has half the single false alarms (0.21 vs 0.33). Retrained, they are equal (0.76 vs 0.76).
- **Level 2 (plugin vs real takes)** survives processing (0.70 vs 0.72), collapses to chance with accompaniment
  (0.53), and comes back after separation (0.66 RoFormer).

One sentence for the proposals: *on realistic mixes (real fitted vocal-processing chains plus accompaniment), a
doubling detector working on the separated vocal stem keeps most of its clean-vocal performance (macro 0.76 vs 0.79,
leave-one-song-out), while detecting directly on the mix loses much more (0.65).* Caveats to keep next to it: the
mixes are synthetic (accompaniment from other songs, see 6), and the layer level is applied before the compressor,
which makes doubles on B–D somewhat louder than in a real mix: with the level on the fader instead (the opposite
extreme), B, C and D each lose 0.03–0.04 macro (3.5: separated stem 0.73, mix 0.61), so read the B–D numbers as
upper bounds by about that much; the gap between stem and mix stays the same.

## 2. The ladder

Every rung uses **the same 1,991 examples, the same 83,320 windows and the same labels**; only one factor is added
per rung. Differences between rungs are therefore paired: same takes, same layer settings, same pan mode, so a
change can be attributed to the factor added.

**A, clean (v1).** MedleyVox takes, stereo rendered with the MixParams-calibrated pan modes (v1 report, 2.2).

**B, vocal processing.** Real fitted presets from DiffVox (Yu et al., DAFx 2025): 455 presets (70 fitted on MedleyDB
songs, 385 on an internal set), each a chain of 6-band EQ → compressor/expander → ping-pong delay + FDN reverb.
- One preset per example, drawn the same way for every condition (processing is independent of the label).
- Never a preset fitted on the example's own song (452 presets used, 0 own-song).
- Built like a real vocal bus: EQ + compressor on **each track separately** (same preset on every track), then the
  generator's pan modes, faders, and **one shared delay/reverb** fed by the sum. So DiffVox's stereo comes from its delay and
  reverb returns; the placement of each voice comes from the MixParams-calibrated pan modes. DiffVox's own pan is not used.
- Input set to −18 LUFS like DiffVox's training data (gain measured on the main take, applied to all tracks, so the
  layer's relative level is kept at the input).
- DiffVox excludes modulation effects, so chorus still comes from the generator, as before.

**C, accompaniment.** The non-vocal stems of 181 MoisesDB songs (no bleed flags), summed.
- Each MoisesDB song is assigned to exactly one MedleyVox song (7–8 each), so in leave-one-song-out the held-out
  song's accompaniment never appears in training.
- Level: lead-vs-accompaniment loudness drawn from the measured MoisesDB distribution (median −2.4 dB, 5–95%:
  −6.2 to +1.1 dB), set against the processed **main take only**, so the layer does not change the backing level.
- Excerpts must be at least 90% active. Keys and tempos are not matched (see 6).

**D, separation.** Each C mix separated into a vocal stem with two models, run on a free Kaggle T4:
- HT-Demucs (Rouard et al. 2023), `demucs` package, shifts=1;
- Mel-Band RoFormer (Kimberley Jensen's vocals checkpoint), via `audio-separator`.

**Two ways to evaluate each rung.** *Retrained*: models trained and model-selected on the rung (what a detector built
for that setting achieves). *Clean-trained*: the rung A detector tested on the rung (robustness to the shift).
Model selection includes the WavLM layer, so a retrained rung can use another layer than A's layer 3: layer 3 on B
and D HT-Demucs, 9 on C, 6 on D RoFormer (the same with the level on the fader). On D the choice is close to a tie
(RoFormer: val macro 0.762 for layer 6 vs 0.761 for layer 3). Recorded in `results/medleyvox_v2_wavlm_layers/`.

## 3. Results

All tables: WavLM mono, leave-one-song-out pooled over the 16 clean songs, share of windows called "sounds doubled"
(Level 1) or "2+ takes" (Level 2). For single, chorus and silence_fa lower is better; for the doubles higher is better.
The full tables for all detectors are in `results/medleyvox_v2_ladder/ladder.md`.

### 3.1 Level 1: does it sound doubled?

| rung | train | macro | single | chorus | adt | adt_pair | real_unison | real_octave | adt_tape | silence_fa |
|---|---|---|---|---|---|---|---|---|---|---|
| A | - | 0.79 | 0.08 | 0.46 | 0.83 | 0.90 | 0.79 | 0.63 | 0.72 | 0.35 |
| B | clean-trained | 0.75 | 0.28 | 0.76 | 0.92 | 0.95 | 0.94 | 0.91 | 0.87 | 0.57 |
| B | retrained | 0.78 | 0.07 | 0.41 | 0.79 | 0.83 | 0.78 | 0.58 | 0.66 | 0.35 |
| C | clean-trained | 0.63 | 0.37 | 0.56 | 0.69 | 0.71 | 0.71 | 0.50 | 0.59 | 0.38 |
| C | retrained | 0.65 | 0.20 | 0.50 | 0.64 | 0.66 | 0.64 | 0.43 | 0.54 | 0.24 |
| D RoFormer | clean-trained | 0.75 | 0.21 | 0.69 | 0.88 | 0.90 | 0.90 | 0.88 | 0.83 | 0.40 |
| D RoFormer | retrained | 0.76 | 0.08 | 0.52 | 0.79 | 0.84 | 0.75 | 0.52 | 0.71 | 0.31 |
| D HT-Demucs | clean-trained | 0.72 | 0.33 | 0.77 | 0.87 | 0.92 | 0.92 | 0.90 | 0.84 | 0.47 |
| D HT-Demucs | retrained | 0.76 | 0.08 | 0.53 | 0.77 | 0.84 | 0.79 | 0.63 | 0.67 | 0.34 |

How sure are the differences? Paired bootstrap over the 16 held-out songs, on the per-song macro (mean of the correct
rates per song; close to, but not the same as, the pooled macro above):

| comparison | mean difference | 95% CI | songs worse |
|---|---|---|---|
| B retrained − A | −0.009 | −0.028 to +0.008 | 9/16 |
| C retrained − B retrained | −0.136 | −0.174 to −0.098 | 15/16 |
| D RoFormer retrained − C retrained | +0.104 | +0.063 to +0.139 | 1/16 |
| D HT-Demucs retrained − C retrained | +0.100 | +0.056 to +0.141 | 1/16 |
| D RoFormer retrained − B retrained | −0.032 | −0.056 to −0.008 | 11/16 |
| D RoFormer − D HT-Demucs, retrained | +0.005 | −0.015 to +0.026 | 8/16 |
| D RoFormer − D HT-Demucs, clean-trained | +0.046 | +0.032 to +0.061 | 0/16 |
| single false alarms: B clean-trained − A | +0.205 | +0.174 to +0.238 | 16/16 |
| single false alarms: D RoFormer − B, clean-trained | −0.065 | −0.083 to −0.047 | 0/16 (all improve) |

Reading the clean-trained rows: the macro hides a **bias**, not a loss of signal. On B the clean detector calls more
of everything "doubled" (singles 0.28, chorus 0.76, but doubles 0.92–0.95), so its macro barely drops. Retraining
moves the threshold back. With hand features the bias becomes a collapse: on C the clean-trained hand detector calls
92% of singles "doubled" (`ladder.md`). WavLM degrades without collapsing.

### 3.2 Level 2: how many takes? (on windows that truly sound doubled)

| rung | train | macro | adt (lower better) | adt_pair | real_unison | adt_tape |
|---|---|---|---|---|---|---|
| A | - | 0.72 | 0.23 | 0.15 | 0.53 | 0.25 |
| B | clean-trained | 0.64 | 0.38 | 0.25 | 0.55 | 0.39 |
| B | retrained | 0.70 | 0.22 | 0.15 | 0.46 | 0.28 |
| C | clean-trained | 0.63 | 0.25 | 0.27 | 0.42 | 0.30 |
| C | retrained | 0.53 | 0.33 | 0.37 | 0.29 | 0.30 |
| D RoFormer | clean-trained | 0.67 | 0.33 | 0.18 | 0.52 | 0.34 |
| D RoFormer | retrained | 0.66 | 0.28 | 0.23 | 0.49 | 0.30 |
| D HT-Demucs | retrained | 0.67 | 0.25 | 0.17 | 0.43 | 0.29 |

Level 2 was already the weak level on clean vocals (per song, real unison goes from 0.00 to 1.00; several songs have
only 1–6 real doubles). With accompaniment, ADT and real unison converge to ~0.3 (chance); after separation the gap
comes back to about two-thirds of its clean size.

### 3.3 Detection vs layer level (test split, 4 songs)

| group | layer level (dB, as generated) | A | B re | C re | D RoFormer re | D HT-Demucs re |
|---|---|---|---|---|---|---|
| adt | −18 to −15 | 0.16 | 0.40 | 0.45 | 0.40 | 0.27 |
| adt | −15 to −12 | 0.20 | 0.52 | 0.42 | 0.45 | 0.50 |
| adt | −12 to −9 | 0.61 | 0.71 | 0.59 | 0.79 | 0.62 |
| adt | −9 to −6 | 0.86 | 0.89 | 0.66 | 0.88 | 0.83 |
| adt | −6 to 0 | 0.99 | 0.95–0.97 | 0.72–0.81 | 0.96–0.97 | 0.93–0.94 |
| real | −18 to −15 | 0.00 | 0.25 | 0.63 | 0.67 | 0.17 |
| real | −15 to −12 | 0.15 | 0.80 | 0.86 | 0.80 | 0.69 |
| real | −12 to −9 | 0.35 | 0.73 | 0.74 | 0.91 | 0.61 |
| real | −9 to −6 | 0.79 | 0.93 | 0.65 | 0.91 | 0.81 |
| real | −6 to 0 | 0.96–0.98 | 0.90–0.96 | 0.74–0.77 | 0.90–0.96 | 0.91–0.93 |

Quiet doubles become **more** detectable after processing. This is a real effect of the mix, not of the detector:
the compressor runs on each track separately and squeezes the loud main take more than the quiet layer. Measured on
60 examples per band (ADT and real doubles), the insert chain raises the layer relative to the main by a median
**+6.1 dB** for layers generated at −18 to −12 dB (10–90%: +0.9 to +9.9), and +1.7 dB (+0.1 to +3.4) for layers at
−6 to 0 dB. A "−15 dB" double is heard at about −9 dB. **This is partly an artefact of where the scene applies the layer level**: the whole level difference is
put on the layer *before* the compressor (faders at unity). In real mixes only part of it is: MixParams' lead
doubles (`results/mixparams/mixparams.md`) sit −9.3 dB under the lead (median), split into a quieter raw recording (median −2.9 dB, before the
compressor) and a lower fader (median −3.9 dB, after it). So B–D hear doubles louder than a real mix with the same
setting would, most of all quiet ones, and the rise of the quiet band here is overstated. A check with the whole
level on the fader (the opposite extreme) is in section 3.5. The level labels stay the generated level (see 6). In C, the loud doubles lose the most
(0.72–0.81 instead of ~0.97): the backing masks what was easy before. The test split has few real-double windows per
bin (75–350), so single cells move a lot.

### 3.4 Silence: false "doubled" on vocal-silent windows

On A this is already 0.35: silent windows are never in training, so the detector's answer there is arbitrary (in
use, a voice-activity gate goes in front). Clean-trained, it rises on every rung (B 0.57, C 0.38, D 0.40–0.47).
Retrained, it does not rise: B 0.35, C 0.24, D 0.31–0.34. On C/D these windows hold accompaniment only, so the
retrained detector does not confuse instruments with a second voice more often than it confuses near-silence.

### 3.5 Level placement check: layer level before vs after the compressor

The scene puts the whole layer level before the per-track compressor (3.3). To size the effect, B and C were
re-rendered with the opposite extreme: the layer enters the inserts at the main take's level and its level is applied
on the fader, after them (`B_fader`, `C_fader`, and `D_melroformer_fader` = `C_fader` separated by Mel-Band
RoFormer on Kaggle; same presets, accompaniment, pan modes, windows and labels, so the comparison is paired). Heard minus generated layer level, median over quiet layers (same 60-example check as 3.3): +6.1 dB before,
0.0 dB after.
Real mixes sit in between (MixParams: about −3 dB of the gap in the recording, −4 dB on the fader).

Leave-one-song-out, WavLM, Level 1 (paired bootstrap over 16 songs on the per-song macro):

| rung | train | macro, level before | macro, level on fader | difference [95% CI] | ADT before → after | single before → after |
|---|---|---|---|---|---|---|
| B | retrained | 0.78 | 0.76 | −0.03 [−0.05, −0.02] | 0.79 → 0.77 | 0.07 → 0.09 |
| C | retrained | 0.65 | 0.61 | −0.04 [−0.06, −0.02] | 0.64 → 0.59 | 0.20 → 0.25 |
| D RoFormer | retrained | 0.76 | 0.73 | −0.03 [−0.05, −0.02] | 0.79 → 0.72 | 0.08 → 0.11 |
| B | clean-trained | 0.75 | 0.74 | −0.00 [−0.01, +0.00] | 0.92 → 0.87 | 0.28 → 0.27 |
| C | clean-trained | 0.63 | 0.61 | −0.02 [−0.02, −0.01] | 0.69 → 0.64 | 0.37 → 0.37 |

Detection-vs-level curve (test split, 4 songs; `scripts/5_evaluate/level_shift.py`): the level at which 50% / 80% of ADT windows
are called doubled, before → after, shift in dB [95% CI, paired bootstrap over examples]:

| rung | train | ADT L50 | shift | ADT L80 | shift |
|---|---|---|---|---|---|
| B | retrained | −14.7 → −12.4 | +2.4 [+0.9, +4.2] | −9.3 → −8.6 | +0.7 [−0.8, +2.2] |
| C | retrained | −13.2 → −12.4 | +0.8 [−0.6, +3.1] | −1.4 → −1.0 | +0.4 [−1.2, +1.9] |
| D RoFormer | retrained | −14.6 → −12.1 | +2.5 [+1.4, +4.0] | −9.6 → −8.2 | +1.4 [+0.7, +2.3] |
| B | clean-trained | −20.8 → −15.5 | +5.3 [+2.9, +10.0] | −15.0 → −11.0 | +4.0 [+2.4, +6.3] |
| C | clean-trained | −22.9 → −18.4 | +4.5 [+1.8, +15.9] | −11.1 → −8.3 | +2.8 [+1.5, +6.8] |

(L values below −18 dB are extrapolated. For real doubles the shifts point the same way, +2 to +5 dB on B, but with
~1,100 test windows the CIs are wide, and on C retrained the curve is too flat for L50 to be defined.)

- **The cleanest measure is the fixed (clean-trained) detector**, since only the audio changes: with the level on the
  fader the ADT curve moves **3–5 dB** toward louder levels on both B and C, ADT detection drops by 0.05 and real
  unison by 0.04 (both rungs, all or most songs), and singles do not change (their audio is identical).
- **Retrained**, the B curve moves ~2.4 dB at its quiet end and not at all at 80%: the change is in the quiet band
  (ADT −15 to −12 dB: 0.52 → 0.28; real −12 to −9 dB: 0.73 → 0.36). On C the test-split curve hardly moves (its
  dependence on level is already weak under the accompaniment), but over 16 songs ADT detection still drops 0.05 and
  singles' false alarms rise 0.05 (same single audio: the retrained detector trades off differently when doubles are
  harder to hear).
- **D (RoFormer, retrained) behaves like B**: macro −0.03 (14 of 16 songs lower), the ADT curve moves +2.5 dB at
  L50 and +1.4 dB at L80, and the loss is again in the quiet band (ADT −15 to −12 dB: 0.45 → 0.25; real −12 to
  −9 dB: 0.91 → 0.67, ~100 windows). Separation does not add to the level effect, it carries it through.
- **So the headline numbers for B, C and D are optimistic by about 0.03–0.04 macro** at most (the fader render is
  the extreme; real mixes sit in between). The ladder's shape does not change: processing costs little,
  accompaniment is the big step (pooled B → C: −0.14 before, −0.15 with the level on the fader; per-song CI
  [−0.19, −0.09]), and separation brings most of it back (C → D on the fader render: +0.11 [+0.06, +0.16]; D vs B:
  −0.03 [−0.05, −0.01]).
  HT-Demucs and the clean-trained detector were not rerun on the fader render (the HT-Demucs stems exist:
  `D_htdemucs_fader`).

## 4. Predictions vs results

Predictions were written down after listening to the scene previews and before any B–D result existed.

**Right:**
- Accompaniment is the most expensive step, for both trainings.
- Reverb and delay tails make single voices look doubled: the main effect on the clean-trained detector (single
  false alarms 0.28 on B).
- RoFormer cuts those tails, so for the clean-trained detector D beats B on singles (0.21 vs 0.28, on all 16 songs;
  HT-Demucs 0.33). That it removes reverb tails matches the listening but was not measured directly.
- D comes back close to B (0.76 vs 0.78).
- For the retrained detectors, most predicted rates were within 0.05 of the results.

**Wrong, or only partly right:**
- The clean-trained bias toward "doubled" was underestimated, and it lifts the doubles too, so the clean-trained
  macro stays within 0.01–0.04 of the retrained one. The bias shows in single false alarms (0.13–0.25 higher on
  every rung), most on B and HT-Demucs, not on C as expected.
- Clean-trained C was expected to collapse toward chance: true for the hand-crafted features, not for WavLM (0.63).
- Level 2 was expected to fail with processing. It holds (0.70 vs 0.72), collapses only with accompaniment (0.53)
  and partly comes back after separation (0.66).
- RoFormer was expected to beat HT-Demucs: only for the clean-trained detector (+0.05); retrained, they are equal.
- Silence false alarms were expected to rise everywhere, most on C: they rise only for the clean-trained detector,
  most on B; retrained, C is the lowest (0.24).

## 5. What the results show

1. **"Detect after separation" is viable.** The double survives in the separated vocal stem well enough to be
   detected: with either separator the detector recovers 0.10 of the 0.14 lost to the accompaniment. (How much of
   the layer's energy the separators keep was not measured directly; the evidence is the detection rate.)
   This is the main result for the proposals and moves the "on clean, isolated vocals" qualifier to "on separated
   vocal stems of synthetic realistic mixes".
2. **A detector must be trained on processed vocals.** The clean detector reads reverb and delay as extra voices.
   Training on processed audio fixes this completely, at no cost in detection.
3. **Separator choice matters for robustness, not for a retrained detector.** RoFormer artefacts disturb a clean
   detector less (fewer reverb tails left), but once trained on the stems both separators give the same result.
4. **Level 2 needs separation, or more data.** It is fragile on clean vocals already and does not survive the
   accompaniment without separation.
5. **What counts as a "quiet" double depends on the mix**, including where the level is set: before the compressor,
   per-track compression lifts quiet layers by ~5 dB, so a borderline threshold defined on generated levels does not
   match what a listener hears in a processed mix.

## 6. Limitations

- **Synthetic mixes.** The accompaniment comes from a different song: key and tempo do not match (audible in the
  previews: "the backing clearly sticks out"). The vocal may be easier to separate, and easier to tell apart from the
  instruments, than in a real song. This is the main reason a real-song test (Cambridge-MT, option 3) still matters.
- **No master bus.** No glue compression or limiter on the full mix; real masters squeeze vocals and accompaniment
  together, which can only make separation and detection harder.
- **The layer level sits before the compressor.** The scene applies the whole generated level to the raw layer, so
  the per-track compressor lifts it (+6.1 dB median for quiet layers, +1.7 dB for loud ones). Real mixes put about
  half of the gap on the fader, after the compressor (3.3). With the whole level on the fader, B, C and D
  (RoFormer) lose 0.03–0.04 macro and the ADT curve moves 3–5 dB for a fixed detector (3.5). Labels and the
  borderline band are unchanged across rungs by design
  (paired comparison), but they describe the input, not the heard mix.
- **Same preset on every track** of an example. Real sessions often process doubles differently (more compression,
  low-cut, less reverb). This probably makes doubles more similar to the lead than in real mixes.
- **DiffVox presets have no stated license** (code is MIT). Fine for this research use; recorded in the run settings.
- **Separator training data: a large MUSDB18 leak is ruled out, a clean separator is not shown.** 5 of the 16
  songs are in MUSDB18 (from MedleyDB v1), so a separator trained on it may have heard their vocals. The C → D gain
  in per-song macro (leave-one-song-out) is about the same on the 5 leaked songs and on the 11 others:

  | separator, detector | 5 leaked songs | 11 other songs | difference [95% CI] |
  |---|---|---|---|
  | RoFormer, retrained | +0.118 | +0.098 | +0.02 [−0.04, +0.08] |
  | HT-Demucs, retrained | +0.111 | +0.095 | +0.02 [−0.05, +0.09] |
  | RoFormer, clean-trained | +0.109 | +0.106 | +0.00 [−0.05, +0.06] |
  | HT-Demucs, clean-trained | +0.069 | +0.057 | +0.01 [−0.05, +0.08] |

  (`scripts/5_evaluate/separator_leak.py`, `results/medleyvox_v2_separator_leak/`. Leaked = the songs listed in the MUSDB18 track list,
  all in its train split; CI = bootstrap over songs within each group.)

  D (RoFormer, retrained) on the 11 songs alone: 0.747, versus 0.750 on all 16. With only 5 leaked songs the CI is
  wide, but it bounds the damage: even if they gained the most the CI allows (+0.085) and the 11 others were clean,
  the 16-song mean would rise by at most 5/16 × 0.085 ≈ 0.03, so the headline numbers stand. A plausible reason the
  leak matters little: the mixes are new (other songs' backing, new processing) and easy to separate anyway.
  Two limits. The groups are not matched (the leaked songs may be harder or easier to separate). And "other" only
  means "not in MUSDB18": HT-Demucs was also trained on 800 unidentified songs, and RoFormer's training data is
  unknown (it may include MedleyDB, or MoisesDB, the source of the backing tracks). If all 16 songs had been heard,
  the comparison would show no difference and say nothing. So the check rules out a large MUSDB18 leak (the known part
  of HT-Demucs' training data), not contamination in general.
- **Model selection is not nested inside leave-one-song-out** (as in v1, section 6). On every rung, C and the WavLM
  layer are chosen on the 4 validation songs, which are also leave-one-song-out folds. At most about 0.005 macro
  optimistic, possibly slightly pessimistic: the chosen Level 1 C is at the edge of the grid (0.001) on every rung
  except B (0.01).
- **16 songs.** Differences under ~0.03 macro are within song-to-song noise (3.1 CIs). Level 2 rests on a few real
  doubles per song.
- **HT-Demucs with shifts=1** (no test-time augmentation), slightly below its best quality.

## 7. Next steps

- **Level placement** (3.5, done for B, C and D RoFormer): for future renders, split the layer level the way real
  mixes do (part before, part after the compressor, drawn from MixParams).
- Real songs: the minimal option 3 on "Not Alone" (Cambridge-MT) would test the same detector on a real multitrack
  with real doubles, real processing and a matching accompaniment.
- Train on processed, separated vocals by default; drop the clean-only detector from future comparisons.
- Re-define the borderline band on the heard level (after the insert chain) if quiet doubles matter for the thesis.

## 8. Reproduce

```
uv run scripts/3_scene/prepare_accompaniment.py
uv run scripts/3_scene/render_scene.py                    # rungs B, C (~30 min, 4 workers)
uv run scripts/3_scene/kaggle_separate.py push                      # then: kaggle kernels push -p <generated_root>/kaggle_stage/kernel
uv run scripts/3_scene/kaggle_separate.py fetch                     # rung D, both separators (Kaggle T4, ~2 h)
uv run scripts/3_scene/scene_previews.py                   # listening previews
uv run scripts/4_features/extract_features.py --what hand  --rung <B|C|D_htdemucs|D_melroformer>
uv run scripts/4_features/extract_features.py --what wavlm --rung <...>
uv run scripts/5_evaluate/baseline.py --loso --rung <...> [--train-rung A]
uv run scripts/5_evaluate/ladder.py
uv run scripts/5_evaluate/wavlm_layers.py                     # which WavLM layer each rung picked
# level placement check (3.5): layer level on the fader, rungs B_fader / C_fader / D_melroformer_fader
uv run scripts/3_scene/render_scene.py --level-at fader
uv run scripts/3_scene/kaggle_separate.py push --suffix _fader      # then kaggle kernels push -p ...; fetch --suffix _fader
uv run scripts/4_features/extract_features.py --what hand|wavlm --rung <B_fader|C_fader|D_melroformer_fader>
uv run scripts/5_evaluate/baseline.py --loso --rung <B_fader|C_fader> [--train-rung A]
uv run scripts/5_evaluate/baseline.py --loso --rung D_melroformer_fader
uv run scripts/5_evaluate/level_shift.py
uv run scripts/5_evaluate/compressor_lift.py                  # heard vs generated layer level (3.3, 3.5)
uv run scripts/5_evaluate/separator_leak.py                   # separator training-data check (6), reads results/
```
