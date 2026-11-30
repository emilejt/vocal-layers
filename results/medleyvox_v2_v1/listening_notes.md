# Listening pass: medleyvox_v2 previews (v1 results)

Listened on 2026-11-23, one listener, to `outputs/previews/medleyvox_v2/` (checklist: `previews_checklist.csv`;
the range previews are mono, so every layer is centred). Comments were given as overall notes, not per file.

## Random examples

- **Borderline chorus:** some sound like doubles; `CatMartino_IPromise__duet-seg4__RAW_06_01__chorus` the most
  (depth 0.44, near the top of the borderline band; rate 1.39 Hz). Consistent with the borderline band being
  "ignore" (Level 1 detector calls 73% of borderline chorus doubled vs 46% in the main range).
- Open question raised: chorus and ADT are the same mechanism (a copy through a moving delay) with different
  settings, so an ADT can be set to sound like a chorus. The hard boundary is 1 take vs 2 takes (Level 2);
  chorus vs ADT is a fuzzy perceptual line (Level 1). For reproduction, estimating the effect settings may be
  more useful than a chorus/ADT label. To revisit after the freeze.

## Ranges

- **ADT:** at the quietest labelled level (−12 dB, centred) the double is barely audible. Matches the detector
  (test: 61% of ADT, 35% of real doubles found at −12 to −9 dB). Engineers place lead doubles around there
  (MixParams median −9 dB). To decide after the freeze: whether −12 to −9 dB should become borderline.
- **Tape-style ADT:** the middle sounds fine; the maximum and fastest settings sound like doubles but are not very
  intense, which raises a concern about the gentle end of the range. These previews had no minimum-edge file;
  on the test split the gentlest third of tape examples (wobble ≤ 6 cents) is detected 80% vs 73% for the
  strongest third, so level, not modulation, drives detection. Minimum-edge previews added afterwards.
- **Chorus:** clear difference between "all edges" and "all borderline"; the range looks right.

No change to the v1 results follows from this pass.
