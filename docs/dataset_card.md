# KeyWraith — Dataset Card

## Summary

A labeled dataset of **human-vs-injected** keystroke sessions for training and
evaluating behavioral BadUSB/HID-injection detectors, including **humanized**
(adversarially evasive) injection variants. This scarcity — a labeled corpus that
covers not just burst injection but a graded humanization sweep — is a core
contribution of KeyWraith.

## Composition

Each **session** is an ordered list of key events with millisecond timing:
key-down time, key-up time, a coarse keycode class, and a correction flag.

| Class | `label` | Modes | Source |
|---|---|---|---|
| Genuine human | `human` | `human` | Synthetic generator (Tier 1) or consented real captures (Tier 2) |
| Machine injection | `injected` | `burst`, `jittered` | Synthetic generator, or Flipper Zero benign payloads (Tier 2) |
| Adaptive injection | `injected` | `humanized` | `keywraith.attacker.AdaptiveAttacker`, humanization level ∈ [0, 1] |

## Provenance / tiers

- **Tier 1 (default, in-repo):** fully synthetic, produced by
  `keywraith.synthetic` + `keywraith.attacker` from a fixed seed. No hardware, no
  human subjects. Regenerate with `python scripts/generate_dataset.py`.
- **Tier 2:** real Flipper injections captured by `keywraith.host_agent` on a
  host the author owns, auto-labeled by `keywraith.labeling` against the Flipper's
  emission windows; plus a small set of consented real human captures.

## Privacy & de-identification

- **No raw text is ever stored.** Only timing and a coarse keycode *class*
  (`letter`/`space`/`digit`/`punct`/`backspace`) are recorded, so no session can
  reconstruct the characters typed.
- **No credentials, ever.** See [`threat_model.md`](threat_model.md) §4.
- **What is committed:** the synthetic NDJSON dataset and a de-identified
  feature-level CSV (`data/features.csv`). Raw Tier-2 captures are git-ignored and
  stay local.

## Fields (feature CSV)

`session_id, label, mode,` followed by the 19 behavioral features documented in
[`feature_set.md`](feature_set.md).

## Known limitations

- Tier 1 is synthetic; absolute numbers reflect the generator's assumptions. The
  **sim-to-real gap** is measured, not hidden (see the evaluation plan in the
  README).
- The human profile is parameterized from typical keystroke-dynamics ranges, not
  a specific population; fast/metronomic typists are the main false-positive risk
  and are evaluated explicitly.

## License

Released under the repository's MIT license. If you use it, please cite via
[`../CITATION.cff`](../CITATION.cff).
