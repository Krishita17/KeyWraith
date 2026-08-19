# Flipper Zero BadUSB payloads (benign, for data generation only)

These DuckyScript payloads exist for **one purpose**: to make a Flipper Zero
emit a stream of *labeled* keystrokes into a text field on **a host you own**, so
the KeyWraith host agent can capture real injected-typing timing data (Tier 2).

## Hard rules (enforced by policy, see [`../../docs/threat_model.md`](../../docs/threat_model.md))

- **Benign only.** Every payload types a clearly-labeled marker phrase. None open
  a shell, run a command, download a file, escalate privileges, or touch
  credentials. This repository ships **no** weaponized payloads and no turnkey
  attack tooling.
- **Only on hardware you own.** Never plug the Flipper into a machine you are not
  authorized to test.
- **No secrets.** Marker text is a fixed nonsense phrase; it never contains real
  passwords, tokens, or personal data.

## Files

| File | Mode | What it does |
|---|---|---|
| `benign_marker_burst.txt` | burst | Types the marker at max speed (`DEFAULT_DELAY 0`). |
| `benign_marker_jittered.txt` | jittered | Types the marker with a small fixed delay. |

## Workflow (Tier 2)

1. Load a payload onto the Flipper (`Apps > USB > BadUSB`).
2. On a host you own, open a plain text editor and focus it.
3. Start the host agent: `python -m keywraith.host_agent --out data/capture.ndjson --seconds 30`.
4. Run the payload; note the wall-clock window (the emission record).
5. Auto-label the capture with `keywraith.labeling.label_session` using that window.
6. The labeled session flows through the **same** feature/detector code as Tier 1.

> The `humanized` injection mode is **not** a DuckyScript payload — DuckyScript has
> no per-key jitter primitive. Humanized timing is produced in software by
> `keywraith.attacker.AdaptiveAttacker`, which is exactly the point of the
> arms-race study: modeling an attacker more capable than stock BadUSB tooling.
