# KeyWraith — Architecture

```mermaid
flowchart TB
    subgraph platform[KeyWraith Platform]
        direction TB
        FZ["Flipper Zero<br/>(BadUSB emulator)<br/>benign payloads"] -->|HID keystrokes| HA
        HA["Target host agent<br/>(keystroke capture:<br/>down/up timing, keycode class)"] --> CAP
        FZ -.->|emission log<br/>(payload, window, n_chars)| CAP
        CAP["Capture + auto-labeling<br/>(align host events to<br/>Flipper ground truth)"] --> FE
        SYN["Synthetic stream generator<br/>(human / burst / jittered /<br/>humanized, seeded)"] --> FE
        FE["Feature extraction<br/>(IKI dist, cadence regularity,<br/>dwell, digraph, corrections, pauses)"] --> DET
        DET["Behavioral detector<br/>(human vs injected)"] --> ALERT
        DET --> ARMS
        ATK["Adaptive / humanized attacker<br/>(jitter, variance, pauses, typos)"] -->|red-team| DET
        ATK --> FE
        ALERT["Endpoint alert + explanation<br/>(EDR-style, operator-readable)"]
        ARMS["Evasion cost study<br/>(detection vs humanization)"]
    end
```

## Module map

| Concern | Module |
|---|---|
| Synthetic human/machine keystroke generation | `keywraith/synthetic.py` |
| Adaptive (humanized) attacker + evasion cost | `keywraith/attacker.py` |
| Behavioral feature extraction | `keywraith/features.py` |
| Detector (train / predict / explain / persist) | `keywraith/detector.py` |
| Naive speed-threshold baseline | `keywraith/baseline.py` |
| EDR-style explainable alert | `keywraith/alert.py` |
| Tier-2 host keystroke capture agent | `keywraith/host_agent.py` |
| Tier-2 emission-window auto-labeling | `keywraith/labeling.py` |
| Experiment orchestration (train/eval/arms-race/sim2real) | `keywraith/experiments.py` |
| Figure generation | `keywraith/figures.py` |
| CLI | `keywraith/cli.py` |

## Data flow (Tier 1, no hardware)

1. `synthetic` + `attacker` emit labeled sessions (human, burst, jittered, humanized).
2. `features` turns each session into a 19-dim behavioral vector.
3. `detector` trains on the vectors; `baseline` fits a speed threshold to a 1% human FPR.
4. `experiments.evaluate` reports ROC/PR, per-mode recall, and the sim-to-real proxy.
5. `experiments.arms_race` sweeps humanization and records detection vs attacker cost.
6. `alert` renders an operator-readable endpoint alert for any session.

Tier 2 swaps step 1's synthetic source for `host_agent` captures auto-labeled by
`labeling`, and reuses steps 2–6 unchanged.
