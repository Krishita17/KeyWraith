"""Synthetic keystroke-stream generator.

Produces parameterized human-like and machine-like (BadUSB/HID injection) typing
sessions with high-resolution per-key timing. This is the Tier 1 data source: it
lets the whole pipeline run reproducibly with no hardware and no human subjects.

A *session* is a sequence of key events. Each event carries an absolute
key-down time and key-up time (milliseconds from session start), a coarse
keycode class, and whether it was a correction (backspace). All downstream
features are derived from timing only -- no raw text content is stored, matching
the privacy rule in ``docs/threat_model.md``.

Timing model
------------
Human typing:
  * inter-key intervals (IKI) drawn from a log-normal distribution -- heavy
    right tail, realistic mean of ~140-210 ms;
  * per-digraph latency offsets so common key pairs are faster than rare ones;
  * dwell (hold) times log-normal around ~90 ms;
  * occasional "thinking" pauses (long IKIs);
  * a small correction rate (backspaces) that machine injection lacks.

Machine typing (Rubber Ducky / Flipper BadUSB):
  * ``burst``    -- near-constant IKI at the configured device delay, sub-ms
    jitter, constant dwell, zero corrections (classic max-speed injection);
  * ``jittered`` -- burst plus bounded uniform jitter (a common evasion knob);
  * ``humanized``-- variance, pauses and typos deliberately mimicking a human;
    produced by :mod:`keywraith.attacker`, parameterized by a humanization
    level in [0, 1] that trades detectability for a longer exposure window.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Iterable, Iterator, Sequence

import numpy as np

# Coarse keycode classes -- we never store the literal character, only a class,
# so committed data cannot reconstruct typed text.
KEYCODE_CLASSES = ("letter", "space", "digit", "punct", "backspace")


@dataclass
class KeyEvent:
    """A single key press/release with millisecond timing from session start."""

    down_ms: float
    up_ms: float
    keycode_class: str
    is_correction: bool = False

    @property
    def dwell_ms(self) -> float:
        return self.up_ms - self.down_ms


@dataclass
class Session:
    """A labeled typing session: an ordered list of :class:`KeyEvent`."""

    session_id: str
    label: str  # "human" | "injected"
    mode: str  # "human" | "burst" | "jittered" | "humanized"
    events: list[KeyEvent] = field(default_factory=list)
    # Free-form provenance: humanization level, device delay, generator seed, etc.
    meta: dict = field(default_factory=dict)

    # --- convenience timing views -------------------------------------------------
    def down_times(self) -> np.ndarray:
        return np.array([e.down_ms for e in self.events], dtype=float)

    def dwell_times(self) -> np.ndarray:
        return np.array([e.dwell_ms for e in self.events], dtype=float)

    def inter_key_intervals(self) -> np.ndarray:
        """Key-down to key-down intervals (the primary injection signal)."""
        d = self.down_times()
        return np.diff(d) if d.size > 1 else np.array([], dtype=float)

    def flight_times(self) -> np.ndarray:
        """Previous key-up to current key-down (negative under rollover)."""
        if len(self.events) < 2:
            return np.array([], dtype=float)
        ups = np.array([e.up_ms for e in self.events[:-1]], dtype=float)
        downs = np.array([e.down_ms for e in self.events[1:]], dtype=float)
        return downs - ups

    @property
    def n_keys(self) -> int:
        return len(self.events)

    @property
    def duration_ms(self) -> float:
        if not self.events:
            return 0.0
        return max(e.up_ms for e in self.events) - self.events[0].down_ms

    @property
    def n_corrections(self) -> int:
        return sum(1 for e in self.events if e.is_correction)

    # --- serialization ------------------------------------------------------------
    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Session":
        events = [KeyEvent(**e) for e in d.get("events", [])]
        return cls(
            session_id=d["session_id"],
            label=d["label"],
            mode=d["mode"],
            events=events,
            meta=d.get("meta", {}),
        )


@dataclass
class HumanProfile:
    """Parameters of a synthetic human typist.

    Defaults are grounded in the keystroke-dynamics literature (IKIs on the order
    of 150-200 ms with a coefficient of variation well above 0.4).
    """

    iki_log_mean: float = 5.10       # log-ms; exp(5.10) ~= 164 ms median IKI
    iki_log_sigma: float = 0.55      # spread -> CV well above machine typing
    dwell_log_mean: float = 4.50     # exp(4.50) ~= 90 ms median dwell
    dwell_log_sigma: float = 0.35
    pause_rate: float = 0.03         # fraction of IKIs that become long pauses
    pause_extra_ms: float = 650.0    # mean extra time added on a pause
    correction_rate: float = 0.02    # backspaces per key
    digraph_sigma: float = 0.18      # per-key-pair latency variation


@dataclass
class MachineProfile:
    """Parameters of a BadUSB/HID injection device (e.g. Flipper Zero)."""

    mode: str = "burst"              # "burst" | "jittered"
    device_delay_ms: float = 5.0     # DuckyScript DEFAULT_DELAY-style base IKI
    jitter_ms: float = 0.0           # +/- uniform jitter (jittered mode)
    dwell_ms: float = 3.0            # constant, tiny hold time
    dwell_jitter_ms: float = 0.4


class KeystrokeStreamGenerator:
    """Reproducible generator of human and machine keystroke sessions."""

    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)
        self.seed = seed

    # --- human -------------------------------------------------------------------
    def human_session(
        self,
        n_keys: int,
        profile: HumanProfile | None = None,
        session_id: str | None = None,
    ) -> Session:
        p = profile or HumanProfile()
        rng = self.rng
        # Stable per-digraph latency offset: index keys into a small "keyboard".
        n_classes = 40
        key_ids = rng.integers(0, n_classes, size=n_keys)
        digraph_offset = rng.normal(0.0, p.digraph_sigma, size=(n_classes, n_classes))

        events: list[KeyEvent] = []
        t = 0.0
        prev_key = int(key_ids[0])
        for i in range(n_keys):
            k = int(key_ids[i])
            # inter-key interval
            if i == 0:
                iki = 0.0
            else:
                log_iki = rng.normal(p.iki_log_mean, p.iki_log_sigma)
                log_iki += digraph_offset[prev_key, k]
                iki = float(np.exp(log_iki))
                if rng.random() < p.pause_rate:
                    iki += float(rng.exponential(p.pause_extra_ms))
            t += iki
            dwell = float(np.exp(rng.normal(p.dwell_log_mean, p.dwell_log_sigma)))
            events.append(
                KeyEvent(
                    down_ms=t,
                    up_ms=t + dwell,
                    keycode_class="letter",
                    is_correction=False,
                )
            )
            # corrections: an extra backspace keystroke after a "typo"
            if i > 0 and rng.random() < p.correction_rate:
                log_iki = rng.normal(p.iki_log_mean, p.iki_log_sigma)
                iki = float(np.exp(log_iki))
                t += iki
                dwell = float(np.exp(rng.normal(p.dwell_log_mean, p.dwell_log_sigma)))
                events.append(
                    KeyEvent(
                        down_ms=t,
                        up_ms=t + dwell,
                        keycode_class="backspace",
                        is_correction=True,
                    )
                )
            prev_key = k

        return Session(
            session_id=session_id or self._sid("human"),
            label="human",
            mode="human",
            events=events,
            meta={"profile": "human", "seed": self.seed},
        )

    # --- machine -----------------------------------------------------------------
    def machine_session(
        self,
        n_keys: int,
        profile: MachineProfile | None = None,
        session_id: str | None = None,
    ) -> Session:
        p = profile or MachineProfile()
        rng = self.rng
        events: list[KeyEvent] = []
        t = 0.0
        for i in range(n_keys):
            if i == 0:
                iki = 0.0
            else:
                iki = p.device_delay_ms
                if p.jitter_ms > 0:
                    iki += float(rng.uniform(-p.jitter_ms, p.jitter_ms))
                iki = max(iki, 0.1)
            t += iki
            dwell = p.dwell_ms + float(rng.uniform(-p.dwell_jitter_ms, p.dwell_jitter_ms))
            dwell = max(dwell, 0.1)
            events.append(
                KeyEvent(
                    down_ms=t,
                    up_ms=t + dwell,
                    keycode_class="letter",
                    is_correction=False,
                )
            )
        return Session(
            session_id=session_id or self._sid("injected"),
            label="injected",
            mode=p.mode,
            events=events,
            meta={
                "profile": "machine",
                "mode": p.mode,
                "device_delay_ms": p.device_delay_ms,
                "jitter_ms": p.jitter_ms,
                "seed": self.seed,
            },
        )

    # --- batch helpers -----------------------------------------------------------
    def dataset(
        self,
        n_human: int,
        n_machine: int,
        key_len_range: tuple[int, int] = (60, 400),
        machine_profiles: Sequence[MachineProfile] | None = None,
        human_profile: HumanProfile | None = None,
    ) -> list[Session]:
        """Generate a balanced-ish mixed dataset of human and machine sessions."""
        sessions: list[Session] = []
        lo, hi = key_len_range
        for _ in range(n_human):
            n = int(self.rng.integers(lo, hi + 1))
            sessions.append(self.human_session(n, human_profile))
        profs = list(machine_profiles) if machine_profiles else [
            MachineProfile(mode="burst", device_delay_ms=5.0, jitter_ms=0.0),
            MachineProfile(mode="jittered", device_delay_ms=8.0, jitter_ms=6.0),
            MachineProfile(mode="jittered", device_delay_ms=15.0, jitter_ms=10.0),
        ]
        for i in range(n_machine):
            n = int(self.rng.integers(lo, hi + 1))
            prof = profs[i % len(profs)]
            sessions.append(self.machine_session(n, prof))
        self.rng.shuffle(sessions)
        return sessions

    # --- misc --------------------------------------------------------------------
    _counter = 0

    def _sid(self, prefix: str) -> str:
        KeystrokeStreamGenerator._counter += 1
        return f"{prefix}-{KeystrokeStreamGenerator._counter:06d}"


# --- disk helpers ----------------------------------------------------------------
def save_sessions(sessions: Iterable[Session], path: str) -> None:
    """Write sessions as newline-delimited JSON (NDJSON)."""
    with open(path, "w", encoding="utf-8") as fh:
        for s in sessions:
            fh.write(json.dumps(s.to_dict()) + "\n")


def load_sessions(path: str) -> Iterator[Session]:
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield Session.from_dict(json.loads(line))
