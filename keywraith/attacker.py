"""Adaptive / humanized injection attacker (red-team component).

This is the novel loop. A naive BadUSB payload types in a burst: constant, tiny
inter-key intervals, no dwell variation, no corrections. That is trivially
separable from human typing. An *adaptive* attacker deliberately slows down and
adds human-like variance, pauses, and typos to slip past a behavioral detector.

Every step toward "looking human" costs the attacker time on target -- a longer
exposure window in which the injection can be interrupted or noticed. The
``humanization_level`` in [0, 1] is that knob, and :meth:`evasion_cost`
quantifies the price. The headline research figure is detection rate vs this
knob, produced by ``scripts/evasion_arms_race.py``.

Nothing here emits a real payload. It emits *timing* sessions with the
``humanized`` mode label, used only to train and stress-test the defense.
"""

from __future__ import annotations

import numpy as np

from keywraith.synthetic import KeyEvent, Session, HumanProfile, MachineProfile


class AdaptiveAttacker:
    """Generates humanized injection sessions parameterized by a stealth level."""

    # Fraction of the humanization budget spent reaching human *rate* before
    # any human *texture* is added. Below this, cadence stays machine-regular.
    SPEED_PHASE = 0.4

    def __init__(self, seed: int | None = None, human_ref: HumanProfile | None = None):
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.human_ref = human_ref or HumanProfile()

    def humanized_session(
        self,
        n_keys: int,
        humanization_level: float,
        base: MachineProfile | None = None,
        session_id: str | None = None,
    ) -> Session:
        """Inject ``n_keys`` keystrokes, morphing burst -> human as level -> 1.

        The attacker is modelled as two-phase, which mirrors real evasion
        economics. Slowing the inter-key *rate* is cheap and is the obvious way
        to beat a speed threshold, so it happens first (``h_speed``). Acquiring
        human *texture* -- IKI variance, dwell variation, thinking pauses, and
        typos -- is what actually fools a behavioral detector and is harder, so
        it lags (``h_texture``). The consequence, measured by the arms race: a
        moderately humanized attacker walks through the speed baseline while the
        behavioral detector still sees machine-perfect cadence.
        """
        h = max(0.0, min(1.0, float(humanization_level)))
        base = base or MachineProfile(mode="burst", device_delay_ms=5.0)
        ref = self.human_ref
        rng = self.rng

        # Phase 1 (h: 0 -> ~0.4): slow the rate to human. Phase 2 (0.4 -> 1.0):
        # add the human-like texture a detector keys on.
        h_speed = min(1.0, h / self.SPEED_PHASE)
        h_texture = max(0.0, (h - self.SPEED_PHASE) / (1.0 - self.SPEED_PHASE))

        log_mean = _lerp(np.log(max(base.device_delay_ms, 0.5)), ref.iki_log_mean, h_speed)
        log_sigma = _lerp(0.02, ref.iki_log_sigma, h_texture)
        dwell_log_mean = _lerp(np.log(max(base.dwell_ms, 0.5)), ref.dwell_log_mean, h_texture)
        dwell_log_sigma = _lerp(0.02, ref.dwell_log_sigma, h_texture)
        pause_rate = _lerp(0.0, ref.pause_rate, h_texture)
        correction_rate = _lerp(0.0, ref.correction_rate, h_texture)

        events: list[KeyEvent] = []
        t = 0.0
        for i in range(n_keys):
            if i == 0:
                iki = 0.0
            else:
                iki = float(np.exp(rng.normal(log_mean, log_sigma)))
                if rng.random() < pause_rate:
                    iki += float(rng.exponential(ref.pause_extra_ms))
            t += iki
            dwell = float(np.exp(rng.normal(dwell_log_mean, dwell_log_sigma)))
            events.append(
                KeyEvent(down_ms=t, up_ms=t + dwell, keycode_class="letter")
            )
            if i > 0 and rng.random() < correction_rate:
                iki = float(np.exp(rng.normal(log_mean, log_sigma)))
                t += iki
                dwell = float(np.exp(rng.normal(dwell_log_mean, dwell_log_sigma)))
                events.append(
                    KeyEvent(
                        down_ms=t,
                        up_ms=t + dwell,
                        keycode_class="backspace",
                        is_correction=True,
                    )
                )

        return Session(
            session_id=session_id or f"humanized-{h:.2f}-{rng.integers(1_000_000):06d}",
            label="injected",
            mode="humanized",
            events=events,
            meta={
                "profile": "adaptive_attacker",
                "humanization_level": h,
                "seed": self.seed,
            },
        )

    def evasion_cost(self, n_keys: int, humanization_level: float) -> dict[str, float]:
        """Estimate the attacker's time cost at a given stealth level.

        Returns the expected on-target duration and its multiple over a pure
        burst injection -- the "exposure window" the attacker pays to look human.
        """
        h = max(0.0, min(1.0, float(humanization_level)))
        ref = self.human_ref
        h_speed = min(1.0, h / self.SPEED_PHASE)
        h_texture = max(0.0, (h - self.SPEED_PHASE) / (1.0 - self.SPEED_PHASE))
        burst_iki = 5.0  # ms, reference burst delay
        human_iki = float(np.exp(ref.iki_log_mean + 0.5 * ref.iki_log_sigma ** 2))
        expected_iki = _lerp(burst_iki, human_iki, h_speed)
        # thinking pauses are part of the (costly) texture phase
        pause_rate = _lerp(0.0, ref.pause_rate, h_texture)
        expected_iki += pause_rate * ref.pause_extra_ms
        duration_ms = expected_iki * max(n_keys - 1, 0)
        burst_ms = burst_iki * max(n_keys - 1, 0)
        return {
            "humanization_level": h,
            "expected_iki_ms": expected_iki,
            "duration_ms": duration_ms,
            "duration_s": duration_ms / 1000.0,
            "slowdown_x": (duration_ms / burst_ms) if burst_ms > 0 else float("inf"),
        }


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t
