"""Auto-labeling: align a Flipper/BadUSB emission log with host-captured events.

Tier 2 glue. When the Flipper injects a scripted payload, it can log the char
count and the wall-clock window in which it typed. The host agent
(:mod:`keywraith.host_agent`) independently records the keystroke events the OS
saw. This module aligns the two so injected sessions are labeled from ground
truth rather than by hand -- which is what makes the real dataset trustworthy.

The alignment is intentionally simple and auditable: a host session is labeled
``injected`` when its event window overlaps a Flipper emission window and the
observed key count matches the emitted count within tolerance. Everything else
recorded outside an emission window is labeled ``human``.
"""

from __future__ import annotations

from dataclasses import dataclass

from keywraith.synthetic import Session


@dataclass
class EmissionRecord:
    """One Flipper payload emission (ground truth for an injection)."""

    payload_name: str
    start_epoch_ms: float
    end_epoch_ms: float
    n_chars: int
    mode: str = "burst"  # burst | jittered | humanized


def label_session(
    session: Session,
    session_start_epoch_ms: float,
    emissions: list[EmissionRecord],
    count_tolerance: float = 0.15,
) -> Session:
    """Return a copy-labeled session using ground-truth emission windows.

    ``session_start_epoch_ms`` maps the session's 0-based millisecond clock onto
    wall-clock so it can be compared to emission windows.
    """
    start = session_start_epoch_ms
    end = session_start_epoch_ms + session.duration_ms

    for em in emissions:
        overlaps = not (end < em.start_epoch_ms or start > em.end_epoch_ms)
        if not overlaps:
            continue
        expected = max(em.n_chars, 1)
        rel_err = abs(session.n_keys - expected) / expected
        if rel_err <= count_tolerance:
            session.label = "injected"
            session.mode = em.mode
            session.meta["labeled_by"] = "emission_alignment"
            session.meta["payload_name"] = em.payload_name
            session.meta["count_rel_err"] = rel_err
            return session

    session.label = "human"
    session.mode = "human"
    session.meta["labeled_by"] = "no_emission_overlap"
    return session
