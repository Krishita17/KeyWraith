"""Real-time sliding-window injection detection.

The session-level detector answers "was this whole session injected?". A live EDR
must instead decide *while typing is happening*, over a rolling window of the most
recent keystrokes, and raise an alert the moment the cadence goes machine-like.
:class:`StreamDetector` wraps a trained :class:`~keywraith.detector.BehavioralDetector`
and scores a sliding window, with debouncing so a single noisy window does not
trip an alert.

It works identically on a replayed session (Tier 1) and on live events from
:mod:`keywraith.host_agent` (Tier 2): feed it :class:`~keywraith.synthetic.KeyEvent`
objects one at a time via :meth:`push`, or score a whole session offline with
:meth:`scan_session`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from keywraith.detector import BehavioralDetector
from keywraith.features import extract_features, features_to_vector
from keywraith.synthetic import KeyEvent, Session


@dataclass
class WindowVerdict:
    """Detector output for one sliding window."""

    index: int          # index of the newest key in the window
    n_keys: int
    score: float
    flagged: bool


@dataclass
class StreamDetector:
    """Online windowed detector with alert debouncing.

    Parameters
    ----------
    detector : trained BehavioralDetector
    window : number of most-recent keystrokes scored per step
    step : re-score every ``step`` new keystrokes (1 = every key)
    threshold : score at/above which a window is "injected"; defaults to the
        detector's tuned ``decision_threshold``
    consecutive : how many flagged windows in a row raise a sustained alert
        (debounce against a single noisy window)
    """

    detector: BehavioralDetector
    window: int = 40
    step: int = 5
    threshold: float | None = None
    consecutive: int = 3

    _buf: deque = field(default_factory=deque, init=False, repr=False)
    _since_score: int = field(default=0, init=False, repr=False)
    _run: int = field(default=0, init=False, repr=False)
    alerted: bool = field(default=False, init=False)

    def __post_init__(self):
        if self.window < 5:
            raise ValueError("window must be >= 5 keystrokes")
        self._buf = deque(maxlen=self.window)
        if self.threshold is None:
            self.threshold = self.detector.decision_threshold

    def reset(self) -> None:
        self._buf.clear()
        self._since_score = 0
        self._run = 0
        self.alerted = False

    def push(self, event: KeyEvent) -> WindowVerdict | None:
        """Feed one keystroke; returns a verdict when a window is (re)scored."""
        self._buf.append(event)
        self._since_score += 1
        if len(self._buf) < self.window or self._since_score < self.step:
            return None
        self._since_score = 0
        return self._score_current(index=len(self._buf) - 1)

    def _score_current(self, index: int) -> WindowVerdict:
        win = Session("window", "unlabeled", "unknown", list(self._buf))
        vec = features_to_vector(extract_features(win)).reshape(1, -1)
        score = float(self.detector.predict_proba(vec)[0])
        flagged = score >= self.threshold
        self._run = self._run + 1 if flagged else 0
        if self._run >= self.consecutive:
            self.alerted = True
        return WindowVerdict(index=index, n_keys=win.n_keys, score=score, flagged=flagged)

    def scan_session(self, session: Session) -> dict:
        """Offline: slide the window across a whole session.

        Returns per-window verdicts plus the time-to-detection: how many
        keystrokes elapsed before a sustained (debounced) alert fired. Windows
        are scored in a single batched prediction for speed; the online
        :meth:`push` path is exactly equivalent, one key at a time.
        """
        self.reset()
        events = session.events
        # Positions at which a full window is (re)scored -- same cadence as push().
        idxs = [i for i in range(self.window - 1, len(events))
                if (i - (self.window - 1)) % self.step == 0]
        if not idxs:
            return {
                "session_id": session.session_id, "label": session.label,
                "n_windows": 0, "flagged_fraction": 0.0, "mean_score": 0.0,
                "max_score": 0.0, "sustained_alert": False,
                "detect_at_keystroke": None, "verdicts": [],
            }

        mats = np.vstack([
            features_to_vector(
                extract_features(Session("w", "unlabeled", "unknown",
                                         events[i - self.window + 1:i + 1]))
            )
            for i in idxs
        ])
        scores_all = self.detector.predict_proba(mats)

        verdicts: list[WindowVerdict] = []
        detect_at = None
        run = 0
        for i, score in zip(idxs, scores_all):
            flagged = bool(score >= self.threshold)
            run = run + 1 if flagged else 0
            if run >= self.consecutive:
                self.alerted = True
            verdicts.append(WindowVerdict(index=i, n_keys=self.window,
                                          score=float(score), flagged=flagged))
            if detect_at is None and self.alerted:
                detect_at = i + 1
        scores = [v.score for v in verdicts]
        return {
            "session_id": session.session_id,
            "label": session.label,
            "n_windows": len(verdicts),
            "flagged_fraction": float(np.mean([v.flagged for v in verdicts])) if verdicts else 0.0,
            "mean_score": float(np.mean(scores)) if scores else 0.0,
            "max_score": float(np.max(scores)) if scores else 0.0,
            "sustained_alert": self.alerted,
            "detect_at_keystroke": detect_at,
            "verdicts": verdicts,
        }
