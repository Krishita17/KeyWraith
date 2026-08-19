"""Naive speed-threshold baseline.

This is the standard, non-behavioral BadUSB defense: flag typing that is simply
too fast / too regular to be human. KeyWraith exists partly to show how much a
data-driven behavioral detector beats this, and -- more importantly -- how a
humanized attacker walks straight through it while the behavioral detector still
sees the cadence signature.
"""

from __future__ import annotations

import numpy as np

from keywraith.features import extract_features, FEATURE_NAMES, features_to_vector
from keywraith.synthetic import Session


class SpeedThresholdBaseline:
    """Flag a session as injected if its mean IKI is below a threshold.

    The threshold can be fixed or fit to a target false-positive rate on a
    reference set of human sessions (the deployable way to pick it).
    """

    def __init__(self, iki_threshold_ms: float = 30.0):
        self.iki_threshold_ms = iki_threshold_ms
        self._iki_idx = FEATURE_NAMES.index("iki_mean_ms")

    def fit_to_fpr(self, human_sessions, target_fpr: float = 0.01) -> "SpeedThresholdBaseline":
        """Pick the fastest threshold that keeps human false positives <= target."""
        iki_means = np.array(
            [extract_features(s)["iki_mean_ms"] for s in human_sessions]
        )
        if iki_means.size:
            # Threshold below which at most target_fpr of humans fall.
            self.iki_threshold_ms = float(np.quantile(iki_means, target_fpr))
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        """Return a pseudo-probability in [0,1] (1 = clearly injected)."""
        iki = X[:, self._iki_idx]
        # Smooth ramp around the threshold so ROC/PR curves are meaningful.
        return 1.0 / (1.0 + np.exp((iki - self.iki_threshold_ms) / 5.0))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (X[:, self._iki_idx] < self.iki_threshold_ms).astype(int)

    def predict_session(self, session: Session) -> int:
        vec = features_to_vector(extract_features(session)).reshape(1, -1)
        return int(self.predict(vec)[0])
