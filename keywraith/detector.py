"""Behavioral BadUSB/HID-injection detector.

Classifies a typing session as genuine-human vs machine-injected from the
engineered timing features in :mod:`keywraith.features`. This is the logic an
EDR agent would run over a live keystroke stream.

The default model is a calibrated random forest on standardized features -- it
is strong on tabular timing features, gives per-feature importances for the
explainable endpoint alert, and trains in well under a second on the synthetic
dataset. A logistic-regression variant is available for a fully linear,
inspectable baseline.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from keywraith.features import FEATURE_NAMES, extract_features, features_to_vector
from keywraith.synthetic import Session


@dataclass
class Explanation:
    """Per-session explanation attached to an endpoint alert."""

    score: float
    verdict: str  # "injected" | "human"
    top_features: list[tuple[str, float, float]]  # (name, value, contribution)


class BehavioralDetector:
    """Train / predict / explain wrapper around an sklearn pipeline."""

    def __init__(self, model: str = "random_forest", random_state: int = 17):
        self.model_kind = model
        self.random_state = random_state
        self.feature_names = list(FEATURE_NAMES)
        if model == "random_forest":
            clf = RandomForestClassifier(
                n_estimators=300,
                max_depth=None,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=random_state,
                n_jobs=-1,
            )
        elif model == "logistic":
            clf = LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=random_state,
            )
        else:
            raise ValueError(f"unknown model kind: {model!r}")
        self.pipeline: Pipeline = Pipeline(
            [("scale", StandardScaler()), ("clf", clf)]
        )
        self._fitted = False

    # --- training ----------------------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray) -> "BehavioralDetector":
        self.pipeline.fit(X, y)
        # Per-feature "injected direction": +1 if the feature is on average
        # larger for injected sessions, -1 if smaller. Random-forest importances
        # are unsigned, so we use this to orient the explanation ("pushes
        # injected" vs "pushes human") in a way an analyst can trust.
        y = np.asarray(y)
        if (y == 1).any() and (y == 0).any():
            diff = X[y == 1].mean(axis=0) - X[y == 0].mean(axis=0)
            self.class_direction_ = np.sign(diff)
        else:
            self.class_direction_ = np.ones(X.shape[1])
        self._fitted = True
        return self

    # --- inference ---------------------------------------------------------------
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return P(injected) for each row."""
        self._check_fitted()
        return self.pipeline.predict_proba(X)[:, 1]

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)

    def score_session(self, session: Session, threshold: float = 0.5) -> Explanation:
        """Score one session and explain the decision for an operator."""
        feats = extract_features(session)
        vec = features_to_vector(feats).reshape(1, -1)
        score = float(self.predict_proba(vec)[0])
        verdict = "injected" if score >= threshold else "human"
        top = self._explain(vec[0])
        return Explanation(score=score, verdict=verdict, top_features=top)

    # --- explainability ----------------------------------------------------------
    def global_importances(self) -> list[tuple[str, float]]:
        """Model-level feature importances, most influential first."""
        self._check_fitted()
        clf = self.pipeline.named_steps["clf"]
        if hasattr(clf, "feature_importances_"):
            imp = clf.feature_importances_
        else:  # logistic: absolute standardized coefficients
            imp = np.abs(clf.coef_[0])
        order = np.argsort(imp)[::-1]
        return [(self.feature_names[i], float(imp[i])) for i in order]

    def _explain(self, vec: np.ndarray) -> list[tuple[str, float, float]]:
        """Local attribution: standardized deviation x global importance."""
        scaler: StandardScaler = self.pipeline.named_steps["scale"]
        clf = self.pipeline.named_steps["clf"]
        z = (vec - scaler.mean_) / np.sqrt(scaler.var_ + 1e-12)
        direction = getattr(self, "class_direction_", np.ones_like(z))
        if hasattr(clf, "feature_importances_"):
            # Signed so that a value moved in the injected direction, on an
            # important feature, yields a positive "pushes-injected" contribution.
            contrib = z * clf.feature_importances_ * direction
        else:
            contrib = z * clf.coef_[0]
        order = np.argsort(np.abs(contrib))[::-1][:5]
        return [
            (self.feature_names[i], float(vec[i]), float(contrib[i]))
            for i in order
        ]

    # --- persistence -------------------------------------------------------------
    def save(self, path: str) -> None:
        self._check_fitted()
        with open(path, "wb") as fh:
            pickle.dump(
                {
                    "pipeline": self.pipeline,
                    "model_kind": self.model_kind,
                    "feature_names": self.feature_names,
                },
                fh,
            )

    @classmethod
    def load(cls, path: str) -> "BehavioralDetector":
        with open(path, "rb") as fh:
            blob = pickle.load(fh)
        det = cls(model=blob["model_kind"])
        det.pipeline = blob["pipeline"]
        det.feature_names = blob["feature_names"]
        det._fitted = True
        return det

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("detector is not fitted; call fit() first")
