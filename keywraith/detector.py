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

import hashlib
import json
import os
import pickle
import warnings
from dataclasses import dataclass

import numpy as np

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from keywraith import __version__
from keywraith.features import FEATURE_NAMES, extract_features, features_to_vector
from keywraith.synthetic import Session

# Bumped whenever the on-disk model format changes, so an old artifact loaded by
# a newer KeyWraith fails loudly instead of silently misbehaving.
MODEL_FORMAT_VERSION = 2

MODEL_KINDS = ("random_forest", "gradient_boosting", "logistic")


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
        elif model == "gradient_boosting":
            clf = GradientBoostingClassifier(
                n_estimators=250,
                learning_rate=0.05,
                max_depth=3,
                subsample=0.9,
                random_state=random_state,
            )
        elif model == "logistic":
            clf = LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=random_state,
            )
        else:
            raise ValueError(
                f"unknown model kind: {model!r} (choose one of {MODEL_KINDS})"
            )
        self.pipeline: Pipeline = Pipeline(
            [("scale", StandardScaler()), ("clf", clf)]
        )
        self._fitted = False
        # Operating point selected for deployment; 0.5 until tuned to a target FPR.
        self.decision_threshold = 0.5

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

    def tune_threshold(self, X: np.ndarray, y: np.ndarray, target_fpr: float = 0.01) -> float:
        """Pick and store the decision threshold meeting a target false-positive rate.

        Deployability hinges on not flagging fast human typists, so an operator
        usually fixes a tolerable false-alarm rate and reads off the threshold.
        """
        self._check_fitted()
        X = self._validate_X(X)
        scores = self.predict_proba(X)
        fpr, tpr, thr = roc_curve(y, scores)
        ok = np.where(fpr <= target_fpr)[0]
        # Among thresholds meeting the FPR budget, take the one with best recall.
        best = ok[np.argmax(tpr[ok])] if ok.size else int(np.argmin(fpr))
        self.decision_threshold = float(np.clip(thr[best], 0.0, 1.0))
        return self.decision_threshold

    # --- inference ---------------------------------------------------------------
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return P(injected) for each row."""
        self._check_fitted()
        X = self._validate_X(X)
        return self.pipeline.predict_proba(X)[:, 1]

    def predict(self, X: np.ndarray, threshold: float | None = None) -> np.ndarray:
        thr = self.decision_threshold if threshold is None else threshold
        return (self.predict_proba(X) >= thr).astype(int)

    def score_session(self, session: Session, threshold: float | None = None) -> Explanation:
        """Score one session and explain the decision for an operator."""
        thr = self.decision_threshold if threshold is None else threshold
        feats = extract_features(session)
        vec = features_to_vector(feats).reshape(1, -1)
        score = float(self.predict_proba(vec)[0])
        verdict = "injected" if score >= thr else "human"
        top = self._explain(vec[0])
        return Explanation(score=score, verdict=verdict, top_features=top)

    def _validate_X(self, X: np.ndarray) -> np.ndarray:
        """Guard against malformed feature matrices before they reach sklearn."""
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError(f"expected a 2-D feature matrix, got shape {X.shape}")
        if X.shape[1] != len(self.feature_names):
            raise ValueError(
                f"expected {len(self.feature_names)} features, got {X.shape[1]}"
            )
        if not np.all(np.isfinite(X)):
            raise ValueError("feature matrix contains NaN or inf values")
        return X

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
    #
    # SECURITY: a saved model is a Python pickle (that is how scikit-learn
    # serializes estimators). Unpickling runs arbitrary code, so a substituted or
    # tampered model file is a code-execution vector. Two mitigations:
    #   1. `save()` writes a `<model>.sha256` sidecar with the file digest.
    #   2. `load()` verifies that digest by default and refuses to unpickle a
    #      file whose hash does not match, catching tampering/corruption.
    # This is integrity, not authenticity -- still only load models you trust.
    def save(self, path: str) -> str:
        self._check_fitted()
        blob = {
            "format_version": MODEL_FORMAT_VERSION,
            "keywraith_version": __version__,
            "pipeline": self.pipeline,
            "model_kind": self.model_kind,
            "feature_names": self.feature_names,
            "decision_threshold": self.decision_threshold,
            "class_direction": getattr(self, "class_direction_", None),
        }
        data = pickle.dumps(blob, protocol=pickle.HIGHEST_PROTOCOL)
        with open(path, "wb") as fh:
            fh.write(data)
        digest = hashlib.sha256(data).hexdigest()
        with open(path + ".sha256", "w", encoding="utf-8") as fh:
            fh.write(f"{digest}  {os.path.basename(path)}\n")
        return digest

    @classmethod
    def load(cls, path: str, verify: bool = True, trusted: bool = True) -> "BehavioralDetector":
        """Load a saved detector.

        ``verify`` checks the ``.sha256`` sidecar and refuses a mismatched or
        (by default) missing digest. ``trusted`` must remain True to acknowledge
        that loading unpickles code; loading an untrusted model is refused.
        """
        if not trusted:
            raise ValueError(
                "refusing to load a model marked untrusted: unpickling executes "
                "code; only load models from a source you trust"
            )
        with open(path, "rb") as fh:
            data = fh.read()
        actual = hashlib.sha256(data).hexdigest()
        if verify:
            expected = cls._read_sidecar_digest(path + ".sha256")
            if expected is None:
                raise ValueError(
                    f"integrity sidecar {path}.sha256 not found; pass verify=False "
                    "to load without an integrity check (not recommended)"
                )
            if not _consttime_eq(actual, expected):
                raise ValueError(
                    "model integrity check FAILED: sha256 does not match the "
                    f"sidecar (file may be tampered or corrupt).\n  expected {expected}\n  actual   {actual}"
                )
        blob = pickle.loads(data)
        fmt = blob.get("format_version")
        if fmt != MODEL_FORMAT_VERSION:
            warnings.warn(
                f"model format v{fmt} != expected v{MODEL_FORMAT_VERSION}; "
                "load may be unreliable",
                RuntimeWarning,
            )
        det = cls(model=blob["model_kind"])
        det.pipeline = blob["pipeline"]
        det.feature_names = blob["feature_names"]
        det.decision_threshold = blob.get("decision_threshold", 0.5)
        cd = blob.get("class_direction")
        if cd is not None:
            det.class_direction_ = np.asarray(cd)
        det._fitted = True
        return det

    @staticmethod
    def _read_sidecar_digest(sidecar_path: str) -> str | None:
        if not os.path.exists(sidecar_path):
            return None
        with open(sidecar_path, "r", encoding="utf-8") as fh:
            first = fh.readline().strip()
        return first.split()[0] if first else None

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("detector is not fitted; call fit() first")


def _consttime_eq(a: str, b: str) -> bool:
    """Constant-time string comparison for digest checking."""
    import hmac

    return hmac.compare_digest(a, b)
