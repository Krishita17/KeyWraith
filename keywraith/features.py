"""Behavioral feature extraction from a keystroke session.

These are the signals an EDR agent could compute over a live keystroke stream.
The feature set is a deliberate contribution of the project -- it is documented
in ``docs/feature_set.md`` and each feature below is chosen because human and
injected typing separate along it.

All features are timing- and cadence-derived. No raw text is used, so a feature
row is safe to publish (see the dataset card).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from keywraith.synthetic import Session

# Canonical, ordered feature names. The detector depends on this order.
FEATURE_NAMES: tuple[str, ...] = (
    "iki_mean_ms",
    "iki_std_ms",
    "iki_cv",            # coefficient of variation: the headline discriminator
    "iki_median_ms",
    "iki_min_ms",
    "iki_iqr_ms",
    "iki_entropy",       # Shannon entropy of the binned IKI distribution
    "frac_iki_sub20ms",  # fraction of "superhuman" inter-key intervals
    "iki_autocorr_lag1", # regularity/periodicity of cadence
    "dwell_mean_ms",
    "dwell_std_ms",
    "dwell_cv",
    "flight_mean_ms",
    "flight_std_ms",
    "typing_speed_cps",  # characters per second
    "correction_rate",   # backspaces per key -- machines rarely correct
    "pause_count",       # IKIs above a human "thinking" threshold
    "longest_pause_ms",
    "digraph_var_ratio", # within-digraph vs overall IKI variance
)


def _safe_cv(x: np.ndarray) -> float:
    m = float(np.mean(x)) if x.size else 0.0
    s = float(np.std(x)) if x.size else 0.0
    return s / m if m > 1e-9 else 0.0


def _entropy(x: np.ndarray, bins: int = 24) -> float:
    if x.size < 2:
        return 0.0
    hist, _ = np.histogram(x, bins=bins)
    p = hist.astype(float)
    total = p.sum()
    if total <= 0:
        return 0.0
    p = p / total
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def _autocorr_lag1(x: np.ndarray) -> float:
    if x.size < 3:
        return 0.0
    x0 = x[:-1] - np.mean(x[:-1])
    x1 = x[1:] - np.mean(x[1:])
    denom = np.sqrt(np.sum(x0 ** 2) * np.sum(x1 ** 2))
    if denom < 1e-9:
        return 0.0
    return float(np.sum(x0 * x1) / denom)


PAUSE_THRESHOLD_MS = 500.0


def extract_features(session: Session) -> dict[str, float]:
    """Compute the full feature dictionary for one session."""
    iki = session.inter_key_intervals()
    dwell = session.dwell_times()
    flight = session.flight_times()
    n = session.n_keys

    feats: dict[str, float] = {name: 0.0 for name in FEATURE_NAMES}

    if iki.size:
        feats["iki_mean_ms"] = float(np.mean(iki))
        feats["iki_std_ms"] = float(np.std(iki))
        feats["iki_cv"] = _safe_cv(iki)
        feats["iki_median_ms"] = float(np.median(iki))
        feats["iki_min_ms"] = float(np.min(iki))
        feats["iki_iqr_ms"] = float(np.subtract(*np.percentile(iki, [75, 25])))
        feats["iki_entropy"] = _entropy(iki)
        feats["frac_iki_sub20ms"] = float(np.mean(iki < 20.0))
        feats["iki_autocorr_lag1"] = _autocorr_lag1(iki)
        feats["pause_count"] = float(np.sum(iki > PAUSE_THRESHOLD_MS))
        feats["longest_pause_ms"] = float(np.max(iki))

    if dwell.size:
        feats["dwell_mean_ms"] = float(np.mean(dwell))
        feats["dwell_std_ms"] = float(np.std(dwell))
        feats["dwell_cv"] = _safe_cv(dwell)

    if flight.size:
        feats["flight_mean_ms"] = float(np.mean(flight))
        feats["flight_std_ms"] = float(np.std(flight))

    dur_s = session.duration_ms / 1000.0
    feats["typing_speed_cps"] = float(n / dur_s) if dur_s > 1e-6 else 0.0
    feats["correction_rate"] = float(session.n_corrections / n) if n else 0.0

    # digraph variance ratio: local (consecutive-triple) IKI variance vs global.
    if iki.size >= 4:
        local_vars = [np.var(iki[i:i + 3]) for i in range(iki.size - 2)]
        global_var = np.var(iki) + 1e-9
        feats["digraph_var_ratio"] = float(np.mean(local_vars) / global_var)

    return feats


def features_to_vector(feats: dict[str, float]) -> np.ndarray:
    """Project a feature dict onto the canonical ordered vector."""
    return np.array([feats[name] for name in FEATURE_NAMES], dtype=float)


def sessions_to_matrix(sessions: Sequence[Session]):
    """Return (X, y, ids): feature matrix, binary labels (1=injected), ids."""
    rows = []
    labels = []
    ids = []
    for s in sessions:
        feats = extract_features(s)
        rows.append(features_to_vector(feats))
        labels.append(1 if s.label == "injected" else 0)
        ids.append(s.session_id)
    X = np.vstack(rows) if rows else np.empty((0, len(FEATURE_NAMES)))
    y = np.array(labels, dtype=int)
    return X, y, ids
