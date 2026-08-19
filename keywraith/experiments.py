"""Reusable experiment routines shared by the CLI and the scripts/.

Keeping the dataset-build, train, evaluate and arms-race logic here (rather than
duplicated across scripts) means every entry point runs the exact same code and
the results are reproducible from a single seed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from keywraith.synthetic import KeystrokeStreamGenerator, MachineProfile, HumanProfile
from keywraith.features import sessions_to_matrix
from keywraith.detector import BehavioralDetector
from keywraith.baseline import SpeedThresholdBaseline
from keywraith.attacker import AdaptiveAttacker

# Injection modes we synthesize for training + per-mode evaluation.
DEFAULT_MACHINE_PROFILES = [
    MachineProfile(mode="burst", device_delay_ms=5.0, jitter_ms=0.0),
    MachineProfile(mode="jittered", device_delay_ms=8.0, jitter_ms=6.0),
    MachineProfile(mode="jittered", device_delay_ms=18.0, jitter_ms=12.0),
]


@dataclass
class TrainedBundle:
    detector: BehavioralDetector
    baseline: SpeedThresholdBaseline
    X_test: np.ndarray
    y_test: np.ndarray
    ids_test: list


def build_dataset(
    n_human: int = 1500,
    n_machine: int = 1500,
    humanized_fraction: float = 0.25,
    humanized_level_range: tuple[float, float] = (0.2, 0.9),
    seed: int = 17,
):
    """Build a mixed dataset of human, burst/jittered, and humanized sessions.

    ``humanized_level_range`` bounds the attacker strength the detector is
    trained against. The default trains across the whole sweep *except* the
    fully-humanized extreme, so maximal evasion stays out-of-distribution; the
    adversarial-retraining experiment varies this range deliberately.
    """
    gen = KeystrokeStreamGenerator(seed=seed)
    attacker = AdaptiveAttacker(seed=seed + 1)
    sessions = []

    for _ in range(n_human):
        n = int(gen.rng.integers(60, 401))
        sessions.append(gen.human_session(n))

    n_humanized = int(n_machine * humanized_fraction)
    n_plain = n_machine - n_humanized
    for i in range(n_plain):
        n = int(gen.rng.integers(60, 401))
        prof = DEFAULT_MACHINE_PROFILES[i % len(DEFAULT_MACHINE_PROFILES)]
        sessions.append(gen.machine_session(n, prof))
    lo, hi = humanized_level_range
    for _ in range(n_humanized):
        n = int(gen.rng.integers(60, 401))
        level = float(attacker.rng.uniform(lo, hi))
        sessions.append(attacker.humanized_session(n, level))

    gen.rng.shuffle(sessions)
    return sessions


def train(
    sessions=None,
    model: str = "random_forest",
    test_size: float = 0.3,
    seed: int = 17,
    **dataset_kwargs,
) -> TrainedBundle:
    if sessions is None:
        sessions = build_dataset(seed=seed, **dataset_kwargs)
    X, y, ids = sessions_to_matrix(sessions)
    X_tr, X_te, y_tr, y_te, id_tr, id_te = train_test_split(
        X, y, ids, test_size=test_size, random_state=seed, stratify=y
    )
    det = BehavioralDetector(model=model, random_state=seed).fit(X_tr, y_tr)
    # Fix the operating point to a 1% false-alarm budget on the training split.
    det.tune_threshold(X_tr, y_tr, target_fpr=0.01)

    # Fit the baseline threshold to a 1% FPR on training-human sessions.
    human_train = [s for s in sessions if s.label == "human"][: max(50, len(sessions) // 4)]
    base = SpeedThresholdBaseline().fit_to_fpr(human_train, target_fpr=0.01)

    return TrainedBundle(det, base, X_te, y_te, id_te)


def evaluate(bundle: TrainedBundle) -> dict:
    """Full metric bundle for the detector and the naive baseline on the test set."""
    det, base = bundle.detector, bundle.baseline
    X, y = bundle.X_test, bundle.y_test

    det_scores = det.predict_proba(X)
    base_scores = base.score(X)

    out = {"detector": _metrics(y, det_scores), "baseline": _metrics(y, base_scores)}
    out["detector"]["roc_curve"] = _roc_points(y, det_scores)
    out["baseline"]["roc_curve"] = _roc_points(y, base_scores)
    out["detector"]["pr_curve"] = _pr_points(y, det_scores)
    out["global_importances"] = det.global_importances()
    return out


def _metrics(y, scores, threshold: float = 0.5) -> dict:
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {
        "roc_auc": float(roc_auc_score(y, scores)) if len(set(y)) > 1 else float("nan"),
        "avg_precision": float(average_precision_score(y, scores)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "false_positive_rate": float(fpr),
        "threshold": threshold,
    }


def _roc_points(y, scores):
    fpr, tpr, _ = roc_curve(y, scores)
    return {"fpr": fpr.tolist(), "tpr": tpr.tolist()}


def _pr_points(y, scores):
    prec, rec, _ = precision_recall_curve(y, scores)
    return {"precision": prec.tolist(), "recall": rec.tolist()}


def per_mode_metrics(bundle: TrainedBundle, seed: int = 99) -> dict:
    """Evaluate detection separately per injection mode, vs a shared human set."""
    gen = KeystrokeStreamGenerator(seed=seed)
    attacker = AdaptiveAttacker(seed=seed + 5)
    det, base = bundle.detector, bundle.baseline

    humans = [gen.human_session(int(gen.rng.integers(60, 401))) for _ in range(400)]
    from keywraith.features import sessions_to_matrix as s2m

    modes = {
        "burst": [gen.machine_session(int(gen.rng.integers(60, 401)),
                                      MachineProfile(mode="burst", device_delay_ms=5.0))
                  for _ in range(400)],
        "jittered": [gen.machine_session(int(gen.rng.integers(60, 401)),
                                         MachineProfile(mode="jittered", device_delay_ms=12.0, jitter_ms=10.0))
                     for _ in range(400)],
        "humanized": [attacker.humanized_session(int(gen.rng.integers(60, 401)),
                                                 float(attacker.rng.uniform(0.5, 0.85)))
                      for _ in range(400)],
    }

    Xh, yh, _ = s2m(humans)
    results = {}
    for mode, atk in modes.items():
        Xa, ya, _ = s2m(atk)
        X = np.vstack([Xh, Xa])
        y = np.concatenate([yh, ya])
        results[mode] = {
            "detector": _metrics(y, det.predict_proba(X)),
            "baseline": _metrics(y, base.score(X)),
        }
    return results


def arms_race(
    bundle: TrainedBundle,
    levels=None,
    n_per_level: int = 400,
    n_keys_range=(60, 400),
    seed: int = 123,
) -> dict:
    """Sweep humanization level; report detection rate and attacker time cost."""
    if levels is None:
        levels = [round(x, 2) for x in np.linspace(0.0, 1.0, 11)]
    gen = KeystrokeStreamGenerator(seed=seed)
    attacker = AdaptiveAttacker(seed=seed + 7)
    det, base = bundle.detector, bundle.baseline
    from keywraith.features import sessions_to_matrix as s2m

    lo, hi = n_keys_range
    rows = []
    for level in levels:
        atk = [
            attacker.humanized_session(int(gen.rng.integers(lo, hi + 1)), level)
            for _ in range(n_per_level)
        ]
        Xa, _, _ = s2m(atk)
        det_flag = float(np.mean(det.predict(Xa)))      # detection rate (recall)
        base_flag = float(np.mean(base.predict(Xa)))
        avg_keys = int(np.mean([s.n_keys for s in atk]))
        cost = attacker.evasion_cost(avg_keys, level)
        rows.append(
            {
                "humanization_level": level,
                "detector_detection_rate": det_flag,
                "baseline_detection_rate": base_flag,
                "attacker_duration_s": cost["duration_s"],
                "attacker_slowdown_x": cost["slowdown_x"],
            }
        )
    return {"levels": levels, "rows": rows}


def _detection_by_level(detector, levels, n_per_level, seed):
    """Detection rate of a detector across a humanization sweep."""
    gen = KeystrokeStreamGenerator(seed=seed)
    attacker = AdaptiveAttacker(seed=seed + 7)
    from keywraith.features import sessions_to_matrix as s2m

    rates = []
    for level in levels:
        atk = [
            attacker.humanized_session(int(gen.rng.integers(60, 401)), level)
            for _ in range(n_per_level)
        ]
        Xa, _, _ = s2m(atk)
        rates.append(float(np.mean(detector.predict(Xa))))
    return rates


def adversarial_retrain(
    model: str = "random_forest",
    levels=None,
    n_per_level: int = 300,
    seed: int = 17,
) -> dict:
    """The arms-race payoff: does evasion-aware retraining recover detection?

    Trains a *standard* detector that has only seen weak humanization (<= 0.5),
    then an *evasion-aware* detector that has also seen strong humanization
    (up to 0.95), and compares their detection rate across the full sweep. The
    evasion-aware detector should reclaim the high-humanization region the
    standard one lost -- the defender winning the next round of the arms race.
    """
    if levels is None:
        levels = [round(x, 2) for x in np.linspace(0.0, 1.0, 11)]

    # Standard detector: only weak humanization in training. Evasion-aware
    # detector: strong humanization added to the training set.
    standard = _train_with_range((0.1, 0.5), model, seed)
    aware = _train_with_range((0.1, 0.95), model, seed)

    std_rates = _detection_by_level(standard.detector, levels, n_per_level, seed + 100)
    aware_rates = _detection_by_level(aware.detector, levels, n_per_level, seed + 100)

    attacker = AdaptiveAttacker(seed=seed + 7)
    costs = [attacker.evasion_cost(230, lv)["slowdown_x"] for lv in levels]

    # False-positive rates on held-out humans -- retraining must not wreck them.
    return {
        "levels": levels,
        "standard_detection_rate": std_rates,
        "evasion_aware_detection_rate": aware_rates,
        "attacker_slowdown_x": costs,
        "standard_fpr": _human_fpr(standard.detector, seed + 200),
        "evasion_aware_fpr": _human_fpr(aware.detector, seed + 200),
    }


def _train_with_range(level_range, model, seed) -> TrainedBundle:
    sessions = build_dataset(humanized_level_range=level_range, seed=seed)
    return train(sessions=sessions, model=model, seed=seed)


def _human_fpr(detector, seed: int, n: int = 400) -> float:
    gen = KeystrokeStreamGenerator(seed=seed)
    from keywraith.features import sessions_to_matrix as s2m

    humans = [gen.human_session(int(gen.rng.integers(60, 401))) for _ in range(n)]
    X, _, _ = s2m(humans)
    return float(np.mean(detector.predict(X)))


def stream_evaluation(bundle: TrainedBundle, seed: int = 555, n: int = 150) -> dict:
    """Evaluate the real-time windowed detector: catch rate + time-to-detection."""
    from keywraith.stream import StreamDetector

    gen = KeystrokeStreamGenerator(seed=seed)
    attacker = AdaptiveAttacker(seed=seed + 1)
    sd = StreamDetector(bundle.detector, window=40, step=5, consecutive=3)

    humans = [gen.human_session(int(gen.rng.integers(120, 401))) for _ in range(n)]
    injections = [
        attacker.humanized_session(int(gen.rng.integers(120, 401)),
                                   float(attacker.rng.uniform(0.2, 0.7)))
        for _ in range(n)
    ]

    inj_alerts = [sd.scan_session(s) for s in injections]
    hum_alerts = [sd.scan_session(s) for s in humans]

    caught = [a for a in inj_alerts if a["sustained_alert"]]
    detect_keys = [a["detect_at_keystroke"] for a in caught if a["detect_at_keystroke"]]
    return {
        "window": sd.window,
        "step": sd.step,
        "consecutive": sd.consecutive,
        "injection_catch_rate": float(np.mean([a["sustained_alert"] for a in inj_alerts])),
        "human_false_alarm_rate": float(np.mean([a["sustained_alert"] for a in hum_alerts])),
        "median_detect_at_keystroke": float(np.median(detect_keys)) if detect_keys else None,
    }


def sim_to_real(bundle: TrainedBundle, seed: int = 321) -> dict:
    """Proxy sim-to-real gap: test the sim-trained detector on a shifted profile.

    A second human/machine profile (slower human, different device delay) stands
    in for real captures, so Tier 1 can report a sim-to-real style number before
    hardware is wired in. Replace with real captures in Tier 2.
    """
    gen = KeystrokeStreamGenerator(seed=seed)
    real_human = HumanProfile(iki_log_mean=5.25, iki_log_sigma=0.62, correction_rate=0.03)
    from keywraith.features import sessions_to_matrix as s2m

    humans = [gen.human_session(int(gen.rng.integers(60, 401)), real_human) for _ in range(400)]
    machines = [
        gen.machine_session(int(gen.rng.integers(60, 401)),
                            MachineProfile(mode="jittered", device_delay_ms=11.0, jitter_ms=9.0))
        for _ in range(400)
    ]
    X, y, _ = s2m(humans + machines)
    scores = bundle.detector.predict_proba(X)
    return {"real_proxy": _metrics(y, scores)}
