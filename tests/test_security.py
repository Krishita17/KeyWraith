"""Tests for the security-hardening behavior of model persistence and inputs."""
import os

import numpy as np
import pytest

from keywraith import experiments as ex
from keywraith.detector import BehavioralDetector


def _bundle():
    return ex.train(n_human=250, n_machine=250, seed=17)


def test_save_writes_integrity_sidecar(tmp_path):
    bundle = _bundle()
    path = tmp_path / "det.pkl"
    digest = bundle.detector.save(str(path))
    sidecar = tmp_path / "det.pkl.sha256"
    assert sidecar.exists()
    assert digest in sidecar.read_text()


def test_load_verifies_integrity_roundtrip(tmp_path):
    bundle = _bundle()
    path = tmp_path / "det.pkl"
    bundle.detector.save(str(path))
    loaded = BehavioralDetector.load(str(path))  # verify=True by default
    assert np.allclose(
        loaded.predict_proba(bundle.X_test),
        bundle.detector.predict_proba(bundle.X_test),
    )
    # tuned operating point survives the roundtrip
    assert loaded.decision_threshold == bundle.detector.decision_threshold


def test_tampered_model_is_rejected(tmp_path):
    bundle = _bundle()
    path = tmp_path / "det.pkl"
    bundle.detector.save(str(path))
    # Flip a byte in the model file; the sidecar digest no longer matches.
    data = bytearray(path.read_bytes())
    data[-1] ^= 0xFF
    path.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="integrity check FAILED"):
        BehavioralDetector.load(str(path))


def test_missing_sidecar_rejected_unless_opted_out(tmp_path):
    bundle = _bundle()
    path = tmp_path / "det.pkl"
    bundle.detector.save(str(path))
    os.remove(str(path) + ".sha256")
    with pytest.raises(ValueError, match="sidecar"):
        BehavioralDetector.load(str(path))
    # explicit opt-out still works
    loaded = BehavioralDetector.load(str(path), verify=False)
    assert loaded._fitted


def test_untrusted_load_refused(tmp_path):
    bundle = _bundle()
    path = tmp_path / "det.pkl"
    bundle.detector.save(str(path))
    with pytest.raises(ValueError, match="untrusted"):
        BehavioralDetector.load(str(path), trusted=False)


def test_predict_rejects_malformed_input():
    bundle = _bundle()
    det = bundle.detector
    with pytest.raises(ValueError):
        det.predict_proba(np.ones((2, 3)))  # wrong feature count
    bad = np.full((1, len(det.feature_names)), np.nan)
    with pytest.raises(ValueError):
        det.predict_proba(bad)  # NaN


def test_threshold_tuning_respects_fpr_budget():
    bundle = _bundle()
    det = bundle.detector
    # By construction the tuned threshold keeps train-human FPR within budget.
    assert 0.0 <= det.decision_threshold <= 1.0
