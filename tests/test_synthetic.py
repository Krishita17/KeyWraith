import numpy as np

from keywraith.synthetic import (
    KeystrokeStreamGenerator,
    HumanProfile,
    MachineProfile,
    Session,
    save_sessions,
    load_sessions,
)


def test_reproducible_with_seed():
    a = KeystrokeStreamGenerator(seed=42).human_session(100)
    b = KeystrokeStreamGenerator(seed=42).human_session(100)
    assert np.allclose(a.down_times(), b.down_times())


def test_human_is_slower_and_more_variable_than_machine():
    gen = KeystrokeStreamGenerator(seed=1)
    human = gen.human_session(300)
    machine = gen.machine_session(300, MachineProfile(mode="burst", device_delay_ms=5.0))
    h_iki = human.inter_key_intervals()
    m_iki = machine.inter_key_intervals()
    assert h_iki.mean() > 5 * m_iki.mean()
    # Human cadence is far more variable (higher coefficient of variation).
    assert (h_iki.std() / h_iki.mean()) > (m_iki.std() / m_iki.mean())


def test_machine_has_no_corrections():
    gen = KeystrokeStreamGenerator(seed=2)
    machine = gen.machine_session(200)
    assert machine.n_corrections == 0
    assert machine.label == "injected"


def test_times_are_monotonic():
    gen = KeystrokeStreamGenerator(seed=3)
    for sess in (gen.human_session(150), gen.machine_session(150)):
        downs = sess.down_times()
        assert np.all(np.diff(downs) >= 0)


def test_roundtrip_serialization(tmp_path):
    gen = KeystrokeStreamGenerator(seed=4)
    sessions = [gen.human_session(50), gen.machine_session(50)]
    path = tmp_path / "s.ndjson"
    save_sessions(sessions, str(path))
    loaded = list(load_sessions(str(path)))
    assert len(loaded) == 2
    assert isinstance(loaded[0], Session)
    assert np.allclose(loaded[0].down_times(), sessions[0].down_times())


def test_dataset_is_labeled_and_balanced():
    gen = KeystrokeStreamGenerator(seed=5)
    ds = gen.dataset(n_human=20, n_machine=20)
    labels = [s.label for s in ds]
    assert labels.count("human") == 20
    assert labels.count("injected") == 20
