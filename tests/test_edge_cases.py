import pytest
import numpy as np
from scipy.io import savemat

from ecgaf.io import load_dataset
from ecgaf.model import challenge_score
from ecgaf.preprocess import normalise


def test_challenge_score_handles_absent_classes():
    metrics = challenge_score(["N", "N"], ["N", "N"])
    assert metrics["F1_N"] == 1.0
    assert metrics["F1_A"] == 0.0
    assert metrics["F1_O"] == 0.0
    assert metrics["challenge_score"] == 1.0 / 3.0


def test_normalise_flat_signal_stays_finite():
    out = normalise(np.zeros(1000))
    assert np.all(np.isfinite(out))
    assert np.allclose(out, 0.0)


def test_load_dataset_respects_max_records(tmp_path):
    for name, _label in [("A00001", "N"), ("A00002", "A")]:
        savemat(tmp_path / f"{name}.mat", {"val": (np.arange(3000)[None, :] % 50).astype(np.int16)})
        (tmp_path / f"{name}.hea").write_text(f"{name} 1 300 3000\n{name}.mat 16 1000/mV 16 0 0 0 0 ECG\n")
    (tmp_path / "REFERENCE.csv").write_text("A00001,N\nA00002,A\n")

    signals, labels = load_dataset(tmp_path, max_records=1)
    assert len(signals) == 1
    assert labels == ["N"]


def test_load_dataset_parses_gain_and_sample_rate(tmp_path):
    savemat(
        tmp_path / "A00001.mat",
        {"val": np.array([[1.0, 2.0, 3.0]], dtype=np.float32)},
    )
    (tmp_path / "A00001.hea").write_text("A00001 1 300 3\nA00001.mat 16 2000/mV 16 0 0 0 0 ECG\n")
    (tmp_path / "REFERENCE.csv").write_text("A00001,N\n")

    signals, labels = load_dataset(tmp_path)
    assert len(signals) == 1
    assert labels == ["N"]
    assert signals[0].tolist() == [0.0005, 0.001, 0.0015]


def test_invalid_header_raises(tmp_path):
    (tmp_path / "REFERENCE.csv").write_text("A00001,N\n")
    (tmp_path / "A00001.mat").write_bytes(b"\x00\x00\x00\x00")
    (tmp_path / "A00001.hea").write_text("bad header\n")

    with pytest.raises((ValueError, IndexError)):
        load_dataset(tmp_path)


def test_wrong_sample_rate_raises(tmp_path):
    savemat(
        tmp_path / "A00001.mat",
        {"val": (np.arange(300)[None, :] % 50).astype(np.int16)},
    )
    (tmp_path / "A00001.hea").write_text("A00001 1 250 300\nA00001.mat 16 1000/mV 16 0 0 0 0 ECG\n")
    (tmp_path / "REFERENCE.csv").write_text("A00001,N\n")

    with pytest.raises(ValueError, match="has 250 Hz"):
        load_dataset(tmp_path)


def test_empty_reference_raises(tmp_path):
    (tmp_path / "REFERENCE.csv").write_text("")
    with pytest.raises(ValueError, match="No usable records"):
        load_dataset(tmp_path)
