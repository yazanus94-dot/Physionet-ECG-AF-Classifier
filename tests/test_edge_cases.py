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
