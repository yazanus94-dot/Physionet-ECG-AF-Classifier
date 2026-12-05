from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

from ecgaf.io import load_dataset, load_record


def _write_record(
    directory: Path,
    name: str = "A00001",
    *,
    fs: int = 300,
    gain: str = "1000",
    samples: int = 3000,
    header: str | None = None,
    encoding: str = "utf-8",
) -> None:
    """Write a minimal, deterministic PhysioNet-style .mat/.hea pair."""
    if samples:
        values = (np.arange(samples)[None, :] % 50).astype(np.int16)
        savemat(directory / f"{name}.mat", {"val": values})
    header_text = header if header is not None else (
        f"{name} 1 {fs} {samples}\n{name}.mat 16 {gain}/mV 16 0 0 0 0 ECG\n"
    )
    (directory / f"{name}.hea").write_text(header_text, encoding=encoding)


def _write_reference(directory: Path, rows: str, *, encoding: str = "utf-8") -> None:
    (directory / "REFERENCE.csv").write_text(rows, encoding=encoding)


def _dataset(tmp_path: Path, names: list[tuple[str, str]]) -> None:
    for name, _label in names:
        _write_record(tmp_path, name)
    _write_reference(
        tmp_path,
        "".join(f"{name},{label}\n" for name, label in names),
    )


def test_loads_physionet_style_files(tmp_path):
    for name, _label in [("A00001", "N"), ("A00002", "A"), ("A00003", "~")]:
        _write_record(tmp_path, name)
    _write_reference(tmp_path, "A00001,N\nA00002,A\nA00003,~\n")

    sig, fs = load_record(tmp_path / "A00001")
    assert fs == 300 and len(sig) == 3000 and sig.max() <= 0.05  # 49 / 1000 mV

    _signals, labels = load_dataset(tmp_path)
    assert labels == ["N", "A"]  # noisy '~' record excluded by default
    assert len(load_dataset(tmp_path, include_noisy=True)[1]) == 3


def test_max_records_none_loads_all(tmp_path):
    _dataset(tmp_path, [("A00001", "N"), ("A00002", "A"), ("A00003", "O")])

    signals, labels = load_dataset(tmp_path, max_records=None)

    assert len(signals) == 3
    assert labels == ["N", "A", "O"]


def test_max_records_one_loads_one(tmp_path):
    _dataset(tmp_path, [("A00001", "N"), ("A00002", "A")])

    signals, labels = load_dataset(tmp_path, max_records=1)

    assert len(signals) == 1
    assert labels == ["N"]


def test_max_records_positive_limit_keeps_signals_and_labels_synced(tmp_path):
    _dataset(tmp_path, [("A00001", "N"), ("A00002", "A"), ("A00003", "O")])

    signals, labels = load_dataset(tmp_path, max_records=2)

    assert len(signals) == len(labels) == 2
    assert labels == ["N", "A"]


@pytest.mark.parametrize("value", [0, -1, -100])
def test_max_records_non_positive_rejected(tmp_path, value):
    _dataset(tmp_path, [("A00001", "N")])

    with pytest.raises(ValueError, match="positive integer"):
        load_dataset(tmp_path, max_records=value)


@pytest.mark.parametrize("value", [True, False, 1.5, 2.0, "2", object()])
def test_max_records_wrong_type_rejected(tmp_path, value):
    _dataset(tmp_path, [("A00001", "N")])

    with pytest.raises(TypeError, match="max_records"):
        load_dataset(tmp_path, max_records=value)


def test_missing_reference_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="No REFERENCE csv"):
        load_dataset(tmp_path)


def test_missing_header_file_raises(tmp_path):
    _write_record(tmp_path, "A00001")
    (tmp_path / "A00001.hea").unlink()
    _write_reference(tmp_path, "A00001,N\n")

    with pytest.raises(FileNotFoundError, match="header"):
        load_dataset(tmp_path)


def test_missing_mat_file_raises(tmp_path):
    _write_record(tmp_path, "A00001", samples=0)
    _write_reference(tmp_path, "A00001,N\n")

    with pytest.raises(FileNotFoundError, match="MAT"):
        load_dataset(tmp_path)


def test_malformed_header_raises(tmp_path):
    _write_record(tmp_path, "A00001", header="bad header\n")
    _write_reference(tmp_path, "A00001,N\n")

    with pytest.raises(ValueError, match="Malformed"):
        load_dataset(tmp_path)


def test_empty_header_raises(tmp_path):
    _write_record(tmp_path, "A00001", header="   \n")
    _write_reference(tmp_path, "A00001,N\n")

    with pytest.raises(ValueError, match="Empty"):
        load_dataset(tmp_path)


def test_invalid_sample_rate_raises(tmp_path):
    _write_record(tmp_path, "A00001", fs=250)
    _write_reference(tmp_path, "A00001,N\n")

    with pytest.raises(ValueError, match="has 250 Hz"):
        load_dataset(tmp_path)


def test_non_numeric_sample_rate_raises(tmp_path):
    _write_record(
        tmp_path,
        "A00001",
        header="A00001 1 not-a-number 3000\nA00001.mat 16 1000/mV 16 0 0 0 0 ECG\n",
    )
    _write_reference(tmp_path, "A00001,N\n")

    with pytest.raises(ValueError, match="Invalid sampling rate"):
        load_dataset(tmp_path)


def test_invalid_adc_gain_raises(tmp_path):
    _write_record(tmp_path, "A00001", gain="0")
    _write_reference(tmp_path, "A00001,N\n")

    with pytest.raises(ValueError, match="ADC gain"):
        load_dataset(tmp_path)


def test_empty_signal_raises(tmp_path):
    _write_record(tmp_path, "A00001", samples=0)
    savemat(tmp_path / "A00001.mat", {"val": np.array([], dtype=np.float32)})
    _write_reference(tmp_path, "A00001,N\n")

    with pytest.raises(ValueError, match="Empty signal"):
        load_dataset(tmp_path)


def test_invalid_record_label_raises(tmp_path):
    _write_record(tmp_path, "A00001")
    _write_reference(tmp_path, "A00001,Positive\n")

    with pytest.raises(ValueError, match="Invalid record label"):
        load_dataset(tmp_path)


def test_invalid_csv_row_raises(tmp_path):
    _write_record(tmp_path, "A00001")
    _write_reference(tmp_path, "A00001\n")

    with pytest.raises(ValueError, match="Invalid CSV row"):
        load_dataset(tmp_path)


def test_utf8_bom_reference_and_header_are_supported(tmp_path):
    _write_record(tmp_path, "A00001", encoding="utf-8-sig")
    _write_reference(tmp_path, "A00001,N\n", encoding="utf-8-sig")

    signals, labels = load_dataset(tmp_path)

    assert len(signals) == 1
    assert labels == ["N"]


def test_errors_identify_the_affected_record(tmp_path):
    _write_record(tmp_path, "A00001")
    _write_record(tmp_path, "A00002", header="broken\n")
    _write_reference(tmp_path, "A00001,N\nA00002,A\n")

    with pytest.raises(ValueError) as excinfo:
        load_dataset(tmp_path)

    assert "A00002.hea" in str(excinfo.value)
