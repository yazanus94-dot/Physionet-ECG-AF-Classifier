"""Loader for the PhysioNet/CinC Challenge 2017 training set (https://physionet.org/content/challenge-2017/1.0.0/).

Layout after extraction:  training2017/A00001.mat  A00001.hea  ...  REFERENCE.csv  (record,label)
Labels: N = normal, A = AF, O = other rhythm, ~ = too noisy to classify.
"""

import csv
import math
import re
from pathlib import Path
from typing import Any

from scipy.io import loadmat

from ecgaf import FS

VALID_LABELS = frozenset({"N", "A", "O", "~"})
DEFAULT_ADC_GAIN = 1000.0
_GAIN_PATTERN = re.compile(r"([^/\s]+?)(?:\([^)]*\))?/mV")


def _validate_max_records(max_records: Any) -> int | None:
    """Validate max_records before any record is loaded.

    ``None`` means "all usable records". Anything else must be a positive
    integer; booleans are rejected explicitly because ``bool`` is a subclass
    of ``int`` in Python.
    """
    if max_records is None:
        return None
    if isinstance(max_records, bool):
        raise TypeError("max_records must be None or a positive integer, not bool")
    if not isinstance(max_records, int):
        raise TypeError(
            "max_records must be None or a positive integer, "
            f"not {type(max_records).__name__}"
        )
    if max_records <= 0:
        raise ValueError(f"max_records must be a positive integer or None, got {max_records}")
    return max_records


def _header(hea_path: Path) -> tuple[float, float]:
    """Return (sampling rate Hz, ADC gain units/mV) from a PhysioNet .hea file."""
    if not hea_path.is_file():
        raise FileNotFoundError(f"Missing PhysioNet header file: {hea_path}")

    try:
        text = hea_path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError(f"Header is not valid UTF-8 text: {hea_path}") from error

    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"Empty PhysioNet header: {hea_path}")

    parts = lines[0].split()
    if len(parts) < 4:
        raise ValueError(f"Malformed PhysioNet header (expected 4 fields): {hea_path}")

    try:
        fs = float(parts[2])
    except ValueError as error:
        raise ValueError(f"Invalid sampling rate in {hea_path}") from error
    if not math.isfinite(fs) or fs <= 0:
        raise ValueError(f"Sampling rate must be positive and finite in {hea_path}")

    gain = DEFAULT_ADC_GAIN
    if len(lines) > 1:
        match = _GAIN_PATTERN.search(lines[1])
        if match:
            raw_gain = match.group(1)
            try:
                gain = float(raw_gain)
            except ValueError as error:
                raise ValueError(f"Invalid ADC gain {raw_gain!r} in {hea_path}") from error
            if not math.isfinite(gain) or gain <= 0:
                raise ValueError(f"ADC gain must be positive and finite in {hea_path}")

    return fs, gain


def load_record(prefix: Path):
    """Load <prefix>.mat -> (signal in mV, sampling rate from the header)."""
    prefix = Path(prefix)
    hea_path = prefix.with_suffix(".hea")
    mat_path = prefix.with_suffix(".mat")

    fs, gain = _header(hea_path)

    if not mat_path.is_file():
        raise FileNotFoundError(f"Missing PhysioNet MAT file: {mat_path}")
    try:
        contents = loadmat(str(mat_path))
    except Exception as error:  # scipy raises several low-level exception types
        raise ValueError(f"Could not read PhysioNet MAT file: {mat_path}") from error

    if "val" not in contents:
        raise ValueError(f"MAT file is missing the 'val' signal: {mat_path}")

    val = contents["val"].astype(float).ravel()
    if val.size == 0:
        raise ValueError(f"Empty signal in {mat_path}")

    fs_value = int(fs) if fs.is_integer() else fs
    return val / gain, fs_value


def _reference_path(data_dir: Path) -> Path:
    for name in ("REFERENCE-v3.csv", "REFERENCE.csv"):
        candidate = data_dir / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"No REFERENCE csv in {data_dir}. Run scripts/download_physionet2017.py first."
    )


def _read_reference(ref: Path) -> list[tuple[str, str]]:
    """Return (record name, label) rows, rejecting malformed or unknown labels."""
    rows: list[tuple[str, str]] = []
    with ref.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        for row in reader:
            if not row or all(not cell.strip() for cell in row):
                continue
            if len(row) != 2:
                raise ValueError(
                    f"Invalid CSV row at {ref}:{reader.line_num} "
                    f"(expected 2 columns, got {len(row)})"
                )
            name, label = (cell.strip() for cell in row)
            if not name or not label:
                raise ValueError(
                    f"Invalid CSV row at {ref}:{reader.line_num} (empty record name or label)"
                )
            if label not in VALID_LABELS:
                raise ValueError(
                    f"Invalid record label {label!r} for {name} at {ref}:{reader.line_num}; "
                    f"expected one of {sorted(VALID_LABELS)}"
                )
            rows.append((name, label))
    return rows


def load_dataset(data_dir, max_records: int | None = None, include_noisy: bool = False):
    data_dir = Path(data_dir)
    limit = _validate_max_records(max_records)

    ref = _reference_path(data_dir)
    reference_rows = _read_reference(ref)

    signals: list = []
    labels: list[str] = []
    for name, label in reference_rows:
        if label == "~" and not include_noisy:
            continue
        sig, fs = load_record(data_dir / name)
        if fs != FS:
            raise ValueError(
                f"{name} has {fs} Hz; this pipeline expects {FS} Hz. "
                "Resample the record before training."
            )
        # Append together only after the record is fully validated so that
        # signals and labels can never drift out of sync.
        signals.append(sig)
        labels.append(label)
        if limit is not None and len(signals) >= limit:
            break

    if not signals:
        raise ValueError(
            f"No usable records found in {data_dir}. "
            "Check REFERENCE csv and the .mat/.hea files."
        )
    return signals, labels
