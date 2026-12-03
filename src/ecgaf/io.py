"""Loader for the PhysioNet/CinC Challenge 2017 training set (https://physionet.org/content/challenge-2017/1.0.0/).

Layout after extraction:  training2017/A00001.mat  A00001.hea  ...  REFERENCE.csv  (record,label)
Labels: N = normal, A = AF, O = other rhythm, ~ = too noisy to classify.
"""

import csv
import re
from pathlib import Path

from scipy.io import loadmat

from ecgaf import FS


def _header(hea_path: Path) -> tuple[float, float]:
    """Return (sampling rate Hz, ADC gain units/mV) from a PhysioNet .hea file."""
    lines = [line for line in hea_path.read_text().splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"Empty PhysioNet header: {hea_path}")

    parts = lines[0].split()
    if len(parts) < 4:
        raise ValueError(f"Malformed PhysioNet header: {hea_path}")

    try:
        fs = float(parts[2])
    except ValueError as error:
        raise ValueError(f"Invalid sampling rate in {hea_path}") from error
    if fs <= 0:
        raise ValueError(f"Sampling rate must be positive in {hea_path}")

    gain = 1000.0
    if len(lines) > 1:
        match = re.search(r"([\d.]+)/mV", lines[1])
        if match:
            gain = float(match.group(1))

    return fs, gain


def load_record(prefix: Path):
    """Load <prefix>.mat -> (signal in mV, sampling rate from the header)."""
    prefix = Path(prefix)
    fs, gain = _header(prefix.with_suffix(".hea"))
    val = loadmat(str(prefix.with_suffix(".mat")))["val"].astype(float).ravel()
    if val.size == 0:
        raise ValueError(f"Empty signal in {prefix.with_suffix('.mat')}")
    fs_value = int(fs) if fs.is_integer() else fs
    return val / gain, fs_value


def load_dataset(data_dir, max_records: int | None = None, include_noisy: bool = False):
    data_dir = Path(data_dir)
    ref = next((data_dir / n for n in ("REFERENCE-v3.csv", "REFERENCE.csv") if (data_dir / n).exists()), None)
    if ref is None:
        raise FileNotFoundError(f"No REFERENCE csv in {data_dir}. Run scripts/download_physionet2017.py first.")
    signals, labels = [], []
    with open(ref) as fh:
        for name, label in csv.reader(fh):
            if label == "~" and not include_noisy:
                continue
            sig, fs = load_record(data_dir / name)
            if fs != FS:
                raise ValueError(
                    f"{name} has {fs} Hz; this pipeline expects {FS} Hz. "
                    "Resample the record before training."
                )
            signals.append(sig)
            labels.append(label)
            if max_records and len(signals) >= max_records:
                break

    if not signals:
        raise ValueError(
            f"No usable records found in {data_dir}. "
            "Check REFERENCE csv and the .mat/.hea files."
        )
    return signals, labels
