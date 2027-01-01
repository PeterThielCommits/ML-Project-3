"""Read the frozen UCI file and define the shared feature schema."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "crx.data"
OUTCOMES = {"+": 1, "-": 0}
NUMERIC_LIMIT = 1e9
DATA_DIGEST = "fff49bc186cbddb3ace7371d40d9fbbb3af4f126019c13ff3f562249b1454f4d"

FEATURES = tuple(f"A{i}" for i in range(1, 16))
NUMERIC = ("A2", "A3", "A8", "A11", "A14", "A15")
CATEGORIES = {
    "A1": ("a", "b"),
    "A4": ("l", "t", "u", "y"),
    "A5": ("g", "gg", "p"),
    "A6": ("aa", "c", "cc", "d", "e", "ff", "i", "j", "k", "m", "q", "r", "w", "x"),
    "A7": ("bb", "dd", "ff", "h", "j", "n", "o", "v", "z"),
    "A9": ("f", "t"),
    "A10": ("f", "t"),
    "A12": ("f", "t"),
    "A13": ("g", "p", "s"),
}


def load_data(path: Path = DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """Return the verified feature table and binary approval labels."""
    if sha256(path.read_bytes()).hexdigest() != DATA_DIGEST:
        raise ValueError("Credit Approval snapshot differs from the recorded UCI file.")

    table = pd.read_csv(path, header=None, names=[*FEATURES, "outcome"], na_values="?")
    labels = table.pop("outcome").map(OUTCOMES).astype(int)
    if table.duplicated().any():
        raise ValueError("Duplicate feature rows would violate the split protocol.")
    return table, labels


def _numeric_value(field: str, value: object) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not -NUMERIC_LIMIT <= value <= NUMERIC_LIMIT
    ):
        raise ValueError(f"{field} requires a finite number between −1e9 and 1e9.")
    return float(value)


def _category_value(field: str, value: object) -> str:
    if not isinstance(value, str) or value not in CATEGORIES[field]:
        raise ValueError(f"{field} requires a listed category code.")
    return value


def record_frame(record: dict) -> pd.DataFrame:
    """Validate one submitted record and shape it like the training table."""
    extras = set(record) - set(FEATURES)
    if extras:
        raise ValueError("Unrecognized fields: " + ", ".join(sorted(extras)))
    row = {}
    for field in FEATURES:
        value = record.get(field)
        if value is None:
            row[field] = np.nan
        elif field in NUMERIC:
            row[field] = _numeric_value(field, value)
        else:
            row[field] = _category_value(field, value)

    if all(pd.isna(value) for value in row.values()):
        raise ValueError("Enter at least one field to score a record.")
    frame = pd.DataFrame([row], columns=FEATURES)
    return frame.astype({**dict.fromkeys(NUMERIC, float), **dict.fromkeys(CATEGORIES, object)})
