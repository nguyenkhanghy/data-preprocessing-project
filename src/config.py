"""Shared configuration for the Data Preprocessing project.

Single source of truth for the random seed, paths, dataset locations and the
parameters shared by several notebooks.

Values set to ``None`` are decisions that have NOT been made yet. They are
updated by hand after the corresponding experiment has produced evidence.
"""
from __future__ import annotations

import importlib.metadata as importlib_metadata
import json
import platform
import random
import re
import sys
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
SEED = 42

# --------------------------------------------------------------------------- #
# Paths (all relative to the repository root)
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS_TS = ROOT / "results" / "time_series"
RESULTS_TEXT = ROOT / "results" / "text"

# --------------------------------------------------------------------------- #
# Dataset A (Time Series): Beijing PM2.5, UCI Machine Learning Repository, id 381
# --------------------------------------------------------------------------- #
BEIJING_PAGE = "https://archive.ics.uci.edu/dataset/381/beijing+pm2+5+data"
BEIJING_URL = "https://archive.ics.uci.edu/static/public/381/data.csv"
BEIJING_DIR = DATA_RAW / "beijing_pm25"
BEIJING_FILE = BEIJING_DIR / "data.csv"
BEIJING_EXPECTED_ROWS = 43_824  # num_instances in the UCI metadata
BEIJING_COLUMNS = [
    "No", "year", "month", "day", "hour",
    "pm2.5", "DEWP", "TEMP", "PRES", "cbwd", "Iws", "Is", "Ir",
]
TS_TARGET = "pm2.5"
TS_FREQ = "h"  # hourly

# Rolling windows expressed in hours (7 / 30 / 90 days for hourly data).
WINDOWS_HOURS = {"7d": 7 * 24, "30d": 30 * 24, "90d": 90 * 24}

# Share of observed values masked (MCAR) to evaluate interpolation methods.
MASK_FRACTION = 0.05

# --------------------------------------------------------------------------- #
# Dataset B (Text): IMDB, Hugging Face "stanfordnlp/imdb"
# --------------------------------------------------------------------------- #
IMDB_ID = "stanfordnlp/imdb"
HF_CACHE = DATA_RAW / "hf_cache"

# --------------------------------------------------------------------------- #
# Decisions NOT made yet (None = undecided). Update after the evidence exists.
# --------------------------------------------------------------------------- #
NATURAL_NA_METHOD = {
    '1': 'linear',
    '2-3': 'linear',
    '4-12': 'linear',
    '13-24': 'linear',
    '25+': 'linear'
}   # set after notebook 02 (method used to fill natural NA)
TRAIN_FRACTION = 0.8       # time-ordered split, snapped to a calendar-year boundary (approved, Phase 5): train 2010-2013, test 2014
NORMALIZATION_STEPS = {
    'steps': ['html', 'lower', 'url', 'mention', 'hashtag', 'special', 'numbers', 'whitespace'],
    'keep_punct': ''
}   # set after notebook 12 (full pipeline; rule of section 3.4 removed no optional step); reused by notebooks 13-17


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def set_seed(seed: int = SEED) -> None:
    """Seed the Python and NumPy random generators."""
    random.seed(seed)
    np.random.seed(seed)


def ensure_dirs() -> None:
    """Create the data and results directories if they do not exist."""
    for path in (DATA_RAW, DATA_PROCESSED, RESULTS_TS, RESULTS_TEXT):
        path.mkdir(parents=True, exist_ok=True)


def _to_jsonable(obj):
    """Recursively convert NumPy/pandas/Path objects to plain JSON types."""
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _to_jsonable(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        return None if value != value else value  # NaN -> null (valid JSON)
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "isoformat"):  # datetime, pandas.Timestamp
        return obj.isoformat()
    return obj


def save_json(obj, path: Path) -> Path:
    """Write ``obj`` as UTF-8 JSON (creating parent folders) and return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(_to_jsonable(obj), fh, indent=2, ensure_ascii=False)
    return path


# --------------------------------------------------------------------------- #
# Environment report
# --------------------------------------------------------------------------- #
# category -> meaning. "pending" libraries are NOT approved yet: they are only
# reported (installed or not) and are never imported by this module.
_PACKAGES = {
    "numpy": "allowed", "pandas": "allowed", "scipy": "allowed",
    "statsmodels": "allowed", "scikit-learn": "allowed",
    "matplotlib": "allowed", "seaborn": "allowed", "nltk": "allowed",
    "datasets": "dataset loader (HF); wording of the assignment unverified",
    "jupyter-book": "tooling", "jupyterlab": "tooling", "ipykernel": "tooling",
    "holidays": "PENDING: named in assignment text, not in allowed list",
    "tokenizers": "PENDING: named in assignment text, not in allowed list",
    "sentence-transformers": "PENDING: named in assignment text, not in allowed list",
    "gensim": "PENDING: not named, not in allowed list",
    "arch": "PENDING: not named, not in allowed list",
    "wordcloud": "PENDING: not named, not in allowed list",
    "networkx": "PENDING: not named, not in allowed list",
}


def _version_tuple(version: str) -> tuple:
    return tuple(int(x) for x in re.findall(r"\d+", version)[:3])


def environment_report() -> dict:
    """Return Python/OS info, installed package versions and compatibility warnings."""
    packages = {}
    for name, category in _PACKAGES.items():
        try:
            version = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            version = None
        packages[name] = {"version": version, "category": category}

    warnings = []
    pandas_v = packages["pandas"]["version"]
    statsmodels_v = packages["statsmodels"]["version"]
    if pandas_v and statsmodels_v:
        # statsmodels 0.14.6 is the release noted as fixing the import failure with pandas 3.0.0
        if _version_tuple(pandas_v) >= (3,) and _version_tuple(statsmodels_v) < (0, 14, 6):
            warnings.append(
                f"pandas {pandas_v} with statsmodels {statsmodels_v}: statsmodels >= 0.14.6 is "
                "needed for pandas 3 (older releases may fail to import)."
            )
    for required in ("numpy", "pandas", "scipy", "statsmodels", "scikit-learn", "matplotlib"):
        if packages[required]["version"] is None:
            warnings.append(f"{required} is not installed.")

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "seed": SEED,
        "packages": packages,
        "warnings": warnings,
    }


def print_environment(report: dict | None = None) -> None:
    """Print the environment report as a readable table."""
    report = report or environment_report()
    print(f"Python   : {report['python']}")
    print(f"Platform : {report['platform']}")
    print(f"Seed     : {report['seed']}")
    print("-" * 78)
    for name, info in report["packages"].items():
        version = info["version"] or "not installed"
        print(f"{name:<22}{version:<16}{info['category']}")
    for message in report["warnings"]:
        print("WARNING:", message)


if __name__ == "__main__":
    print_environment()