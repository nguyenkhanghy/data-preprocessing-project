"""Data acquisition and initial validation (Phase 4).

* Beijing PM2.5 (UCI id 381): downloaded with the standard library and cached
  in ``data/raw/beijing_pm25/``.
* IMDB (Hugging Face ``stanfordnlp/imdb``): downloaded with ``datasets`` and
  cached in ``data/raw/hf_cache/``.

Validation functions take plain DataFrames, never download anything, and
return a JSON-friendly dict, so they can be tested without network access.

Command line (run from the repository root)::

    python -m src.data beijing
    python -m src.data imdb
"""
from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .ts_utils import na_runs, summarize_runs


# --------------------------------------------------------------------------- #
# Generic helpers
# --------------------------------------------------------------------------- #
def sha256_file(path: Path) -> str:
    """SHA-256 checksum of a file (used to record which raw file was analysed)."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def print_checks(report: dict) -> None:
    """Print the boolean checks of a validation report."""
    for name, passed in report.get("checks", {}).items():
        print(f"[{'OK' if passed else 'FAIL'}] {name}")
    for key, value in report.items():
        if key.startswith("verdict_"):
            print(f"{key}: {value}")


# --------------------------------------------------------------------------- #
# Beijing PM2.5
# --------------------------------------------------------------------------- #
def download_beijing(force: bool = False, timeout: int = 60) -> Path:
    """Download the Beijing PM2.5 CSV unless it is already cached."""
    path = config.BEIJING_FILE
    if path.exists() and not force:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    request = urllib.request.Request(
        config.BEIJING_URL, headers={"User-Agent": "Mozilla/5.0 (data-preprocessing-project)"}
    )
    manual = f"Download it manually from {config.BEIJING_PAGE} and save the CSV as {path}."
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            tmp.write_bytes(response.read())
    except Exception as exc:  # network errors are reported with a manual fallback
        if tmp.exists():
            tmp.unlink()
        raise RuntimeError(f"Could not download {config.BEIJING_URL} ({exc}). {manual}") from exc
    if b"<html" in tmp.read_bytes()[:500].lower():
        tmp.unlink()
        raise RuntimeError(f"The server returned an HTML page instead of a CSV. {manual}")
    tmp.replace(path)
    return path


def load_beijing_raw(path: Path | None = None) -> pd.DataFrame:
    """Read the raw CSV, parse NA markers and map header names to the canonical ones."""
    path = Path(path) if path else config.BEIJING_FILE
    frame = pd.read_csv(path, na_values=["NA", "NaN", "nan", ""])
    canonical = {c.lower(): c for c in config.BEIJING_COLUMNS}
    frame.columns = [canonical.get(str(c).strip().lower(), str(c).strip()) for c in frame.columns]
    return frame


def build_hourly_frame(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Add a ``datetime`` index built from year/month/day/hour.

    The frame is neither sorted nor de-duplicated: problems are reported by
    :func:`validate_beijing`, not silently repaired.
    """
    timestamps = pd.to_datetime(df_raw[["year", "month", "day", "hour"]])
    frame = df_raw.drop(columns=["year", "month", "day", "hour"]).copy()
    frame.index = pd.DatetimeIndex(timestamps, name="datetime")
    return frame


def validate_beijing(df_raw: pd.DataFrame) -> dict:
    """Initial validation of the Beijing PM2.5 frame (requirement TS-D1 and metadata)."""
    present = list(df_raw.columns)
    missing_cols = [c for c in config.BEIJING_COLUMNS if c not in present]
    report: dict = {
        "columns_present": present,
        "columns_missing": missing_cols,
        "columns_extra": [c for c in present if c not in config.BEIJING_COLUMNS],
        "n_rows": int(len(df_raw)),
        "n_rows_expected_uci": config.BEIJING_EXPECTED_ROWS,
        "dtypes": {c: str(t) for c, t in df_raw.dtypes.items()},
    }
    checks = {
        "schema_complete": not missing_cols,
        "n_rows_matches_uci_metadata": len(df_raw) == config.BEIJING_EXPECTED_ROWS,
    }
    report["checks"] = checks
    if missing_cols:
        report["verdict_TS_D1"] = False
        return report

    frame = build_hourly_frame(df_raw)
    index = frame.index
    start, end = index.min(), index.max()
    expected_index = pd.date_range(start, end, freq=config.TS_FREQ)
    steps = index.to_series().diff().dropna()
    step_counts = steps.value_counts().head(5)
    modal_step = step_counts.index[0] if len(step_counts) else None
    span_years = (end - start).total_seconds() / (365.25 * 24 * 3600)

    report["time"] = {
        "start": start,
        "end": end,
        "span_years": span_years,
        "n_expected_hourly_timestamps": int(len(expected_index)),
        "n_unique_timestamps": int(index.nunique()),
        "n_missing_timestamps": int(len(expected_index.difference(index.unique()))),
        "n_duplicate_timestamps": int(index.duplicated().sum()),
        "is_monotonic_increasing": bool(index.is_monotonic_increasing),
        "modal_step": str(modal_step),
        "step_counts_top5": {str(k): int(v) for k, v in step_counts.items()},
        "no_column_is_1_to_n": bool(
            np.array_equal(df_raw["No"].to_numpy(), np.arange(1, len(df_raw) + 1))
        ),
    }
    report["n_duplicate_rows_excluding_no"] = int(df_raw.drop(columns="No").duplicated().sum())
    report["na_per_column"] = {
        c: {"count": int(df_raw[c].isna().sum()), "pct": float(df_raw[c].isna().mean() * 100)}
        for c in df_raw.columns
    }

    numeric = df_raw.drop(columns=["No", "year", "month", "day", "hour", "cbwd"], errors="ignore")
    numeric = numeric.select_dtypes(include="number")
    report["numeric_summary"] = numeric.describe().T.to_dict(orient="index")
    target = df_raw[config.TS_TARGET]
    report["target_nonpositive"] = {
        "n_zero": int((target == 0).sum()),
        "n_negative": int((target < 0).sum()),
    }
    report["cbwd_counts"] = {str(k): int(v) for k, v in df_raw["cbwd"].value_counts(dropna=False).items()}

    runs = na_runs(frame[config.TS_TARGET].isna())
    report["target_na_runs"] = summarize_runs(runs, len(frame))

    checks.update(
        {
            "timestamps_unique": report["time"]["n_duplicate_timestamps"] == 0,
            "timestamps_monotonic": report["time"]["is_monotonic_increasing"],
            "no_missing_hourly_timestamps": report["time"]["n_missing_timestamps"] == 0,
            "modal_step_is_1_hour": modal_step == pd.Timedelta(hours=1),
            "span_at_least_2_years": span_years >= 2,
        }
    )
    # TS-D1 (assignment): at least 2 years, daily or hourly sampling.
    report["verdict_TS_D1"] = bool(checks["span_at_least_2_years"] and checks["modal_step_is_1_hour"])
    return report


# --------------------------------------------------------------------------- #
# IMDB
# --------------------------------------------------------------------------- #
def load_imdb(cache_dir: Path | None = None) -> tuple[dict, list]:
    """Load the IMDB splits as DataFrames. Returns ``(splits, label_names)``."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError("The 'datasets' package is required: pip install datasets") from exc
    cache = Path(cache_dir) if cache_dir else config.HF_CACHE
    cache.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(config.IMDB_ID, cache_dir=str(cache))
    splits = {name: dataset[name].to_pandas() for name in dataset.keys()}
    label_names = list(dataset["train"].features["label"].names)
    return splits, label_names


_HTML_RE = r"<[^>]+>"
_URL_RE = r"https?://|www\."
_MENTION_RE = r"(?<!\w)@\w+"
_HASHTAG_RE = r"(?<!\w)#\w+"


def _split_report(df: pd.DataFrame, text_col: str, label_col: str, label_names: list) -> dict:
    texts = df[text_col]
    filled = texts.fillna("").astype(str)
    n_words = filled.str.split().str.len()
    labels = df[label_col]
    counts = labels.value_counts().sort_index()
    return {
        "n_rows": int(len(df)),
        "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "is_labeled": bool((labels >= 0).all()),
        "label_counts": {str(k): int(v) for k, v in counts.items()},
        "label_names": label_names,
        "n_null_text": int(texts.isna().sum()),
        "n_empty_text": int(filled.str.strip().eq("").sum()),
        "n_duplicate_texts": int(filled.duplicated().sum()),
        "n_texts_with_conflicting_labels": int(
            (df.assign(_t=filled).groupby("_t")[label_col].nunique() > 1).sum()
        ),
        "share_with_html_tags": float(filled.str.contains(_HTML_RE, regex=True).mean()),
        "share_with_url": float(filled.str.contains(_URL_RE, regex=True).mean()),
        "share_with_mention": float(filled.str.contains(_MENTION_RE, regex=True).mean()),
        "share_with_hashtag": float(filled.str.contains(_HASHTAG_RE, regex=True).mean()),
        "share_with_non_ascii": float((~filled.map(str.isascii)).mean()),
        "n_words": {
            "min": int(n_words.min()),
            "median": float(n_words.median()),
            "mean": float(n_words.mean()),
            "max": int(n_words.max()),
        },
    }


def validate_text_dataset(
    splits: dict,
    label_names: list,
    text_col: str = "text",
    label_col: str = "label",
    min_samples: int = 10_000,
    min_classes: int = 2,
) -> dict:
    """Initial validation of a labeled text dataset (requirement TX-D1).

    Splits whose labels are all ``-1`` (for example IMDB ``unsupervised``) are
    reported but excluded from the sample and class counts of the check.
    """
    report: dict = {"splits": {}, "label_names": label_names}
    for name, df in splits.items():
        report["splits"][name] = _split_report(df, text_col, label_col, label_names)

    labeled = [n for n, r in report["splits"].items() if r["is_labeled"]]
    n_labeled = sum(report["splits"][n]["n_rows"] for n in labeled)
    classes = set()
    for n in labeled:
        classes.update(splits[n][label_col].unique().tolist())

    overlap = {}
    if "train" in splits and "test" in splits:
        train_texts = set(splits["train"][text_col].fillna("").astype(str))
        test_texts = set(splits["test"][text_col].fillna("").astype(str))
        overlap["train_test_exact_duplicate_texts"] = int(len(train_texts & test_texts))
    report["overlap"] = overlap
    report["labeled_splits"] = labeled
    report["n_labeled_samples"] = int(n_labeled)
    report["n_classes"] = int(len(classes))

    checks = {
        "at_least_min_samples": n_labeled >= min_samples,
        "at_least_min_classes": len(classes) >= min_classes,
        "no_null_text_in_labeled_splits": all(report["splits"][n]["n_null_text"] == 0 for n in labeled),
        "no_train_test_text_overlap": overlap.get("train_test_exact_duplicate_texts", 0) == 0,
    }
    report["checks"] = checks
    # TX-D1 (assignment): at least 10,000 samples and at least 2 classification labels.
    report["verdict_TX_D1"] = bool(checks["at_least_min_samples"] and checks["at_least_min_classes"])
    return report


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def main(argv: list | None = None) -> None:
    parser = argparse.ArgumentParser(description="Download and validate a dataset.")
    parser.add_argument("dataset", choices=["beijing", "imdb"])
    parser.add_argument("--force", action="store_true", help="re-download Beijing PM2.5")
    args = parser.parse_args(argv)

    if args.dataset == "beijing":
        path = download_beijing(force=args.force)
        print("Raw file:", path)
        print("SHA-256 :", sha256_file(path))
        report = validate_beijing(load_beijing_raw(path))
        print_checks(report)
        print("Target NA runs:", report.get("target_na_runs"))
    else:
        splits, label_names = load_imdb()
        report = validate_text_dataset(splits, label_names)
        print_checks(report)
        for name, info in report["splits"].items():
            print(name, info["n_rows"], info["label_counts"])


if __name__ == "__main__":
    main()
