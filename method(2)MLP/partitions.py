"""Validate the released split and assign outer validation folds by respondent."""

import numpy as np
import pandas as pd

from survey_cleaning import CLASSES


CV_SEED = 311
N_FOLDS = 5
SPLITS = ("train", "validation", "test")


def _integers(series, name):
    """Parse metadata without float conversion, which could merge distinct IDs."""
    values = series.astype("string").str.strip()
    if not values.str.fullmatch(r"[+-]?[0-9]+", na=False).all():
        raise ValueError(f"{name} must contain only integer values")
    try:
        return values.astype("int64")
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{name} exceeds the signed 64-bit integer range") from exc


def make_partitions(raw, manifest_path):
    """Return one metadata row per CSV record, preserving its input order and index.

    The original manifest has no row_index column. Its zero-based record position
    serves as the row index, verified against the source (id, label) at that position.
    A manifest with an explicit row_index must agree with this order too.
    cv_fold is the respondent's *evaluation* fold within train, and NA elsewhere.
    """
    manifest = pd.read_csv(manifest_path, dtype=str, keep_default_na=False,
                           na_filter=False, encoding="utf-8-sig")
    for name, frame, columns in (("raw data", raw, {"id", "label"}),
                                 ("split manifest", manifest, {"id", "label", "split"})):
        missing = columns.difference(frame.columns)
        if missing:
            raise ValueError(f"{name} lacks columns {sorted(missing)}")
    if len(raw) != len(manifest):
        raise ValueError(f"Manifest has {len(manifest)} rows, raw data has {len(raw)}")

    positions = np.arange(len(raw))
    for name, frame in (("raw data", raw), ("manifest", manifest)):
        if "row_index" in frame:
            indices = _integers(frame["row_index"], f"{name} row_index")
            if not np.array_equal(indices, positions):
                raise ValueError(f"{name} row_index differs from zero-based CSV row order")

    ids = _integers(raw["id"], "raw id").to_numpy()
    saved_ids = _integers(manifest["id"], "manifest id").to_numpy()
    if not raw["label"].isin(CLASSES).all():
        raise ValueError(f"Every raw label must be one of {list(CLASSES)}")
    labels = raw["label"].to_numpy()
    mismatch = np.flatnonzero((ids != saved_ids) | (labels != manifest["label"].to_numpy()))
    if mismatch.size:
        raise ValueError(f"Raw data and split manifest disagree at row_index {mismatch[0]}")

    if set(manifest["split"]) != set(SPLITS):
        raise ValueError(f"The manifest must contain exactly the partitions {SPLITS}")
    partitions = pd.DataFrame({"row_index": positions, "id": ids, "label": labels,
                               "split": manifest["split"].to_numpy()}, index=raw.index)
    if (partitions.groupby("id")["split"].nunique() > 1).any():
        raise ValueError("A respondent appears in multiple original partitions")

    train_ids = np.sort(partitions.loc[partitions["split"] == "train", "id"].unique())
    if len(train_ids) < N_FOLDS:
        raise ValueError(f"At least {N_FOLDS} training respondents are required")
    shuffled = np.random.default_rng(CV_SEED).permutation(train_ids)
    fold_lookup = {respondent: rank % N_FOLDS for rank, respondent in enumerate(shuffled)}
    partitions["cv_fold"] = partitions["id"].map(fold_lookup).astype("Int64")
    return partitions
