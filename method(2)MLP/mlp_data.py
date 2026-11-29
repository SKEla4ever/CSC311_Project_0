"""Respondent-grouped feature matrices for the CSC311 MLP experiments."""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from features import fit_preprocessor, transform
from partitions import N_FOLDS
from survey_cleaning import CLASSES, HEADERS, clean_rows


INNER_SEED = 2718
META = ["row_index", "id", "label", "split", "cv_fold"]


def _read_rows(path, split):
    # Recover raw survey strings losslessly from the processed export. Applying
    # the shared cleaner restores list/float/bool columns with inference types.
    raw_columns = {f"raw_{name}": header for name, header in HEADERS.items()}
    entries = pd.read_csv(path / f"{split}_cleaned.csv", keep_default_na=False,
                          dtype=str, usecols=META + list(raw_columns))
    raw = entries.loc[:, list(raw_columns)].rename(columns=raw_columns)
    meta = entries.loc[:, META].copy()
    meta[["id", "row_index"]] = meta[["id", "row_index"]].astype("int64")
    meta["cv_fold"] = pd.to_numeric(meta["cv_fold"]).astype("Int64")
    if not meta["split"].eq(split).all() or not meta["row_index"].is_unique:
        raise ValueError(f"Invalid row membership in {split} table")
    if not meta["label"].isin(CLASSES).all():
        raise ValueError(f"Unexpected label in {split} table")
    y = pd.Categorical(meta["label"], categories=CLASSES).codes.astype(np.int64)
    return meta, raw, clean_rows(raw), y


def _features(config):
    return (config["cap"], config["view"], config["representation"],
            tuple(config["drop_fields"]))


def _matrix(clean, state, key):
    _, view, representation, dropped = key
    frame = transform(clean, state, view=view, representation=representation, drop_fields=dropped)
    return np.ascontiguousarray(frame.to_numpy(), dtype=np.float64)


class Data:
    """Cache fit-specific preprocessing and reuse matrices across hyperparameters."""

    def __init__(self, processed_path):
        self.path = Path(processed_path)
        self.train, self.raw, self.clean, self.y = _read_rows(self.path, "train")
        # Verify original respondent boundaries using metadata only.
        self.manifest = pd.read_csv(self.path / "partitions.csv",
                                    usecols=["row_index", "id", "split", "cv_fold"],
                                    dtype={"cv_fold": "Int64"})
        if not self.manifest["row_index"].is_unique or (
                self.manifest.groupby("id")["split"].nunique() != 1).any():
            raise ValueError("Invalid respondent or row assignments in partitions.csv")
        self._validate_meta(self.train, "train")
        fold_ids = self.train["cv_fold"]
        if (fold_ids.isna().any() or set(fold_ids) != set(range(N_FOLDS)) or
                self.train.groupby("id")["cv_fold"].nunique().ne(1).any()):
            raise ValueError("Invalid training folds")
        self.inner_groups = {}
        self._splits = []
        ids = self.train["id"].to_numpy()
        for fold in range(N_FOLDS):
            eval_mask = fold_ids.to_numpy(dtype=int) == fold
            fit_ids = np.unique(ids[~eval_mask])
            permuted = np.random.default_rng(INNER_SEED).permutation(fit_ids)
            n_stop = math.ceil(.2 * len(fit_ids))
            stop_ids = permuted[:n_stop]
            stop_mask = np.isin(ids, stop_ids)
            self.inner_groups[fold] = {
                "update": sorted(permuted[n_stop:].tolist()),
                "stop": sorted(stop_ids.tolist()),
                "eval": np.unique(ids[eval_mask]).tolist(),
            }
            self._splits.append(tuple(np.flatnonzero(mask) for mask in (
                ~eval_mask & ~stop_mask, stop_mask, ~eval_mask, eval_mask)))
        self._states = {}
        self._fold_cache = {}
        self._full_cache = {}

    def _validate_meta(self, table, split):
        reference = self.manifest.loc[self.manifest["split"].eq(split)].reset_index(drop=True)
        if not table.loc[:, reference.columns].equals(reference):
            raise ValueError(f"{split} metadata differs from partitions.csv")

    def _state(self, scope, fold, cap, indices):
        key = (scope, fold, cap)
        if key not in self._states:
            state = fit_preprocessor(self.clean.iloc[indices], self.train["id"].iloc[indices],
                                     vocab_cap=cap)
            if cap == 100 and scope in {"outer", "full"}:
                folder = (self.path / "cv" / f"fold_{fold}" if scope == "outer"
                          else self.path / "full_train")
                saved = json.loads((folder / "preprocessor.json").read_text())
                if state != saved:
                    raise ValueError(f"Refitted preprocessing differs from {folder}")
            self._states[key] = state
        return self._states[key]

    def folds(self, config):
        """Yield inner-update, stopping, outer-fit, outer-eval pairs and eval positions."""
        key = _features(config)
        for fold, (update, stop, fit, evaluate) in enumerate(self._splits):
            cache_key = (key, fold)
            if cache_key not in self._fold_cache:
                inner = self._state("inner", fold, key[0], update)
                outer = self._state("outer", fold, key[0], fit)
                pairs = []
                for indices, state in ((update, inner), (stop, inner), (fit, outer), (evaluate, outer)):
                    pairs.extend((_matrix(self.clean.iloc[indices], state, key), self.y[indices]))
                self._fold_cache[cache_key] = (*pairs, evaluate)
            yield self._fold_cache[cache_key]

    def full(self, config):
        """Return full-training features, targets and full-training fitted state."""
        key = _features(config)
        if key not in self._full_cache:
            state = self._state("full", None, key[0], np.arange(len(self.y)))
            self._full_cache[key] = (_matrix(self.clean, state, key), self.y, state)
        return self._full_cache[key]

    def validation(self, config, state):
        """Read the external validation partition for a frozen finalist."""
        meta, raw, clean, y = _read_rows(self.path, "validation")
        self._validate_meta(meta, "validation")
        return _matrix(clean, state, _features(config)), y, meta, raw
