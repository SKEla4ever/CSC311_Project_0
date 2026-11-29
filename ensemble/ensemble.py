"""Combine the three saved CSC311 classifiers on a raw survey CSV."""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RF = ROOT / "method(1)RF"
MLP = ROOT / "method(2)MLP"
NB = ROOT / "method(3)NaiveBayes"
# The original method folders are standalone scripts with sibling imports.
for folder in (RF, MLP, NB):
    sys.path.insert(0, str(folder))

import nb_model
import rf_model
from pred import predict_probabilities as mlp_probabilities
from survey_cleaning import CLASSES, clean_rows, read_raw


def stack_probabilities(base, weights, bias):
    """Input axes are row, base model (RF, MLP, NB), and sport."""
    logits = base.reshape(len(base), 9) @ weights + bias
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def base_probabilities(filename):
    raw = read_raw(filename)
    if raw.empty:
        return np.empty((0, 3, 3))
    clean = clean_rows(raw)
    # RF and NB consume the shared cleaner's CSV representation.
    for col in clean.columns:
        if col.endswith(("_options", "_tokens")):
            clean[col] = clean[col].map(json.dumps)
        elif clean[col].dtype == bool:
            clean[col] = clean[col].astype(str)
    rows = clean.to_dict("records")
    return np.stack((rf_model.predict_proba(rows), mlp_probabilities(filename),
                     nb_model.predict_proba(rows)), axis=1)


def predict_probabilities(filename, method="stack"):
    base = base_probabilities(filename)
    if method == "average":
        return base.mean(axis=1)
    if method != "stack":
        raise ValueError("Choose stack or average.")
    model = json.loads((HERE / "stack_model.json").read_text())
    return stack_probabilities(base, model["weights"], model["bias"])


def predict_all(filename, method="stack"):
    return [CLASSES[i] for i in predict_probabilities(filename, method).argmax(axis=1)]
