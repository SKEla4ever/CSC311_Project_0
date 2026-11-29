"""Predict sport labels from a raw course survey CSV using the frozen MLP."""

import json
from pathlib import Path

import numpy as np

from features import transform
from mlp_model import predict_proba
from survey_cleaning import CLASSES, clean_rows, read_raw


def predict_probabilities(filename):
    """Return one probability vector in Baseball, Basketball, Soccer order per row."""
    directory = Path(__file__).resolve().parent
    if not (directory / "mlp_model.npz").is_file():
        directory = directory / "mlp_results" / "predictor"
    settings = json.loads((directory / "mlp_config.json").read_text(encoding="utf-8"))
    state = json.loads((directory / "mlp_preprocessor.json").read_text(encoding="utf-8"))
    if list(CLASSES) != state["class_order"]:
        raise ValueError("The saved preprocessor has an unexpected class order.")
    config = settings["config"]
    inputs = transform(clean_rows(read_raw(filename)), state, view=config["view"],
                       representation=config["representation"], drop_fields=config["drop_fields"])
    if list(inputs.columns) != settings["features"]:
        raise ValueError("The transformed features do not match the exported MLP input order.")
    with np.load(directory / "mlp_model.npz", allow_pickle=False) as weights:
        return predict_proba(inputs.to_numpy(dtype=np.float64), weights)


def predict_all(filename):
    """Return one sport name per input record, in the supplied order."""
    probabilities = predict_probabilities(filename)
    return [CLASSES[i] for i in np.argmax(probabilities, axis=1)]
