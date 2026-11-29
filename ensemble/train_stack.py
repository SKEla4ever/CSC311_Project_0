"""Fit a softmax stack on grouped out-of-fold predictions and compare on validation."""
import json

import numpy as np
import pandas as pd

from ensemble import CLASSES, HERE, MLP, NB, RF, ROOT, stack_probabilities

# Fixed before the validation comparison. Minimize mean NLL + L2 / 2 * ||W||².
L2 = 0.005


def load_split(split):
    metadata = ["row_index", "id", "label", "cv_fold"]
    reference = pd.read_csv(ROOT / "processed_v0" / f"{split}_cleaned.csv",
                            usecols=metadata).set_index("row_index", verify_integrity=True).sort_index()
    stem = "oof" if split == "train" else "validation"
    mlp_lock = json.loads((MLP / "mlp_config.json").read_text())
    arrays = []
    for folder in (RF / "experiments", MLP / "results", NB / "experiments"):
        df = pd.read_csv(folder / f"{stem}_predictions.csv").rename(columns={"fold": "cv_fold"})
        if folder.parent == MLP and split == "train":
            df = df[(df.pipeline == mlp_lock["id"]) & (df.seed == mlp_lock["seed"])]
        df = df.set_index("row_index", verify_integrity=True).sort_index()
        pd.testing.assert_frame_equal(reference, df[reference.columns])
        prob = df[list(CLASSES)].to_numpy()
        if not np.isfinite(prob).all() or (prob < 0).any() or not np.allclose(prob.sum(axis=1), 1):
            raise ValueError(f"Invalid probabilities in {folder}")
        arrays.append(prob)
    return reference, np.stack(arrays, axis=1)


def fit(base, y):
    x = base.reshape(len(base), 9)
    targets = np.eye(3)[y]
    weights = np.zeros((9, 3))
    bias = np.zeros(3)
    for _ in range(10000):
        delta = (stack_probabilities(base, weights, bias) - targets) / len(y)
        dw = x.T @ delta + L2 * weights
        db = delta.sum(axis=0)
        if max(np.abs(dw).max(), np.abs(db).max()) < 1e-8:
            return weights, bias
        weights -= dw
        bias -= db
    raise RuntimeError("Stack optimization did not converge")


def main():
    train, base = load_split("train")
    if train.cv_fold.isna().any() or train.groupby("id").cv_fold.nunique().ne(1).any():
        raise ValueError("Invalid respondent fold assignments")
    weights, bias = fit(base, pd.Categorical(train.label, categories=CLASSES).codes)
    model = {"base_order": ["RF", "MLP", "NB"], "classes": list(CLASSES), "l2": L2,
             "weights": weights.tolist(), "bias": bias.tolist()}
    (HERE / "stack_model.json").write_text(json.dumps(model, indent=2) + "\n")

    val, base = load_split("validation")
    if set(val.id) & set(train.id):
        raise ValueError("Validation overlaps training respondents")
    y = pd.Categorical(val.label, categories=CLASSES).codes
    candidates = dict(zip(model["base_order"], base.transpose(1, 0, 2)))
    candidates["average"] = base.mean(axis=1)
    candidates["stack"] = stack_probabilities(base, weights, bias)
    print("method   correct/rows  accuracy  macro-F1     NLL")
    for name, p in candidates.items():
        pred = p.argmax(axis=1)
        cm = np.bincount(3 * y + pred, minlength=9).reshape(3, 3)
        f1 = (2 * cm.diagonal() / (cm.sum(0) + cm.sum(1))).mean()
        safe = np.maximum(p, 1e-12)
        safe /= safe.sum(axis=1, keepdims=True)
        nll = -np.log(safe[np.arange(len(y)), y]).mean()
        print(f"{name:8} {sum(pred == y):3}/{len(y)}      {(pred == y).mean():.4f}    {f1:.4f}  {nll:.4f}")

    # Resample whole respondents and compare both methods on the same draws.
    for name in ("average", "stack"):
        rf_correct = (candidates["RF"].argmax(1) == y).astype(int)
        diff = (candidates[name].argmax(1) == y) - rf_correct
        by_id = pd.Series(diff, index=val.id).groupby(level=0).agg(["sum", "size"])
        draws = np.random.default_rng(311).integers(len(by_id), size=(2000, len(by_id)))
        gains = by_id["sum"].to_numpy()[draws].sum(1) / by_id["size"].to_numpy()[draws].sum(1)
        lo, hi = np.percentile(100 * gains, [2.5, 97.5])
        print(f"{name} vs RF: {100 * diff.mean():+.2f} points (paired 95% interval {lo:+.2f} to {hi:+.2f})")


if __name__ == "__main__":
    main()
