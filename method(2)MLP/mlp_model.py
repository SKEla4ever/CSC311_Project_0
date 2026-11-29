"""One-hidden-layer ReLU classifier with NumPy mini-batch gradient descent."""

import numpy as np


def _initialize(n_inputs, width, rng):
    return {
        "W1": rng.normal(0, (2 / n_inputs) ** 0.5, (n_inputs, width)),
        "b1": np.zeros(width),
        "W2": rng.normal(0, (1 / width) ** 0.5, (width, 3)),
        "b2": np.zeros(3),
    }


def _forward(X, weights):
    hidden = np.maximum(0, X @ weights["W1"] + weights["b1"])
    logits = hidden @ weights["W2"] + weights["b2"]
    return hidden, logits


def _softmax(logits):
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def predict_proba(X, weights):
    """Return probabilities in the saved class order."""
    return _softmax(_forward(X, weights)[1])


def _learning_scores(X, y, weights):
    logits = _forward(X, weights)[1]
    shifted = logits - logits.max(axis=1, keepdims=True)
    nll = np.log(np.exp(shifted).sum(axis=1)) - shifted[np.arange(len(y)), y]
    return float(nll.mean()), float((logits.argmax(axis=1) == y).mean())


def _gradients(X, y, weights, l2):
    hidden, logits = _forward(X, weights)
    delta = _softmax(logits)
    delta[np.arange(len(y)), y] -= 1
    delta /= len(y)
    hidden_delta = (delta @ weights["W2"].T) * (hidden > 0)
    return {
        "W1": X.T @ hidden_delta + l2 * weights["W1"],
        "b1": hidden_delta.sum(axis=0),
        "W2": hidden.T @ delta + l2 * weights["W2"],
        "b2": delta.sum(axis=0),
    }


def fit(X, y, *, width, l2, lr, seed, epochs=500, stop=None):
    """Train with shuffled 32-row mini-batches.

    With a stopping set, return weights from the true minimum stopping NLL.
    The patience reference changes only after an improvement of at least 1e-4.
    Without a stopping set, return weights from exactly the requested epoch.
    """
    X = np.ascontiguousarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.intp)
    if not len(y) or epochs < 1 or X.ndim != 2 or len(X) != len(y):
        raise ValueError("A nonempty aligned training set and positive epochs are required.")
    if stop is not None:
        stop_X = np.ascontiguousarray(stop[0], dtype=np.float64)
        stop_y = np.asarray(stop[1], dtype=np.intp)
    rng = np.random.default_rng(seed)
    weights = _initialize(X.shape[1], width, rng)
    history = []
    minimum_nll = patience_reference = float("inf")
    best_weights = None
    last_reset = 0
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(y))
        for first in range(0, len(order), 32):
            rows = order[first:first + 32]
            gradient = _gradients(X[rows], y[rows], weights, l2)
            for name in weights:
                weights[name] -= lr * gradient[name]
        train_nll, train_acc = _learning_scores(X, y, weights)
        stop_nll = stop_acc = None
        reset = False
        if stop is not None:
            stop_nll, stop_acc = _learning_scores(stop_X, stop_y, weights)
            if stop_nll < minimum_nll:
                minimum_nll = stop_nll
                best_weights = {name: value.copy() for name, value in weights.items()}
            if patience_reference - stop_nll >= 1e-4:
                patience_reference = stop_nll
                last_reset = epoch
                reset = True
        history.append({
            "epoch": epoch, "train_nll": train_nll, "train_accuracy": train_acc,
            "stop_nll": stop_nll, "stop_accuracy": stop_acc, "patience_reset": reset,
        })
        if stop is not None and epoch - last_reset >= 30:
            break
    return best_weights if stop is not None else weights, history


def metrics(y, p):
    """Compute pooled scores, flooring and renormalizing only for reported NLL."""
    y = np.asarray(y, dtype=np.intp)
    p = np.asarray(p, dtype=np.float64)
    if p.shape != (len(y), 3) or len(y) == 0:
        raise ValueError("Expected one three-class probability vector for every label.")
    if (not np.isfinite(p).all() or np.any(p < 0)
            or not np.allclose(p.sum(axis=1), 1) or np.any((y < 0) | (y > 2))):
        raise ValueError("Invalid probabilities or labels.")
    pred = p.argmax(axis=1)
    cm = np.bincount(3 * y + pred, minlength=9).reshape(3, 3)
    correct = cm.diagonal()
    precision = correct / np.maximum(cm.sum(axis=0), 1)
    recall = correct / np.maximum(cm.sum(axis=1), 1)
    f1 = 2 * correct / np.maximum(cm.sum(axis=0) + cm.sum(axis=1), 1)
    nll_prob = np.maximum(p, 1e-12)
    nll_prob /= nll_prob.sum(axis=1, keepdims=True)
    return {
        "accuracy": float(correct.sum() / len(y)), "macro_f1": float(f1.mean()),
        "nll": float(-np.log(nll_prob[np.arange(len(y)), y]).mean()),
        "brier": float(np.square(p - np.eye(3)[y]).sum(axis=1).mean()),
        "clipped_entries": int((p < 1e-12).sum()),
        "confusion_matrix": cm.tolist(), "precision": precision.tolist(),
        "recall": recall.tolist(), "f1": f1.tolist(), "support": cm.sum(axis=1).tolist(),
    }


def _check_derivatives(l2):
    """Compare every derivative on a deterministic example to central differences."""
    rng = np.random.default_rng(311)
    X = rng.normal(size=(8, 5))
    y = np.arange(8) % 3
    weights = _initialize(5, 4, rng)
    step = 1e-5

    def objective():
        penalty = np.square(weights["W1"]).sum() + np.square(weights["W2"]).sum()
        return _learning_scores(X, y, weights)[0] + l2 * penalty / 2

    gradients = _gradients(X, y, weights, l2)
    errors = {}
    relative = {}
    for name, array in weights.items():
        numeric = np.empty_like(array)
        for idx in np.ndindex(array.shape):
            old = array[idx]
            array[idx] = old + step
            high = objective()
            array[idx] = old - step
            low = objective()
            array[idx] = old
            numeric[idx] = (high - low) / (2 * step)
        diff = np.abs(numeric - gradients[name])
        errors[name] = float(diff.max())
        relative[name] = float(diff.max() / max(1e-10, np.abs(numeric).max()))
    if max(relative.values()) > 1e-6:
        raise AssertionError(f"Gradient check failed: {relative}")
    return {"passed": True, "step": step, "max_abs_error": max(errors.values()),
            "max_abs_error_by_parameter": errors, "relative_error_by_parameter": relative}


def gradient_check():
    """Check both objectives, stable softmax and learning on separable examples."""
    derivative_checks = {str(l2): _check_derivatives(l2) for l2 in (0.0, 0.025)}
    logits = np.array([[1000., 999., -1000.], [-9999., -9999., -9999.]])
    probability = _softmax(logits)
    shifted = _softmax(logits + np.array([[8000.], [-10000.]]))
    np.testing.assert_allclose(probability, shifted, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(probability.sum(axis=1), 1.0)
    if not np.isfinite(probability).all() or np.any(probability < 0):
        raise AssertionError("Stable softmax produced invalid probabilities.")

    rng = np.random.default_rng(311)
    labels = np.repeat(np.arange(3), 6)
    centres = np.array([[2., 0.], [-1., 2.], [-1., -2.]])
    X = centres[labels] + rng.normal(scale=0.08, size=(len(labels), 2))
    weights, history = fit(X, labels, width=16, l2=0, lr=0.05, seed=42, epochs=150)
    synthetic = metrics(labels, predict_proba(X, weights))
    if synthetic["accuracy"] != 1.0 or synthetic["nll"] >= 0.05:
        raise AssertionError(f"Tiny separable dataset fit failed: {synthetic}")
    return {
        "passed": True,
        "max_abs_error": max(result["max_abs_error"] for result in derivative_checks.values()),
        "finite_differences_by_l2": derivative_checks,
        "softmax_shift_max_abs_error": float(np.max(np.abs(shifted - probability))),
        "separable_training": {
            "epochs": len(history), "accuracy": synthetic["accuracy"], "nll": synthetic["nll"],
        },
    }
