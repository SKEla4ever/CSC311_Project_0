"""Respondent-level uncertainty and staged pipeline selection for the MLP."""

import numpy as np

from mlp_model import metrics


def _bootstrap_design(groups, n_rows):
    groups = np.asarray(groups)
    if groups.shape != (n_rows,) or n_rows == 0:
        raise ValueError("Supply one respondent ID per evaluation row.")
    _, index = np.unique(groups, return_inverse=True)
    group_sizes = np.bincount(index)
    n_groups = len(group_sizes)
    draws = np.random.default_rng(311).integers(n_groups, size=(2000, n_groups))
    return index, draws, group_sizes[draws].sum(axis=1)


def _interval(values, design):
    # values may be correctness, or a paired difference averaged over seeds.
    index, draws, n_rows = design
    group_sums = np.bincount(index, weights=values)
    estimates = group_sums[draws].sum(axis=1) / n_rows
    return np.quantile(estimates, [0.025, 0.975]).tolist()


def ci_accuracy(y, p, groups):
    """Percentile interval for one model's row accuracy under group resampling."""
    y, p = np.asarray(y), np.asarray(p)
    if p.shape != (len(y), 3) or y.shape != (len(y),):
        raise ValueError("Expected a class code and a three-class probability vector per row.")
    return _interval(p.argmax(axis=1) == y, _bootstrap_design(groups, len(y)))


def select(candidates, y, groups, k=1):
    """Apply the direct-to-leader practical-tie rule k times, removing each winner.

    Each candidate supplies id, probs (one aligned probability array per seed),
    and bytes (a comparable serialized size). All candidates must use the same
    ordered list of seeds. Candidate order is the last tie breaker.
    """
    y = np.asarray(y)
    if not 1 <= k <= len(candidates):
        raise ValueError("k must be between one and the number of candidates.")
    if len({c["id"] for c in candidates}) != len(candidates):
        raise ValueError("Candidate IDs must be unique.")
    n_seeds = len(candidates[0]["probs"])
    design = _bootstrap_design(groups, len(y))
    scored = []
    correct_counts = []
    for order, candidate in enumerate(candidates):
        probs = np.asarray(candidate["probs"])
        if not n_seeds or probs.shape != (n_seeds, len(y), 3):
            raise ValueError("Every candidate needs the same seed, row and class dimensions.")
        seed_metrics = [metrics(y, p) for p in probs]
        correct = (probs.argmax(axis=2) == y).sum(axis=0)
        correct_counts.append(correct)
        scored.append({
            "order": order,
            "id": candidate["id"],
            "bytes": candidate["bytes"],
            "accuracy": float(correct.sum() / (n_seeds * len(y))),
            "macro_f1": float(np.mean([m["macro_f1"] for m in seed_metrics])),
            "nll": float(np.mean([m["nll"] for m in seed_metrics])),
            "brier": float(np.mean([m["brier"] for m in seed_metrics])),
        })

    selected, comparisons = [], []
    for rank in range(1, k + 1):
        remaining = [c for c in scored if c["id"] not in selected]
        leader = min(remaining, key=lambda c: (-c["accuracy"], -c["macro_f1"], c["nll"], c["order"]))
        tied, round_rows = [], []
        for c in remaining:
            # Subtract before averaging. Identical pooled accuracies and
            # bootstrap draws with zero difference then remain exact.
            diff = correct_counts[c["order"]] - correct_counts[leader["order"]]
            low, high = _interval(diff, design)
            low, high = low / n_seeds, high / n_seeds
            within_point = abs(int(diff.sum())) * 100 <= n_seeds * len(y)
            eligible = within_point and low <= 0 <= high
            if eligible:
                tied.append(c)
            round_rows.append({
                **c, "rank": rank, "leader": leader["id"],
                "accuracy_difference": float(diff.mean() / n_seeds),
                "ci_low": low, "ci_high": high,
                "within_one_point": within_point, "practical_tie": eligible,
            })
        winner = min(tied, key=lambda c: (-c["macro_f1"], c["bytes"], c["nll"], c["order"]))
        selected.append(winner["id"])
        comparisons.extend({**row, "selected": row["id"] == winner["id"]} for row in round_rows)
    return selected, comparisons
