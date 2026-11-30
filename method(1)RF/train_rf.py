"""Reproduce grouped Random Forest experiments and export the locked training finalist."""
import argparse
import csv
import json
import math
import platform
from collections import Counter, defaultdict
from functools import cached_property
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from rf_model import (FIELDS, HERE, PRICE_OK, TEXT, export_bytes, feature_fields, forest_proba,
                      load_model, make_schema, pack, predict_proba, transform_cleaned)

TREES = 200
SEEDS = (42, 7, 2026)  # 42 is the deployment seed; the others only test stability
KEYS = ["max_depth", "min_samples_leaf", "max_features", "vocab_cap", "text_mode", "omit"]
FOLLOW_UP_CAP = 12  # additional distinct pipelines allowed after the 24-setting grid


def per_split(width, rule):
    """Number of features tried at each split for a fitted input dimension."""
    root = math.isqrt(width)
    return max(1, {"sqrt": root, "half": width // 2, "half_sqrt": root // 2, "double_sqrt": 2 * root}[rule])


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class Partition:
    """One saved fitting/evaluation split with its fitted preprocessor."""

    def __init__(self, path, rows, full=False):
        self.pre = json.loads((path / "preprocessor.json").read_text())
        self.parts = []
        self.cache = {}
        with np.load(path / "matrices.npz", allow_pickle=False) as arrays:
            for prefix in (["train"] if full else ["fit", "eval"]):
                subset = [rows[int(i)] for i in arrays[prefix + "_row_index"]]
                y = arrays[prefix + "_y"]
                assert [self.pre["class_order"][k] for k in y] == [r["label"] for r in subset]
                self.parts.append((subset, y, arrays[prefix + "_rf"]))
        if not full:
            a, b = [{r["id"] for r in part[0]} for part in self.parts]
            assert a.isdisjoint(b)

    @cached_property
    def vocabulary(self):
        """Every eligible word per field, ranked as the shared cleaner ranks them."""
        ranked = {}
        for q in TEXT:
            docs, ids = Counter(), defaultdict(set)
            for r in self.parts[0][0]:
                if r[q + "_status"] == "observed":
                    words = set(json.loads(r[q + "_tokens"]))
                    docs.update(words)
                    for w in words:
                        ids[w].add(r["id"])
            ranked[q] = sorted((w for w in docs if len(ids[w]) >= self.pre["min_respondents"]),
                               key=lambda w: (-docs[w], w))
            assert ranked[q][:self.pre["vocab_cap"]] == self.pre["vocabularies"][q]
        return ranked

    def representation(self, cap, mode, omit):
        key = cap, mode, omit
        if key not in self.cache:
            vocab = {q: words[:cap] for q, words in self.vocabulary.items()}
            schema = make_schema(self.pre, vocab, mode, omit)
            self.cache[key] = schema, [transform_cleaned(part[0], schema) for part in self.parts]
        return self.cache[key]

    def verify(self):
        """The rebuilt cap-100 features must equal the shared `rf` matrices exactly."""
        schema, blocks = self.representation(100, "all", None)
        assert schema["names"] == self.pre["feature_names"]["rf"]
        for x, (_, _, saved) in zip(blocks, self.parts):
            np.testing.assert_array_equal(x, saved)


def grow(x, y, config, seed):
    """Fit one forest and return it in the exported NumPy format, checked against the fitted model."""
    from sklearn.ensemble import RandomForestClassifier

    depth, leaf, features = config[:3]
    model = RandomForestClassifier(
        n_estimators=TREES, criterion="entropy", max_depth=depth, min_samples_leaf=leaf, min_samples_split=2,
        max_features=per_split(x.shape[1], features), bootstrap=True, class_weight=None, ccp_alpha=0.0, random_state=seed, n_jobs=-1)
    model.fit(x, y)
    assert list(model.classes_) == [0, 1, 2]
    trees = []
    for estimator in model.estimators_:
        t = estimator.tree_
        counts = t.value[:, 0, :]
        if np.allclose(counts.sum(1), 1):  # stored as class fractions
            counts = counts * t.weighted_n_node_samples[:, None]
        assert np.allclose(counts, np.round(counts), atol=1e-6)
        trees.append((t.feature, t.threshold, t.children_left, t.children_right, np.round(counts)))
    forest = pack(trees)
    assert np.abs(forest_proba(forest, x) - model.predict_proba(x)).max() < 1e-9
    return forest, model


def metrics(y, p):
    # Same conventions as method(3)NaiveBayes/train_nb.py so the families are comparable.
    hard = p.argmax(1)
    cm = np.bincount(3 * y + hard, minlength=9).reshape(3, 3)
    recall = cm.diagonal() / np.maximum(1, cm.sum(1))
    precision = cm.diagonal() / np.maximum(1, cm.sum(0))
    f1 = 2 * cm.diagonal() / np.maximum(1, cm.sum(0) + cm.sum(1))
    safe = np.maximum(p, 1e-12)
    safe /= safe.sum(1, keepdims=True)
    return dict(accuracy=float(np.mean(y == hard)), macro_f1=float(f1.mean()),
                nll=float(-np.log(safe[np.arange(len(y)), y]).mean()),
                brier=float(np.square(p - np.eye(3)[y]).sum(1).mean()),
                clipped=int((p < 1e-12).sum()), confidence=float(p.max(1).mean()),
                precision=precision.tolist(), recall=recall.tolist(), confusion=cm.tolist())


def bootstrap(ids):
    groups, inverse = np.unique(ids, return_inverse=True)
    draws = np.random.default_rng(311).integers(len(groups), size=(2000, len(groups)))
    return inverse, draws


def interval(values, boot):
    inverse, draws = boot
    sums = np.bincount(inverse, weights=values)
    sizes = np.bincount(inverse)
    return np.quantile(sums[draws].sum(1) / sizes[draws].sum(1), [.025, .975]).tolist()


def select(keys, results, boot):
    def metric(k, name):
        return results[k]["metrics"][name]
    leader = min(keys, key=lambda k: (-metric(k, "accuracy"), -metric(k, "macro_f1"), metric(k, "nll")))
    candidates, comparisons = [], []
    for k in keys:
        gap = metric(leader, "accuracy") - metric(k, "accuracy")
        if gap <= .01 + 1e-12:
            ci = interval(results[k]["correct"] - results[leader]["correct"], boot)
            comparisons.append({"candidate": k, "gap": gap, "interval": ci})
            if ci[0] <= 0 <= ci[1]:
                candidates.append(k)
    winner = min(candidates, key=lambda k: (-metric(k, "macro_f1"), results[k]["bytes"], metric(k, "nll")))
    return winner, dict(leader=leader, winner=winner, comparisons=comparisons)


def main(data, out):
    out.mkdir(exist_ok=True, parents=True)
    logs = out / "experiments"
    logs.mkdir(exist_ok=True)
    rows = {int(r["row_index"]): r for r in read_rows(data / "train_cleaned.csv")}
    folds = [Partition(data / "cv" / f"fold_{i}", rows) for i in range(5)]
    full = Partition(data / "full_train", rows, full=True)
    for part in [full, *folds]:
        part.verify()
    ordered = [r for f in folds for r in f.parts[1][0]]
    assert sorted(int(r["row_index"]) for r in ordered) == sorted(rows)
    assert all(int(r["cv_fold"]) == i for i, f in enumerate(folds) for r in f.parts[1][0])
    y = np.concatenate([f.parts[1][1] for f in folds])
    boot = bootstrap([int(r["id"]) for r in ordered])
    results, seeded, decisions = {}, {}, []

    def export(k):
        schema, (x,) = full.representation(*k[3:])
        forest, model = grow(x, full.parts[0][1], k, SEEDS[0])
        return schema, forest, model, x

    def run(k, seed):
        """Grouped out-of-fold predictions for one configuration and seed, scored from the export format."""
        started = perf_counter()
        predictions, fold_scores, fit_scores, nodes = [], [], [], []
        for fold in folds:
            _, (fit_x, eval_x) = fold.representation(*k[3:])
            forest, _ = grow(fit_x, fold.parts[0][1], k, seed)
            p = forest_proba(forest, eval_x)
            predictions.append(p)
            fold_scores.append(float(np.mean(p.argmax(1) == fold.parts[1][1])))
            fit_scores.append(float(np.mean(forest_proba(forest, fit_x).argmax(1) == fold.parts[0][1])))
            nodes.append(len(forest["feature"]))
        p = np.concatenate(predictions)
        return dict(metrics=metrics(y, p), correct=(p.argmax(1) == y).astype(int), probabilities=p,
                    folds=fold_scores, fit_accuracy=float(np.mean(fit_scores)), nodes=float(np.mean(nodes)),
                    seconds=perf_counter() - started)

    def stage(name, configs):
        configs = list(dict.fromkeys(configs))
        write_json(logs / (name + ".json"), configs)  # the plan is on disk before any score exists
        for k in configs:
            if k not in results:
                results[k] = run(k, SEEDS[0])
                schema, forest, _, _ = export(k)
                results[k]["bytes"] = len(export_bytes(forest)) + len(json.dumps(schema, indent=2).encode())
                print(name, k, round(results[k]["metrics"]["accuracy"], 4), flush=True)

    def best(keys, pool=None):
        k, decision = select(list(keys), pool or results, boot)
        decisions.append(decision)
        return k

    stage("1_grid", [(d, leaf, f, 100, "all", None) for d, leaf, f in product(
        [4, 8, 12, None], [1, 3, 8], ["sqrt", "half"])])
    first = best(results)
    second = best(k for k in results if k != first)
    stage("2_text", [(*k[:3], c, m, None) for k in [first, second]
                     for c, m in [(0, "structured"), (100, "song"), (50, "all"), (200, "all")]])
    target = best(results)
    stage("3_ablation", [(*target[:5], q) for q in ["price", "song"]])
    current = best(results)
    # Boundary extension, only with unused follow-up slots: if the best pipeline sits on the lowest
    # grid value for features per split, try half and double that value on the same pipeline.
    spare = FOLLOW_UP_CAP - (len(results) - 24)
    extension = ["half_sqrt", "double_sqrt"][:spare] if current[2] == "sqrt" else []
    stage("4_boundary", [(*current[:2], f, *current[3:]) for f in extension])
    first = best(results)
    second = best(k for k in results if k != first)
    finalists = [first, second]
    write_json(logs / "5_seeds.json", dict(configurations=finalists, seeds=list(SEEDS)))
    averaged = {}
    for k in finalists:
        seeded[k, SEEDS[0]] = results[k]
        for seed in SEEDS[1:]:
            seeded[k, seed] = run(k, seed)
            print("5_seeds", k, seed, round(seeded[k, seed]["metrics"]["accuracy"], 4), flush=True)
        runs = [seeded[k, seed] for seed in SEEDS]
        averaged[k] = dict(metrics={name: float(np.mean([r["metrics"][name] for r in runs]))
                                    for name in ("accuracy", "macro_f1", "nll")},
                           correct=np.mean([r["correct"] for r in runs], axis=0), bytes=results[k]["bytes"])
    winner = best(finalists, averaged)
    write_json(logs / "selection.json", decisions)

    records, stack = [], []
    extra = {(k, seed): run_ for (k, seed), run_ in seeded.items() if seed != SEEDS[0]}
    for (k, seed), run_ in [*(((k, SEEDS[0]), r) for k, r in results.items()), *extra.items()]:
        named = dict(zip(KEYS, k))
        named["max_depth"] = "None" if k[0] is None else k[0]
        records.append({**named, "seed": seed, **run_["metrics"], "fit_accuracy": run_["fit_accuracy"],
                        "mean_nodes": run_["nodes"], "bytes": results[k]["bytes"],
                        "fold_accuracy": run_["folds"], "elapsed_seconds": run_["seconds"]})
        stack.append(run_["probabilities"])
    write_csv(logs / "cv_results.csv", records)
    np.savez_compressed(logs / "grid_predictions.npz", probabilities=np.stack(stack),
                        row_index=np.array([int(r["row_index"]) for r in ordered]))

    import sklearn
    summary = json.loads((data / "run_summary.json").read_text())
    schema, forest, model, x = export(winner)
    width = len(schema["names"])
    cfg = dict(zip(KEYS, winner))
    cfg.update(n_estimators=TREES, criterion="entropy", bootstrap=True, seed=SEEDS[0], feature_count=width,
               features_per_split=per_split(width, winner[2]),
               nodes=int(len(forest["feature"])), schema=schema, fit_rows=len(rows),
               fit_respondents=len(set(r["id"] for r in rows.values())),
               cleaner_version=summary["cleaner_version"], source_sha256=summary["source_sha256"],
               fold_seed=summary["fold_seed"], python_version=platform.python_version(),
               numpy_version=np.__version__, sklearn_version=sklearn.__version__)
    write_json(out / "rf_config.json", cfg)
    (out / "rf_model.npz").write_bytes(export_bytes(forest))
    train_rows = full.parts[0][0]
    reloaded = predict_proba(train_rows, out)
    assert np.abs(reloaded - model.predict_proba(x)).max() < 1e-9
    np.testing.assert_array_equal(predict_proba(train_rows[::-1], out)[::-1], reloaded)
    np.testing.assert_array_equal(predict_proba(train_rows[:7], out), reloaded[:7])
    fit_y = np.array([schema["classes"].index(r["label"]) for r in train_rows])
    write_json(logs / "training.json", metrics(fit_y, reloaded))  # the export scored on the rows it was fitted on

    p = results[winner]["probabilities"]
    save_predictions(logs / "oof_predictions.csv", ordered, p, schema["classes"])
    diagnostics(out, records, winner, finalists, seeded, schema, model, folds, ordered, y, p, boot)
    print("Locked finalist", winner, averaged[winner]["metrics"], results[winner]["metrics"])


def save_predictions(path, rows, p, classes):
    write_csv(path, [dict(row_index=r["row_index"], id=r["id"], fold=r["cv_fold"], label=r["label"],
                          predicted=classes[v.argmax()], **dict(zip(classes, v))) for r, v in zip(rows, p)])


def validate(data, out):
    schema, forest = load_model(out)
    rows = read_rows(data / "validation_cleaned.csv")
    p = forest_proba(forest, transform_cleaned(rows, schema))
    y = np.array([schema["classes"].index(r["label"]) for r in rows])
    result = metrics(y, p)
    result["accuracy_interval"] = interval(p.argmax(1) == y, bootstrap([int(r["id"]) for r in rows]))
    write_json(out / "experiments" / "validation.json", result)
    save_predictions(out / "experiments" / "validation_predictions.csv", rows, p, schema["classes"])
    print("External validation", result)


def answered(row, field):
    return row[field + "_status"] in (PRICE_OK if field == "price" else {"observed"})


def diagnostics(out, records, winner, finalists, seeded, schema, model, folds, ordered, y, p, boot, repeats=30):
    logs = out / "experiments"
    classes = schema["classes"]
    present = [q for q in FIELDS if q != schema["omit"]]
    hard = p.argmax(1)

    # Grouped permutation importance on held-out folds: shuffle one whole field's columns across the
    # evaluation rows of each fold, then pool the folds. Fitting rows are never touched.
    rng = np.random.default_rng(311)
    correct = {q: np.zeros(repeats) for q in present}
    log_loss = {q: np.zeros(repeats) for q in present}
    for fold in folds:
        fold_schema, (fit_x, eval_x) = fold.representation(*winner[3:])
        forest, _ = grow(fit_x, fold.parts[0][1], winner, SEEDS[0])
        eval_y = fold.parts[1][1]
        owner = np.array(feature_fields(fold_schema))
        for q in present:
            cols = np.flatnonzero(owner == q)
            for rep in range(repeats):
                shuffled = eval_x.copy()
                shuffled[:, cols] = eval_x[rng.permutation(len(eval_x))][:, cols]
                probability = forest_proba(forest, shuffled)
                correct[q][rep] += np.sum(probability.argmax(1) == eval_y)
                log_loss[q][rep] -= np.log(np.maximum(probability[np.arange(len(eval_y)), eval_y], 1e-12)).sum()
    base = metrics(y, p)
    owner = np.array(feature_fields(schema))
    importance = []
    for q in present:
        drop = base["accuracy"] - correct[q] / len(y)
        importance.append(dict(field=q, columns=int(np.sum(owner == q)), accuracy_drop=float(drop.mean()),
                               accuracy_drop_sd=float(drop.std()),
                               nll_increase=float((log_loss[q] / len(y)).mean() - base["nll"]),
                               impurity_share=float(model.feature_importances_[owner == q].sum())))
    importance.sort(key=lambda r: -r["accuracy_drop"])
    write_csv(logs / "importance.csv", importance)
    write_csv(logs / "feature_importance.csv", [
        dict(feature=schema["names"][j], field=owner[j], impurity_importance=float(model.feature_importances_[j]))
        for j in np.argsort(-model.feature_importances_)])

    # Where the held-out errors are.
    wrong = hard != y
    text_count = np.array([sum(answered(r, q) for q in TEXT) for r in ordered])
    blank = np.array([not any(answered(r, q) for q in FIELDS) for r in ordered])
    song = np.array([answered(r, "song") for r in ordered])
    groups = [("All held-out rows", np.ones(len(y), bool)), ("Song answered", song), ("Song not answered", ~song),
              *[(f"{n} of 3 text fields answered", text_count == n) for n in range(4)],
              ("Every field unanswered", blank)]
    write_csv(logs / "error_groups.csv", [
        dict(group=name, rows=int(mask.sum()), errors=int(wrong[mask].sum()),
             accuracy=float(1 - wrong[mask].mean()) if mask.any() else "",
             mean_top_probability=float(p[mask].max(1).mean()) if mask.any() else "")
        for name, mask in groups])
    # How often the forest's strongest yes/no clues appear in rows it got right versus wrong, per true sport.
    held_out_x = transform_cleaned(ordered, schema)
    binary = [j for j in np.argsort(-model.feature_importances_)
              if not schema["names"][j].endswith(("_value", "_log1p"))][:8]
    write_csv(logs / "error_clues.csv", [
        dict(sport=classes[a], feature=schema["names"][j], correct_rows=int(np.sum((y == a) & ~wrong)),
             wrong_rows=int(np.sum((y == a) & wrong)), rate_when_correct=float(held_out_x[(y == a) & ~wrong, j].mean()),
             rate_when_wrong=float(held_out_x[(y == a) & wrong, j].mean()))
        for a in range(3) for j in binary])
    per_person = Counter(Counter(int(r["id"]) for r, bad in zip(ordered, wrong) if bad).values())
    people = len({r["id"] for r in ordered})
    per_person[0] = people - sum(per_person.values())
    pairs = [dict(actual=classes[a], predicted=classes[b], count=int(np.sum((y == a) & (hard == b))),
                  mean_top_probability=float(p[(y == a) & (hard == b)].max(1).mean()))
             for a in range(3) for b in range(3) if a != b and np.any((y == a) & (hard == b))]
    calibration = []
    for low, high in [(0, .6), (.6, .8), (.8, .95), (.95, 1.01)]:
        mask = (p.max(1) >= low) & (p.max(1) < high)
        if mask.any():
            calibration.append(dict(min_confidence=low, count=int(mask.sum()), confidence=float(p[mask].max(1).mean()),
                                    accuracy=float((hard[mask] == y[mask]).mean())))
    stability = [dict(configuration=list(k), seed=seed, accuracy=seeded[k, seed]["metrics"]["accuracy"],
                      macro_f1=seeded[k, seed]["metrics"]["macro_f1"], nll=seeded[k, seed]["metrics"]["nll"],
                      agreement_with_seed_42=float(np.mean(
                          seeded[k, seed]["probabilities"].argmax(1) == seeded[k, SEEDS[0]]["probabilities"].argmax(1))))
                 for k in finalists for seed in SEEDS]
    write_json(logs / "diagnostics.json", dict(
        accuracy_interval=interval(hard == y, boot), seed_stability=stability, calibration=calibration,
        confusion_pairs=pairs, errors_per_respondent={str(n): per_person[n] for n in sorted(per_person)},
        confidence_when_correct=float(p[~wrong].max(1).mean()), confidence_when_wrong=float(p[wrong].max(1).mean())))
    figures(out / "figures", records, importance)


def figures(dest, records, importance):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dest.mkdir(exist_ok=True)
    ink, muted, grid = "#0b0b0b", "#52514e", "#e4e3df"
    series = ["#2a78d6", "#eb6834", "#1baf7a"]  # validated categorical slots 1-3
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": grid, "axes.labelcolor": muted, "text.color": ink,
                         "xtick.color": muted, "ytick.color": muted, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlesize": 10, "axes.titleweight": "bold",
                         "axes.titlelocation": "left", "figure.facecolor": "white"})

    depths = ["4", "8", "12", "None"]
    first = [r for r in records[:24] if r["seed"] == SEEDS[0]]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), sharey=True, layout="constrained")
    for ax, (features, title) in zip(axes, [("sqrt", "√D features tried per split"),
                                           ("half", "D/2 features tried per split")]):
        for leaf, colour in zip([1, 3, 8], series):
            runs = {str(r["max_depth"]): r for r in first
                    if r["max_features"] == features and r["min_samples_leaf"] == leaf}
            ax.plot(depths, [100 * runs[d]["fit_accuracy"] for d in depths], "--", color=colour, lw=2,
                    marker="o", ms=5, mfc="white", mew=1.5)
            ax.plot(depths, [100 * runs[d]["accuracy"] for d in depths], "-", color=colour, lw=2, marker="o",
                    ms=6, mec="white", mew=1, label=f"Minimum leaf size {leaf}")
        ax.set(title=title, xlabel="Maximum tree depth")
        ax.set_xticks(range(4), ["4", "8", "12", "No limit"])
        ax.grid(axis="y", color=grid, lw=.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    handles += [plt.Line2D([], [], color=muted, lw=2, ls="-"), plt.Line2D([], [], color=muted, lw=2, ls="--")]
    labels += ["Held-out folds", "Fitting folds"]
    fig.legend(handles, labels, loc="outside lower center", ncols=5, frameon=False)
    fig.savefig(dest / "grid.png", dpi=160)
    plt.close(fig)

    shown = importance[::-1]
    names = [r["field"].capitalize() for r in shown]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4), sharey=True, layout="constrained")
    drops = [100 * r["accuracy_drop"] for r in shown]
    spread = [100 * r["accuracy_drop_sd"] for r in shown]
    axes[0].barh(names, drops, xerr=spread, color=series[0], height=.62,
                 error_kw=dict(ecolor=muted, lw=1, capsize=2))
    axes[0].set(title="Held-out accuracy lost when the field is shuffled", xlabel="Percentage points")
    shares = [100 * r["impurity_share"] for r in shown]
    axes[1].barh(names, shares, color="#86b6ef", height=.62)
    axes[1].set(title="Share of impurity reduction in the fitted forest", xlabel="Percent of total")
    for ax, values, pad in zip(axes, [drops, shares], [spread, [0] * len(shares)]):
        ax.axvline(0, color=muted, lw=.8)
        ax.grid(axis="x", color=grid, lw=.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for i, v in enumerate(values[-3:], start=len(values) - 3):
            ax.annotate(f"{v:.1f}", (max(v, 0) + pad[i], i), xytext=(6, 0),
                        textcoords="offset points", va="center", color=ink, fontsize=8)
    fig.savefig(dest / "importance.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE.parent / "processed_v0")
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--validate-locked", action="store_true",
                        help="Evaluate the already exported finalist on external validation")
    args = parser.parse_args()
    (validate if args.validate_locked else main)(args.data, args.out)
