"""Reproduce grouped development experiments and export the locked training finalist."""
import argparse
import csv
import json
import platform
from time import perf_counter
from collections import Counter, defaultdict
from functools import cached_property
from itertools import product
from pathlib import Path

import numpy as np

from nb_model import (HERE, TEXT, contributions, export_bytes, fit, load_model,
                      make_schema, posterior, transform_cleaned)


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
    def __init__(self, path, rows, full=False):
        self.pre = json.loads((path / "preprocessor.json").read_text())
        self.parts = []
        self.cache = {}
        with np.load(path / "matrices.npz", allow_pickle=False) as arrays:
            for prefix in (["train"] if full else ["fit", "eval"]):
                indices = arrays[prefix + "_row_index"]
                subset = [rows[int(i)] for i in indices]
                y = arrays[prefix + "_y"]
                assert [self.pre["class_order"][k] for k in y] == [r["label"] for r in subset]
                self.parts.append((subset, y, arrays[prefix + "_nb"]))
        if not full:
            a, b = [{r["id"] for r in part[0]} for part in self.parts]
            assert a.isdisjoint(b)

    @cached_property
    def vocabulary(self):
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
            blocks = [transform_cleaned(part[0], schema) for part in self.parts]
            self.cache[key] = schema, blocks
        return self.cache[key]

    def verify(self):
        schema, blocks = self.representation(100, "all", None)
        names = self.pre["feature_names"]["nb"]
        for block, (_, _, saved) in zip(blocks, self.parts):
            for q, spec in schema["fields"].items():
                status, x = block[q]
                np.testing.assert_array_equal(status, saved[:, names.index(q + "_status_code")])
                ok = np.isin(status, spec["eligible"])
                np.testing.assert_allclose(x[ok], saved[ok][:, [names.index(n) for n in spec["names"]]])

    def model(self, config):
        alpha, floor, cap, mode, omit = config
        schema, blocks = self.representation(cap, mode, omit)
        return schema, fit(schema, blocks[0], self.parts[0][1], alpha, floor), blocks


def metrics(y, p):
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
    results, decisions = {}, []

    def stage(name, configs):
        configs = list(dict.fromkeys(configs))
        write_json(logs / (name + ".json"), configs)
        for k in configs:
            if k in results:
                continue
            started = perf_counter()
            predictions, fold_scores = [], []
            for fold in folds:
                schema, params, blocks = fold.model(k)
                p = posterior(schema, params, blocks[1])
                predictions.append(p)
                fold_scores.append(metrics(fold.parts[1][1], p)["accuracy"])
            p = np.concatenate(predictions)
            schema, params, _ = full.model(k)
            size = len(export_bytes(params)) + len(json.dumps(schema, indent=2).encode())
            results[k] = dict(metrics=metrics(y, p), correct=(p.argmax(1) == y).astype(int),
                              probabilities=p, bytes=size, folds=fold_scores, seconds=perf_counter() - started)

    def best(keys):
        k, decision = select(list(keys), results, boot)
        decisions.append(decision)
        return k

    stage("1_grid", [(a, f, c, "all", None) for a, f, c in product(
        [.5, 1., 2., 5.], [.001, .01, .1], [50, 100])])
    first = best(results)
    second = best(k for k in results if k != first)
    stage("2_text", [(k[0], k[1], c, m, None) for k in [first, second]
                     for c, m in [(0, "structured"), (100, "song"), (50, "all"), (200, "all")]])
    target = best(results)
    stage("3_ablation", [(*target[:4], q) for q in ["price", "song"]])
    winner = best(results)
    write_json(logs / "selection.json", decisions)
    keys = ["alpha", "variance_floor", "vocab_cap", "text_mode", "omit"]
    records = []
    for k, run in results.items():
        records.append({**dict(zip(keys, k)), **run["metrics"], "bytes": run["bytes"], "fold_accuracy": run["folds"],
                        "elapsed_seconds": run["seconds"]})
    write_csv(logs / "cv_results.csv", records)
    np.savez_compressed(logs / "grid_predictions.npz",
                        row_index=np.array([int(r["row_index"]) for r in ordered]),
                        probabilities=np.stack([run["probabilities"] for run in results.values()]))
    summary = json.loads((data / "run_summary.json").read_text())
    schema, params, blocks = full.model(winner)
    cfg = dict(zip(keys, winner))
    cfg.update(schema=schema, fit_rows=len(rows), fit_respondents=len(set(r["id"] for r in rows.values())),
               cleaner_version=summary["cleaner_version"], source_sha256=summary["source_sha256"],
               fold_seed=summary["fold_seed"], python_version=platform.python_version(), numpy_version=np.__version__)
    write_json(out / "nb_config.json", cfg)
    (out / "nb_model.npz").write_bytes(export_bytes(params))
    restored, weights = load_model(out)
    np.testing.assert_array_equal(posterior(restored, weights, blocks[0]), posterior(schema, params, blocks[0]))
    p = results[winner]["probabilities"]
    save_predictions(logs / "oof_predictions.csv", ordered, p, schema["classes"])
    diagnostics(out, records, winner, schema, params, blocks[0], full.parts[0][1], folds, y, p, boot)
    print("Locked finalist", winner, results[winner]["metrics"])


def save_predictions(path, rows, p, classes):
    write_csv(path, [dict(row_index=r["row_index"], id=r["id"], fold=r["cv_fold"], label=r["label"],
                          predicted=classes[v.argmax()], **dict(zip(classes, v))) for r, v in zip(rows, p)])


def validate(data, out):
    schema, params = load_model(out)
    rows = read_rows(data / "validation_cleaned.csv")
    blocks = transform_cleaned(rows, schema)
    p = posterior(schema, params, blocks)
    y = np.array([schema["classes"].index(r["label"]) for r in rows])
    result = metrics(y, p)
    result["accuracy_interval"] = interval(p.argmax(1) == y, bootstrap([int(r["id"]) for r in rows]))
    write_json(out / "experiments" / "validation.json", result)
    save_predictions(out / "experiments" / "validation_predictions.csv", rows, p, schema["classes"])
    print("External validation", result)


def diagnostics(out, records, winner, schema, params, blocks, train_y, folds, y, p, boot):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dest = out / "figures"
    dest.mkdir(exist_ok=True)
    classes = schema["classes"]
    colours = ["#287d78", "#b85d32", "#514896"]
    ratios, correlations = [], []
    for q, spec in schema["fields"].items():
        if spec["kind"] != "bernoulli" or not spec["names"]:
            continue
        log_p = params[q + "_content"][:, 1]
        status, x = blocks[q]
        names = spec["names"]
        for k, sport in enumerate(classes):
            margin = log_p[k] - np.max(np.delete(log_p, k, axis=0), axis=0)
            ratios.extend(dict(sport=sport, feature=n, log_ratio=float(v)) for n, v in zip(names, margin))
            obs = x[(train_y == k) & np.isin(status, spec["eligible"])]
            use = np.flatnonzero((obs.sum(0) >= 5) & ((1 - obs).sum(0) >= 5))
            if len(use) >= 2:
                corr = np.corrcoef(obs[:, use].T)
                a, b = np.triu_indices(len(use), k=1)
                j = np.argmax(corr[a, b])
                correlations.append(dict(sport=sport, first=names[use[a[j]]], second=names[use[b[j]]],
                                         correlation=float(corr[a[j], b[j]]), eligible_rows=len(obs)))

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for sport, ax, colour in zip(classes, axes, colours):
        top = sorted((r for r in ratios if r["sport"] == sport), key=lambda r: r["log_ratio"])[-5:]
        ax.barh([r["feature"].replace("_option_", ": ") for r in top], [r["log_ratio"] for r in top], color=colour)
        ax.set(title=sport, xlabel="Log likelihood ratio")
    fig.savefig(dest / "feature_ratios.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), layout="constrained")
    for ax, (metric, title) in zip(axes, [("accuracy", "OOF accuracy"), ("nll", "OOF NLL"),
                                         ("brier", "OOF Brier score")]):
        for cap, colour in zip([50, 100], colours):
            for floor, style in zip([.001, .01, .1], ["-", "--", ":"]):
                grid = [r for r in records[:24] if r["vocab_cap"] == cap and r["variance_floor"] == floor]
                ax.plot([r["alpha"] for r in grid], [r[metric] for r in grid], style, color=colour,
                        marker=".", label=f"{cap} / {floor:g}")
        ax.set(xlabel="Additive smoothing", ylabel=title)
    axes[-1].legend(title="Cap / floor", fontsize=7)
    fig.savefig(dest / "grid.png", dpi=160)
    plt.close(fig)

    hard = p.argmax(1)
    calibration = []
    for low, high in [(0, .6), (.6, .8), (.8, .95), (.95, 1.01)]:
        mask = (p.max(1) >= low) & (p.max(1) < high)
        if mask.any():
            calibration.append(dict(min_confidence=low, count=int(mask.sum()), confidence=float(p[mask].max(1).mean()),
                                    accuracy=float((hard[mask] == y[mask]).mean())))
    margins = defaultdict(list)
    for fold in folds:
        sch, theta, b = fold.model(winner)
        pieces = contributions(sch, theta, b[1])
        pred = posterior(sch, theta, b[1]).argmax(1)
        for i, (actual, chosen) in enumerate(zip(fold.parts[1][1], pred)):
            if actual != chosen:
                for field, values in pieces.items():
                    margins[classes[actual], classes[chosen], field].append(values[i, chosen] - values[i, actual])
    errors = [dict(actual=a, predicted=b, field=q, count=len(v), mean_log_advantage=float(np.mean(v)))
              for (a, b, q), v in margins.items()]
    logs = out / "experiments"
    write_csv(logs / "error_fields.csv", errors)
    write_csv(logs / "feature_ratios.csv", ratios)
    write_json(logs / "diagnostics.json", dict(accuracy_interval=interval(hard == y, boot),
               correlations=correlations, calibration=calibration))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE.parent / "processed_v0")
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--validate-locked", action="store_true",
                        help="Evaluate the already exported finalist on external validation")
    args = parser.parse_args()
    (validate if args.validate_locked else main)(args.data, args.out)
