"""Run the CSC311 MLP family experiment from the released V0 training split."""

import argparse
import hashlib
import io
import itertools
import json
import multiprocessing
import os
from pathlib import Path
import platform
import shutil
import time

# Each worker trains one small network at a time.
for variable in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from features import feature_columns
from mlp_data import Data
from mlp_model import fit, gradient_check, metrics, predict_proba
from mlp_selection import ci_accuracy, select
from survey_cleaning import CLASSES, HEADERS, clean_rows

ROOT = Path(__file__).resolve().parent
PRED_FILES = ("pred.py", "mlp_model.py", "survey_cleaning.py", "price.py", "features.py")


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def save_json(path, value):
    path.write_bytes(json_bytes(value))


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prediction_config(c, state):
    names = feature_columns(state, c["view"], representation=c["representation"], drop_fields=c["drop_fields"])
    return {"config": {k: c[k] for k in ("view", "representation", "drop_fields")},
            "features": names}


def export_bytes(c, state):
    # Uncompressed float64 NPZ has the same size for any values of these shapes.
    deploy = prediction_config(c, state)
    d, h = len(deploy["features"]), c["width"]
    buffer = io.BytesIO()
    np.savez(buffer, W1=np.zeros((d, h)), b1=np.zeros(h), W2=np.zeros((h, 3)), b2=np.zeros(3))
    return buffer.tell() + len(json_bytes(state)) + len(json_bytes(deploy))


def init_worker(directory):
    global worker_data
    worker_data = Data(directory)


def train_run(task):
    exp_id, c, seed = task
    start = time.perf_counter()
    params = {key: c[key] for key in ("width", "l2", "lr")}
    oof = np.full((len(worker_data.train), 3), np.nan)
    coverage = np.zeros(len(oof), dtype=int)
    curves, fold_results = [], []
    for fold, arrays in enumerate(worker_data.folds(c)):
        Xi, yi, Xs, ys, Xf, yf, Xe, ye, pos = arrays
        _, history = fit(Xi, yi, **params, seed=seed, stop=(Xs, ys))
        best = min(history, key=lambda row: row["stop_nll"])["epoch"]
        weights, _ = fit(Xf, yf, **params, seed=seed, epochs=best)
        oof[pos] = predict_proba(Xe, weights)
        coverage[pos] += 1
        scores = metrics(ye, oof[pos])
        train_scores = metrics(yf, predict_proba(Xf, weights))
        fold_results.append({"fold": fold, "features": Xf.shape[1], "inner_features": Xi.shape[1],
                             "best_epoch": best, "stopped_epoch": len(history), "eval_rows": len(pos),
                             "fit_accuracy": train_scores["accuracy"], "fit_nll": train_scores["nll"], **scores})
        curves.extend({"fold": fold, **row} for row in history)
    if not np.all(coverage == 1):
        raise ValueError("Incomplete or repeated out-of-fold predictions")
    return exp_id, seed, oof, fold_results, curves, time.perf_counter() - start


class Experiment:
    def __init__(self, data, out, pool):
        self.data, self.out, self.pool = data, out, pool
        self.configs, self.stages, self.probs, self.sizes = {}, {}, {}, {}
        self.runs, self.folds, self.histories, self.comparisons = [], [], [], []
        self.manifest = []

    def register(self, config, stage):
        for name, existing in self.configs.items():
            if existing == config:
                return name
        name = f"M{len(self.configs) + 1:02d}"
        self.configs[name] = config
        self.stages[name] = stage
        _, _, state = self.data.full(config)
        self.sizes[name] = export_bytes(config, state)
        return name

    def run(self, stage, ids, seeds):
        tasks = [(i, self.configs[i], seed) for i in dict.fromkeys(ids) for seed in seeds
                 if (i, seed) not in self.probs]
        self.manifest.append({"stage": stage, "runs": [{"id": i, "seed": s, **c} for i, c, s in tasks]})
        save_json(self.out / "stage_manifest.json", self.manifest)
        for i, seed, probs, folds, history, seconds in self.pool.imap_unordered(train_run, tasks):
            self.probs[i, seed] = probs
            common = {"id": i, "seed": seed}
            self.folds.extend({**common, **r} for r in folds)
            self.histories.extend({**common, **r} for r in history)
            c = self.configs[i]
            scores = metrics(self.data.y, probs)
            self.runs.append({**common, **c, "stage": self.stages[i], "drop_fields": " ".join(c["drop_fields"]),
                              "model_preprocessing_bytes": self.sizes[i], "elapsed_seconds": seconds, **scores})
            print(f"{stage} {i} seed={seed} OOF={scores['accuracy']:.4f}", flush=True)

    def rank(self, stage, ids, seeds, k):
        candidates = [{"id": i, "probs": [self.probs[i, s] for s in seeds], "bytes": self.sizes[i]} for i in ids]
        choices, comparisons = select(candidates, self.data.y, self.data.train.id, k=k)
        self.comparisons.extend({"stage": stage, **r} for r in comparisons)
        return choices

    def search(self):
        base = []
        for h, l2, lr in itertools.product((16, 32, 64), (.0001, .001, .01, .1), (.01, .05)):
            base.append(self.register(dict(width=h,l2=l2,lr=lr,cap=100,view="mlp",
                                           representation="all",drop_fields=[]), "grid"))
        self.run("grid", base, [42])
        top = self.rank("base_top_two", base, [42], 2)
        added = []
        for i in top:
            for rep, cap, view in (("structured",100,"mlp"), ("song",100,"mlp"), ("all",50,"mlp"),
                                   ("all",200,"mlp"), ("all",100,"tfidf")):
                added.append(self.register({**self.configs[i], "representation": rep, "cap": cap,
                                            "view": view}, "features"))
        self.run("features", added, [42])
        parent, = self.rank("ablation_parent", list(self.configs), [42], 1)
        drops = [self.register({**self.configs[parent], "drop_fields":[field]}, "ablation")
                 for field in ("price", "song")]
        self.run("ablation", drops, [42])
        finalists = self.rank("seed42_top_two", list(self.configs), [42], 2)
        self.run("seed_stability", finalists, [7, 2026])
        winner, = self.rank("family_lock", finalists, [42, 7, 2026], 1)
        return winner, finalists, parent

    def save_logs(self):
        for name, rows, sort in (("cv_results.csv", self.runs, ["id","seed"]),
                                 ("folds.csv", self.folds, ["id","seed","fold"]),
                                 ("training_history.csv", self.histories, ["id","seed","fold","epoch"])):
            pd.DataFrame(rows).sort_values(sort).to_csv(self.out / name, index=False)
        pd.DataFrame(self.comparisons).to_csv(self.out / "selection_comparisons.csv", index=False)
        pieces = []
        for (i, seed), p in sorted(self.probs.items()):
            records = probabilities(self.data.train, p)
            records.insert(0, "pipeline", i)
            records.insert(1, "seed", seed)
            pieces.append(records)
        pd.concat(pieces).to_csv(self.out / "oof_predictions.csv", index=False)


def probabilities(meta, p):
    result = meta.copy().reset_index(drop=True)
    result["prediction"] = np.array(CLASSES)[p.argmax(axis=1)]
    result[list(CLASSES)] = p
    return result


def evaluate_finalist(experiment, winner, finalists, parent, grad):
    data, out = experiment.data, experiment.out
    c = experiment.configs[winner]
    epochs = [r["best_epoch"] for r in experiment.folds if r["id"] == winner and r["seed"] == 42]
    duration = int(np.median(epochs))
    lock = {"id": winner, "config": c, "seed": 42, "epochs": duration, "finalists": finalists,
            "ablation_parent": parent, "n_train": len(data.train), "class_order": list(CLASSES)}
    save_json(out / "family_lock.json", lock)
    X, y, state = data.full(c)
    weights, _ = fit(X, y, width=c["width"], l2=c["l2"], lr=c["lr"], seed=42, epochs=duration)
    train_p = predict_proba(X, weights)
    probabilities(data.train, train_p).to_csv(out / "train_predictions.csv", index=False)
    bundle = out / "predictor"
    bundle.mkdir(exist_ok=True)
    for file in PRED_FILES:
        shutil.copyfile(ROOT / file, bundle / file)
    np.savez(bundle / "mlp_model.npz", **weights)
    deploy = prediction_config(c, state)
    save_json(bundle / "mlp_config.json", deploy)
    save_json(bundle / "mlp_preprocessor.json", state)
    actual_size = sum((bundle / f).stat().st_size for f in ("mlp_config.json","mlp_model.npz","mlp_preprocessor.json"))
    assert actual_size == experiment.sizes[winner]
    Xv, yv, meta, raw = data.validation(c, state)
    p = predict_proba(Xv, weights)
    pv = probabilities(meta, p)
    clean = clean_rows(raw)
    fields = [field for field in ("food", "song", "feeling")
              if any(name.startswith(field + "__") for name in deploy["features"])]
    pv["n_text_tokens"] = [sum(len(clean.at[j,f+"_tokens"]) for f in fields) for j in clean.index]
    pv["n_known_tokens"] = [sum(t in state["vocabularies"][f] for f in fields
                                for t in clean.at[j,f+"_tokens"]) for j in clean.index]
    pv["n_missing_fields"] = (clean[[f+"_status" for f in HEADERS]] == "missing").sum(axis=1)
    pv["fully_blank"] = raw.apply(lambda s: s.str.strip().eq("")).all(axis=1)
    pv["price_status"] = clean["price_status"]
    pv.to_csv(out / "validation_predictions.csv", index=False)
    summary = json.loads((data.path / "run_summary.json").read_text())
    save_json(out / "mlp_config.json", {
        **lock, "features": deploy["features"], "train_metrics": metrics(y, train_p), "validation": metrics(yv,p),
        "validation_accuracy_ci": ci_accuracy(yv,p,meta.id), "validation_rows": len(yv),
        "training_data_sha256": checksum(data.path / "train_cleaned.csv"),
        "source_sha256": summary["source_sha256"], "cleaner_version": summary["cleaner_version"],
        "source_file_hashes": {f: checksum(bundle / f) for f in PRED_FILES},
        "predictor_checksums": {f.name: checksum(f) for f in sorted(bundle.iterdir()) if f.is_file()},
        "model_preprocessing_bytes": actual_size, "gradient_check": grad,
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
        "batch_size":32, "max_epochs":500, "patience":30, "min_delta":1e-4,
        "fold_seed":311, "inner_seed":2718, "bootstrap_seed":311, "bootstrap_resamples":2000})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=ROOT.parent / "processed_v0")
    parser.add_argument("--out", type=Path, default=ROOT / "reproduction")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    grad = gradient_check()
    data = Data(args.processed)
    save_json(args.out / "inner_groups.json", data.inner_groups)
    save_json(args.out / "failures.json", [])
    try:
        with multiprocessing.get_context("spawn").Pool(args.workers, initializer=init_worker,
                                                        initargs=(args.processed,)) as pool:
            experiment = Experiment(data, args.out, pool)
            winner, finalists, parent = experiment.search()
        experiment.save_logs()
        evaluate_finalist(experiment, winner, finalists, parent, grad)
    except Exception as exc:
        save_json(args.out / "failures.json", [{"error":repr(exc)}])
        raise


if __name__ == "__main__":
    main()
