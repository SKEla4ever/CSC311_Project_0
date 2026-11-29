"""Mixed Naive Bayes for rows produced by the shared V0 semantic cleaner."""
import io
import json
from pathlib import Path

import numpy as np

TEXT = ("food", "song", "feeling")
LIKERT = ("strategy", "injury", "individual")
PRICE_OK = {"single", "range", "explicit_zero", "upper_bound", "number_word"}
HERE = Path(__file__).resolve().parent


def make_schema(pre, vocab, mode, omit):
    fields = {}
    for q, alphabet in pre["status_alphabets"].items():
        if q == omit:
            continue
        spec = {"statuses": alphabet, "eligible": [i for i, status in enumerate(alphabet)
                if status in (PRICE_OK if q == "price" else {"observed"})]}
        if q in ("ease", "price"):
            spec.update(kind="gaussian", names=["price_log1p" if q == "price" else "ease_value"])
        elif q in LIKERT:
            spec.update(kind="categorical", names=[q + "_value"])
        elif q in TEXT:
            words = vocab[q] if mode == "all" or (mode == "song" and q == "song") else []
            spec.update(kind="bernoulli", options=words, names=[q + "__" + w for w in words])
        else:
            cols = [n for n in pre["feature_names"]["nb"] if n.startswith(q + "_option_")]
            if q != "colour":
                cols.append(q + "_unseen")
            spec.update(kind="bernoulli", options=pre["categories"][q], names=cols)
        fields[q] = spec
    return {"classes": pre["class_order"], "fields": fields}


def transform_cleaned(rows, schema):
    """Produce status codes and content blocks. No statistics are fit here."""
    blocks = {}
    for q, spec in schema["fields"].items():
        status = np.array([spec["statuses"].index(r[q + "_status"]) for r in rows], dtype=int)
        x = np.zeros((len(rows), len(spec["names"])))
        for i in np.flatnonzero(np.isin(status, spec["eligible"])):
            r = rows[i]
            if spec["kind"] != "bernoulli":
                v = float(r[q + "_value"])
                x[i, 0] = np.log1p(v) if q == "price" else v
            elif spec["names"]:
                items = set(json.loads(r[q + ("_tokens" if q in TEXT else "_options")]))
                opts = spec["options"]
                x[i, :len(opts)] = [item in items for item in opts]
                if len(spec["names"]) > len(opts):
                    x[i, -1] = bool(items.difference(opts))
        blocks[q] = status, x
    return blocks


def fit(schema, blocks, y, alpha, floor):
    counts = np.bincount(y, minlength=len(schema["classes"]))
    if alpha <= 0 or floor <= 0 or np.any(counts == 0):
        raise ValueError("Positive smoothing, floor, and training support per class are required")
    params = {"log_prior": np.log(counts / len(y))}
    for q, spec in schema["fields"].items():
        status, x = blocks[q]
        ok = np.isin(status, spec["eligible"])
        pooled = x[ok, 0] if spec["kind"] == "gaussian" else None
        status_logs, content = [], []
        for k, n in enumerate(counts):
            mask = y == k
            freq = np.bincount(status[mask], minlength=len(spec["statuses"]))
            status_logs.append(np.log((freq + alpha) / (n + alpha * len(freq))))
            values = x[mask & ok]
            if spec["kind"] == "bernoulli":
                p = (values.sum(axis=0) + alpha) / (len(values) + 2 * alpha)
                content.append(np.stack([np.log1p(-p), np.log(p)]))
            elif spec["kind"] == "categorical":
                freq = np.bincount(values[:, 0].astype(int), minlength=6)[1:]
                content.append(np.log((freq + alpha) / (len(values) + 5 * alpha)))
            elif len(pooled) and pooled.var() > 0:
                v = values[:, 0] if len(values) >= 2 else pooled
                content.append([v.mean(), max(v.var(), floor * max(pooled.var(), 1e-8))])
        params[q + "_status"] = np.array(status_logs)
        params[q + "_content"] = np.array(content)
    return params


def contributions(schema, params, blocks):
    """One (rows, classes) log-likelihood array per field, including its status."""
    pieces = {}
    for q, spec in schema["fields"].items():
        status, x = blocks[q]
        score = params[q + "_status"][:, status].T.copy()
        ok = np.isin(status, spec["eligible"])
        v = x[ok]
        c = params[q + "_content"]
        if spec["kind"] == "bernoulli":
            score[ok] += c[:, 0].sum(axis=1) + v @ (c[:, 1] - c[:, 0]).T
        elif spec["kind"] == "categorical":
            score[ok] += c[:, v[:, 0].astype(int) - 1].T
        elif c.size:
            mean, var = c.T
            score[ok] -= 0.5 * (np.log(2 * np.pi * var) + (v - mean) ** 2 / var)
        pieces[q] = score
    return pieces


def posterior(schema, params, blocks):
    scores = sum(contributions(schema, params, blocks).values(), params["log_prior"])
    exp = np.exp(scores - scores.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def export_bytes(params):
    buf = io.BytesIO()
    np.savez(buf, **params)
    return buf.getvalue()


def load_model(directory=HERE):
    directory = Path(directory)
    cfg = json.loads((directory / "nb_config.json").read_text())
    with np.load(directory / "nb_model.npz", allow_pickle=False) as archive:
        return cfg["schema"], dict(archive)


def predict_proba(rows, directory=HERE):
    """Return probabilities in the exported class order for semantic-cleaned row dicts."""
    schema, params = load_model(directory)
    return posterior(schema, params, transform_cleaned(rows, schema))
