"""Random Forest features and NumPy inference for rows from the shared V0 semantic cleaner."""
import io
import json
from pathlib import Path

import numpy as np

TEXT = ("food", "song", "feeling")
NUMERIC = ("ease", "strategy", "injury", "individual")
MULTI = ("location", "season", "music", "colour")
FIELDS = NUMERIC + ("price",) + MULTI + TEXT
PRICE_OK = {"single", "range", "explicit_zero", "upper_bound", "number_word"}
HERE = Path(__file__).resolve().parent


def make_schema(pre, vocab, mode, omit):
    """Freeze everything inference needs. `mode` is all, song or structured; `omit` drops a whole field."""
    words = {q: list(vocab[q]) if mode == "all" or (mode == "song" and q == "song") else [] for q in TEXT}
    schema = {"classes": pre["class_order"], "omit": omit,
              "medians": {q: pre["numeric"][q]["median"] for q in NUMERIC + ("price",)},
              "categories": {q: pre["categories"][q] for q in MULTI},
              "statuses": {q: pre["status_alphabets"][q][1:] for q in MULTI + TEXT},
              "vocab": words}
    schema["names"] = feature_names(schema)
    return schema


def _slug(option):
    return "".join(c if c.isalnum() else "_" for c in option)


def _columns(schema):
    """Ordered (name, field) pairs. The order matches the shared `rf` matrices."""
    cols = [(q + suffix, q) for q in NUMERIC for suffix in ("_value", "_unavailable")]
    cols += [("price_" + n, "price") for n in ("log1p", "unavailable", "range", "upper_bound", "foreign",
                                               "currency_unspecified", "zero")]
    for q in MULTI:
        cols += [(f"{q}_option_{_slug(o)}", q) for o in schema["categories"][q]]
        if q != "colour":
            cols.append((q + "_unseen", q))
        cols += [(f"{q}_status_{s}", q) for s in schema["statuses"][q]]
    cols.append(("music_conflict", "music"))
    for q in TEXT:
        cols += [(f"{q}__{w}", q) for w in schema["vocab"][q]]
        cols += [(f"{q}_status_{s}", q) for s in schema["statuses"][q]]
    return [c for c in cols if c[1] != schema["omit"]]


def feature_names(schema):
    return [name for name, _ in _columns(schema)]


def feature_fields(schema):
    return [field for _, field in _columns(schema)]


def transform_cleaned(rows, schema):
    """Build the feature matrix. Only saved medians and vocabularies are used; nothing is fit here."""
    index = {name: j for j, name in enumerate(schema["names"])}
    x = np.zeros((len(rows), len(index)))

    def put(i, name, value):
        if name in index:
            x[i, index[name]] = value

    for i, r in enumerate(rows):
        for q in NUMERIC:
            ok = r[q + "_status"] == "observed"
            put(i, q + "_value", float(r[q + "_value"]) if ok else schema["medians"][q])
            put(i, q + "_unavailable", not ok)
        status = r["price_status"]
        ok = status in PRICE_OK
        amount = float(r["price_value"]) if ok else 0.0
        put(i, "price_log1p", np.log1p(amount) if ok else schema["medians"]["price"])
        put(i, "price_unavailable", not ok)
        put(i, "price_range", status == "range")
        put(i, "price_upper_bound", status == "upper_bound")
        put(i, "price_foreign", status == "foreign")
        put(i, "price_currency_unspecified", r["price_currency_unspecified"] == "True")
        put(i, "price_zero", ok and amount == 0)
        for q in MULTI:
            status = r[q + "_status"]
            known = schema["categories"][q]
            items = set(json.loads(r[q + "_options"])) if status == "observed" else set()
            for o in items.intersection(known):
                put(i, f"{q}_option_{_slug(o)}", 1)
            put(i, q + "_unseen", bool(items.difference(known)))
            put(i, f"{q}_status_{status}", 1)
        put(i, "music_conflict", r["music_conflict"] == "True")
        for q in TEXT:
            status = r[q + "_status"]
            put(i, f"{q}_status_{status}", 1)
            if status == "observed" and schema["vocab"][q]:
                for w in set(json.loads(r[q + "_tokens"])):
                    put(i, f"{q}__{w}", 1)
    return x


def pack(trees):
    """Concatenate per-tree (feature, threshold, left, right, counts) arrays into one compact forest.

    The training library compares float32 inputs with float64 midpoints. Rounding each
    threshold down to float32 keeps every such comparison unchanged, so the export is exact.
    """
    feature, threshold, left, right, counts = (np.concatenate(part) for part in zip(*trees))
    low = threshold.astype(np.float32)
    low = np.where(low > threshold, np.nextafter(low, np.float32(-np.inf)), low).astype(np.float32)
    leaf = feature < 0
    sizes = [len(t[0]) for t in trees]
    assert max(sizes) < 2 ** 15 and feature.max() < 2 ** 15 and counts.max() < 2 ** 16
    assert np.array_equal(counts, np.round(counts)) and counts.sum(1).min() > 0
    return {"offset": np.concatenate([[0], np.cumsum(sizes)]).astype(np.int32),
            "feature": np.where(leaf, -1, feature).astype(np.int16),
            "threshold": np.where(leaf, 0, low).astype(np.float32),
            "left": np.where(leaf, 0, left).astype(np.int16),
            "right": np.where(leaf, 0, right).astype(np.int16),
            "counts": counts.astype(np.uint16)}


def forest_proba(forest, x):
    """Average the leaf class distributions of every tree. Returns (rows, classes)."""
    x = np.asarray(x, dtype=np.float32)
    start = forest["offset"][:-1].astype(np.int64)[:, None]
    node = np.repeat(start, len(x), axis=1)
    rows = np.broadcast_to(np.arange(len(x)), node.shape)
    while True:
        feature = forest["feature"][node]
        split = feature >= 0
        if not split.any():
            break
        at, r = node[split], rows[split]
        go_left = x[r, feature[split]] <= forest["threshold"][at]
        local = np.where(go_left, forest["left"][at], forest["right"][at])
        node[split] = np.broadcast_to(start, node.shape)[split] + local
    counts = forest["counts"][node].astype(float)
    return (counts / counts.sum(axis=2, keepdims=True)).mean(axis=0)


def export_bytes(forest):
    buf = io.BytesIO()
    np.savez(buf, **forest)
    return buf.getvalue()


def load_model(directory=HERE):
    directory = Path(directory)
    cfg = json.loads((directory / "rf_config.json").read_text())
    with np.load(directory / "rf_model.npz", allow_pickle=False) as archive:
        return cfg["schema"], dict(archive)


def predict_proba(rows, directory=HERE):
    """Return probabilities in the exported class order for semantic-cleaned row dicts."""
    schema, forest = load_model(directory)
    return forest_proba(forest, transform_cleaned(rows, schema))
