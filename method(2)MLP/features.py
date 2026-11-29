"""Fold-fitted survey representations for CSC311 Project Part 2.

Fit on deterministic clean_rows output and pass respondent IDs in the same order.
IDs are used only to count distinct respondents supporting a word. The returned
dictionary can be written as JSON and reused for individual or batched inference.
"""

from collections import Counter, defaultdict
from numbers import Integral

import numpy as np
import pandas as pd

from survey_cleaning import CLASSES, COLOURS, HEADERS, OPTIONS
from price import PRICE_STATUSES


RATINGS = ("ease", "strategy", "injury", "individual")
MULTI = ("location", "season", "music")
TEXT = ("food", "song", "feeling")
NUMERIC = (*RATINGS, "price")
FALLBACKS = {"ease": 5.0, "strategy": 3.0, "injury": 3.0, "individual": 3.0, "price": 0.0}
VIEWS = ("rf", "mlp", "tfidf", "nb")
ORDINARY = ("observed", "missing", "invalid")
TEXT_STATES = (*ORDINARY, "explicit_none")
STATUS_ALPHABETS = {
    **dict.fromkeys((*RATINGS, *MULTI), ORDINARY),
    **dict.fromkeys(TEXT, TEXT_STATES),
    "colour": (*TEXT_STATES, "other"),
    "price": PRICE_STATUSES,
}


def _numeric_values(clean, field):
    values = clean[field + "_value"].to_numpy(dtype=float, na_value=np.nan)
    if field == "price":
        return np.log1p(values)
    return values


def _fit_numeric(clean, field):
    values = _numeric_values(clean, field)
    observed = values[np.isfinite(values)]
    fallback = len(observed) == 0
    median = FALLBACKS[field] if fallback else float(np.median(observed))
    filled = np.where(np.isfinite(values), values, median)
    if filled.min() == filled.max():
        mean, scale = float(filled[0]), 1.0
    else:
        mean, scale = float(filled.mean()), float(filled.std(ddof=0))
    return {"median": median, "mean": mean, "scale": scale, "fallback": fallback}


def _fit_words(clean, groups, field, cap, min_groups):
    observed_count = 0
    doc_frequency = Counter()
    supporters = defaultdict(set)
    for status, tokens, group in zip(clean[field + "_status"], clean[field + "_tokens"], groups):
        if status == "observed":
            observed_count += 1
            words = set(tokens)
            doc_frequency.update(words)
            for word in words:
                supporters[word].add(group)
    eligible = [word for word in doc_frequency if len(supporters[word]) >= min_groups]
    vocab = sorted(eligible, key=lambda word: (-doc_frequency[word], word))[:cap]
    df = [doc_frequency[word] for word in vocab]
    idf = (np.log((1 + observed_count) / (1 + np.asarray(df))) + 1).tolist()
    support = {"observed_documents": observed_count, "document_frequency": df,
               "respondent_frequency": [len(supporters[word]) for word in vocab]}
    return vocab, idf, support


def fit_preprocessor(clean, respondent_ids, *, vocab_cap=100, min_respondents=3):
    """Estimate statistics and freeze columns from the supplied fitting partition."""
    if clean.empty:
        raise ValueError("At least one fitting row is required.")
    if isinstance(respondent_ids, pd.Series) and not respondent_ids.index.equals(clean.index):
        raise ValueError("The respondent ID Series must have the same index and order as clean.")
    groups = np.asarray(respondent_ids)
    if groups.shape != (len(clean),) or pd.isna(groups).any():
        raise ValueError("Supply one nonmissing respondent ID for each fitting row.")
    for name, value in (("vocab_cap", vocab_cap), ("min_respondents", min_respondents)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")

    state = {
        "version": 1,
        "headers": dict(HEADERS),
        "class_order": list(CLASSES),
        "n_fit_rows": len(clean),
        "n_fit_respondents": len(set(groups)),
        "vocab_cap": int(vocab_cap),
        "min_respondents": int(min_respondents),
        "status_alphabets": {f: list(values) for f, values in STATUS_ALPHABETS.items()},
        "numeric": {field: _fit_numeric(clean, field) for field in NUMERIC},
        "categories": {"colour": list(COLOURS)},
        "vocabularies": {}, "idf": {}, "word_support": {},
    }
    for field in MULTI:
        observed = clean.loc[clean[field + "_status"].eq("observed"), field + "_options"]
        seen = {option for options in observed for option in options}
        state["categories"][field] = sorted(seen.intersection(OPTIONS[field]))
    for field in TEXT:
        vocab, idf, support = _fit_words(clean, groups, field, vocab_cap, min_respondents)
        state["vocabularies"][field] = vocab
        state["idf"][field] = idf
        state["word_support"][field] = support

    # Build the schema through exactly the same code path as inference.
    empty = clean.iloc[:0]
    state["feature_names"] = {view: list(_view(empty, state, view)) for view in VIEWS}
    return state


def _word_matrix(clean, state, field, view):
    vocab = state["vocabularies"][field]
    indices = {word: i for i, word in enumerate(vocab)}
    matrix = np.zeros((len(clean), len(vocab)))
    for row, (tokens, status) in enumerate(zip(clean[field + "_tokens"], clean[field + "_status"])):
        if status == "observed":
            for token, count in Counter(tokens).items():
                if token in indices:
                    matrix[row, indices[token]] = count if view == "tfidf" else 1
        elif view == "nb":
            matrix[row] = np.nan
    if view == "tfidf":
        matrix *= state["idf"][field]
        norm = np.linalg.norm(matrix, axis=1, keepdims=True)
        np.divide(matrix, norm, out=matrix, where=norm > 0)
    return {field + "__" + word: matrix[:, i] for i, word in enumerate(vocab)}


def _option_columns(clean, state, field, nb):
    choices = state["categories"][field]
    chosen = [set(options) for options in clean[field + "_options"]]
    observed = clean[field + "_status"].eq("observed").to_numpy()
    output = {}
    for option in choices:
        name = option.replace("-", "_").replace(" ", "_")
        output[field + "_option_" + name] = np.array([option in row for row in chosen], dtype=float)
    if field in MULTI:
        known = set(choices)
        output[field + "_unseen"] = np.array([bool(row - known) for row in chosen], dtype=float)
    if nb:
        for bits in output.values():
            bits[~observed] = np.nan
    return output


def _status_columns(clean, state, field, nb):
    status = clean[field + "_status"]
    alphabet = state["status_alphabets"][field]
    if nb:
        codes = pd.Categorical(status, categories=alphabet).codes
        if (codes < 0).any():
            raise ValueError(f"Unknown status for {field}. Expected one of {alphabet}.")
        return {field + "_status_code": codes}
    if field in RATINGS:
        return {field + "_unavailable": status.ne("observed").astype(int)}
    return {field + "_status_" + s: status.eq(s).astype(int) for s in alphabet if s != "observed"}


def _view(clean, state, view):
    nb = view == "nb"
    features = {}
    for field in NUMERIC:
        values = _numeric_values(clean, field)
        available = np.isfinite(values)
        if not nb:
            stats = state["numeric"][field]
            values = np.where(available, values, stats["median"])
            if view in ("mlp", "tfidf"):
                values = (values - stats["mean"]) / stats["scale"]
        name = "price_log1p" if field == "price" else field + "_value"
        features[name] = values
        if field != "price" or nb:
            features.update(_status_columns(clean, state, field, nb))
        else:
            status = clean["price_status"]
            features["price_unavailable"] = (~available).astype(int)
            for s in ("range", "upper_bound", "foreign"):
                features["price_" + s] = status.eq(s).astype(int)
            features["price_currency_unspecified"] = clean["price_currency_unspecified"].astype(int)
            features["price_zero"] = clean["price_value"].eq(0).astype(int)

    for field in (*MULTI, "colour"):
        features.update(_option_columns(clean, state, field, nb))
        features.update(_status_columns(clean, state, field, nb))
    if not nb:
        features["music_conflict"] = clean["music_conflict"].astype(int)

    for field in TEXT:
        features.update(_word_matrix(clean, state, field, view))
        features.update(_status_columns(clean, state, field, nb))
    return pd.DataFrame(features, index=clean.index)


def feature_columns(state, view, *, representation="all", drop_fields=()):
    """Select complete fields or lexical blocks for matched proposal ablations."""
    if view not in VIEWS:
        raise ValueError(f"view must be one of {VIEWS}.")
    if representation not in ("all", "song", "structured", "text_only"):
        raise ValueError("representation must be all, song, structured or text_only.")
    if isinstance(drop_fields, str):
        drop_fields = (drop_fields,)
    dropped = set(drop_fields)
    if dropped - set(HEADERS):
        raise ValueError(f"Unknown field(s) in drop_fields: {dropped - set(HEADERS)}")
    columns = []
    for name in state["feature_names"][view]:
        field = name.partition("_")[0]
        if field in dropped or (representation == "text_only" and field not in TEXT):
            continue
        if "__" in name and representation in ("structured", "song"):
            if representation == "structured" or field != "song":
                continue
        columns.append(name)
    return columns


def transform(clean, state, view="rf", *, representation="all", drop_fields=()):
    """Transform clean_rows output using frozen state. No labels or IDs are needed.

    rf uses medians and binary indicators. mlp standardizes the five imputed
    numeric columns. tfidf also replaces each lexical block with normalized
    count × IDF. nb exposes status codes and NaN for ineligible content; an
    observed all-out-of-vocabulary response has a genuine all-zero word block.
    In nb, each Likert field contains integer levels 1–5 when observed, and
    price_log1p is present only when a spending amount was parsed.
    """
    columns = feature_columns(state, view, representation=representation, drop_fields=drop_fields)
    return _view(clean, state, view).loc[:, columns]
