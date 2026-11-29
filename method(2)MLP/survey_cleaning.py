"""Deterministic CSC311 survey cleaning. No fitting, target or respondent ID is needed."""
import csv
import math
import re
import unicodedata

import numpy as np
import pandas as pd


CLASSES = ("Baseball", "Basketball", "Soccer")
HEADERS = {
    "ease": "How easy do you think it would be for someone with no prior experience to start playing this sport recreationally? Rate it on a scale from 0 to 10, where 0 means extremely difficult and 10 means extremely easy.",
    "strategy": "Success in this sport depends heavily on strategy and planning.",
    "injury": "Players must be comfortable with a high risk of injury.",
    "individual": "Individual brilliance can outweigh teamwork in this sport.",
    "location": "Where might you play this sport?",
    "season": "During which seasons would you be most likely to play this sport recreationally in Toronto?",
    "music": "What types of music do you most associate with this sport?",
    "food": "What foods and drinks do you associate with watching this sport in the place or culture you know best?",
    "colour": "What colour do you associate with this sport?",
    "song": "Which song do you associate with this sport?",
    "feeling": "How do you feel when you watch this sport?",
    "price": "How much would you be willing to pay for a decent seat at a professional competition of this sport?",
}
OPTIONS = {
    "location": ("indoor facility", "outdoor public space", "school or university facility",
                 "community recreation facility", "private sports facility", "at home or nearby", "others"),
    "season": ("winter", "spring", "summer", "fall"),
    "music": ("pop", "rock", "hip-hop or rap", "electronic or dance", "latin", "country",
              "folk or traditional", "classical or jazz", "no particular type", "other"),
}
COLOURS = ("black", "white", "blue", "green", "red", "yellow", "orange", "purple", "brown",
           "maroon", "gold", "gray", "beige", "navy", "burgundy", "tan", "cream", "wood")
COLOUR_ALIASES = {colour: colour for colour in COLOURS}
COLOUR_ALIASES.update({"grey": "gray", "golden": "gold", "blues": "blue", "yellowish": "yellow",
                       "绿色": "green", "绿色的": "green"})
COLOUR_PATTERN = re.compile(r"\b(?:" + "|".join(map(re.escape, COLOUR_ALIASES)) + r")\b")
LIKERT = {"strongly disagree": 1, "disagree": 2, "neutral": 3, "agree": 4, "strongly agree": 5}
TEXT_FIELDS = ("food", "song", "feeling")
LIKERT_FIELDS = ("strategy", "injury", "individual")

MISSING_MARKERS = {
    "", "-", "n/a", "na", "n.a", "none available", "not available", "unknown", "unsure",
    "not sure", "dont know", "don't know", "i dont know", "i don't know", "i do not know",
    "no idea", "i have no idea", "sorry i don't know", "really no idea", "i don't no",
    "prefer not to answer", "prefer not to say", "n/a, since i know nothing about it at all",
}
SPREADSHEET_ERRORS = {"#n/a", "#value!", "#ref!", "#div/0!", "#name?", "#num!", "#null!"}
FOOD_NONE = {"none", "nothing", "none in particular", "nothing specific", "no"}
EXPLICIT_NONE = {
    "food": FOOD_NONE,
    "colour": FOOD_NONE | {"no particular color", "no particular colour"},
    "song": FOOD_NONE | {
        "no particular song", "no particular song comes to mind", "no song in particular",
        "i do not associate a song with this sport", "none i do not know of any",
        "no perticular song", "no choice",
    },
    "feeling": {"none", "nothing", "no sense"},
}
PLACEHOLDERS = ("[this sport]", "[a competition]", "[a team in this sport]",
                "[a competition in this sport]", "[a league in this sport]",
                "[an organization in this sport]", "[team name]", "[another sport]")
REDACTIONS = re.compile("|".join(map(re.escape, PLACEHOLDERS)))
WORDS = re.compile(r"[^\s']+(?:'[^\s']+)*")
APOSTROPHES = str.maketrans({"‘": "'", "’": "'"})


def _validate_headers(columns):
    columns = list(columns)
    missing = [field for field, header in HEADERS.items() if header not in columns]
    duplicates = [field for field, header in HEADERS.items() if columns.count(header) > 1]
    if missing or duplicates:
        raise ValueError(f"Survey schema mismatch. Missing questions: {missing}. "
                         f"Duplicate questions: {duplicates}. See HEADERS for the exact wording.")


def read_raw(path):
    """Read all columns as strings, preserving literal NA/None markers and input order."""
    with open(path, encoding="utf-8-sig", newline="") as source:
        # Check duplicates before pandas can suffix colliding column names.
        _validate_headers(next(csv.reader(source), []))
        source.seek(0)
        return pd.read_csv(source, dtype=str, keep_default_na=False, na_filter=False,
                           skip_blank_lines=False, index_col=False)


def normalize(value):
    """Normalize for comparisons, retaining punctuation until the field's parser runs."""
    if pd.isna(value):
        return ""
    text = unicodedata.normalize("NFKC", str(value)).translate(APOSTROPHES)
    return " ".join(text.split()).casefold()


def base_status(text):
    """Common whole-response markers. Input must have passed through normalize."""
    if text in SPREADSHEET_ERRORS:
        return "invalid"
    return "missing" if text.rstrip(".!?") in MISSING_MARKERS else "observed"


def _tokens(text):
    text = REDACTIONS.sub(" ", text)
    # isalpha tests Unicode letters; digits, underscores and other punctuation delimit words.
    letters = "".join(c if c.isalpha() or c == "'" else " " for c in text)
    return tuple(WORDS.findall(letters))


def _rating(field, text):
    if field in LIKERT_FIELDS:
        return LIKERT.get(text, np.nan)
    try:
        value = float(text)
    except ValueError:
        return np.nan
    return value if math.isfinite(value) and 0 <= value <= 10 else np.nan


def _clean_field(field, raw):
    """Return the semantic status and the content used when that status is observed."""
    text = normalize(raw)
    status = base_status(text)
    is_rating = field == "ease" or field in LIKERT_FIELDS
    if status != "observed":
        return status, np.nan if is_rating else ()
    if is_rating:
        value = _rating(field, text)
        return ("observed" if math.isfinite(value) else "invalid"), value
    if field in OPTIONS:
        # Keep unrecognised complete options so the fitted encoder can flag them.
        parts = (part.strip() for part in text.split(","))
        values = tuple(dict.fromkeys(part for part in parts if part))
        return ("observed" if values else "invalid"), values
    if text.rstrip(".!?") in EXPLICIT_NONE[field]:
        return "explicit_none", ()
    if field == "colour":
        selected = {COLOUR_ALIASES[match.group()] for match in COLOUR_PATTERN.finditer(text)}
        return ("observed" if selected else "other"), tuple(c for c in COLOURS if c in selected)
    return "observed", _tokens(text)


def clean_rows(raw):
    """Return row-aligned semantic columns for the 12 questions, without fitted values."""
    from price import parse_price

    _validate_headers(raw.columns)
    cleaned = {}
    for field, header in HEADERS.items():
        if field == "price":
            prices = [parse_price(value) for value in raw[header]]
            cleaned["price_value"] = np.asarray([p["price_value"] for p in prices], dtype=float)
            cleaned["price_status"] = [p["price_status"] for p in prices]
            cleaned["price_currency_unspecified"] = np.asarray(
                [p["price_currency_unspecified"] for p in prices], dtype=bool)
            continue
        pairs = [_clean_field(field, value) for value in raw[header]]
        cleaned[field + "_status"] = [status for status, _ in pairs]
        values = [value for _, value in pairs]
        if field == "ease" or field in LIKERT_FIELDS:
            cleaned[field + "_value"] = np.asarray(values, dtype=float)
        elif field in TEXT_FIELDS:
            cleaned[field + "_tokens"] = values
        else:
            cleaned[field + "_options"] = values
        if field == "music":
            cleaned["music_conflict"] = np.asarray(
                ["no particular type" in options and len(options) > 1 for options in values],
                dtype=bool,
            )
    return pd.DataFrame(cleaned, index=raw.index)
