"""Conservative willingness-to-pay rules for the CSC311 survey (proposal V0)."""

import math
import re
import unicodedata

from survey_cleaning import base_status, normalize


PRICE_STATUSES = (
    "single", "range", "explicit_zero", "upper_bound", "number_word",
    "ambiguous", "missing", "multiple", "reversed", "wrong_scale", "foreign", "invalid",
)

_ZERO = {
    "none", "nothing", "zero", "free", "unwilling", "not willing", "no willing",
    "none i do not watch sports", "none i dont watch sports",
    "zero. i have no interest in team sport",
    "zero. i have no any interest in team sport like [this sport]",
    "i would not pay to watch in person", "i would not pay for a [this sport] game",
    "i would not pay to watch this sport",
    "i wouldnt pay for this sport as i don't enjoy it",
}
_WORD_AMOUNTS = {"thirty dollars": 30.0, "twenty five dollars": 25.0,
                 "forty five dollars": 45.0}
_FOREIGN = re.compile(
    r"(?<![a-z])(?:usd|eur|gbp|inr|rmb|cny|hkd|jpy|aud|nzd|sgd|chf|krw|"
    r"mxn|brl|zar|aed|twd|thb|sek|nok|dkk|pln|idr|php|myr|vnd|rub|"
    r"yen|yuan|renminbi|pesos?|euros?|pounds?|rupees?|francs?|roubles?|rubles?|"
    r"(?:us|u\.s\.|american|australian|hong kong|singapore|new zealand|taiwan)\s*dollars?"
    r")(?![a-z])|(?<![a-z])(?:(?:us|hk|nz|sg)\s*|au?)\$|\d\s*won\b|\bkorean won\b"
)
_CAD = re.compile(r"(?<![a-z])(?:cad|cdn|canadian(?:\s+dollars?)?)(?![a-z])|(?<![a-z])(?:ca|c)\$")
_DOLLAR = re.compile(r"\$|(?<![a-z])(?:dollars?|bucks?)(?![a-z])")
_NUMBER = re.compile(
    r"(?:\d{1,3}(?:,\d{3})+(?!\d)|\d{1,3}(?: \d{3})+(?!\d)|\d+)"
    r"(?:\.\d+)?(?:\s*k(?![a-z]))?|\.\d+(?:\s*k(?![a-z]))?"
)
_RANGE = re.compile(r"\s*(?:[-–—]|to|through)\s*")
_UPPER = re.compile(r"(?:<=|=<|≤|(?<![<>])<)|\b(?:at most|no more than|not more than|"
                    r"up to|less than|or less|under|below|max(?:imum)?(?: of)?|at the most)\b|"
                    r"\b(?:would(?:n'?t| not)|won't) (?:pay|spend) more than\b")
_LOWER = re.compile(r"(?:>=|=>|≥|>)|\b(?:at least|more than|above|over|minimum|"
                    r"or (?:more|higher)|and (?:up|above))\b|\d\s*\+")
_WRONG_SCALE = re.compile(r"\b(?:scale|rated?|ratings?)\b|\d\s*(?:/|out of)\s*(?:5|10|100)\b")
_UNSUPPORTED = re.compile(
    r"\b(?:dozen|percent|cents?|pennies|"
    r"points?|tokens?|hours?|minutes?|kilograms?|kg|nan|inf(?:inity)?)\b|[∞%]|"
    r"\d\s*(?:m(?:illion)?|b(?:illion)?|bn|hrs?|pts?|kg|cents?)(?![a-z])|"
    r"\d(?:\.\d+)?[eE][+-]?\d|\d\s*(?:/|per\s+)(?:months?|hours?|years?|days?)\b"
)
_REFUSAL = re.compile(r"\b(?:would not|wouldn'?t|won't|will not|unwilling to|"
                      r"not willing to|refuse to|do not want to|don'?t want to|rather not) (?:pay|spend)\b")
_QUALIFICATION = re.compile(
    r"\b(?:if|unless|except|but|maybe|perhaps|probably|only|might|instead|however|"
    r"much|more|less|over|under|anything above|full price|that much|as much)\b"
)
_AMOUNT_CONTEXT = re.compile(
    r"\b(?:pay|spend|willing to offer|(?:about|around|roughly|approximately|maybe))\s*$"
)


# A number followed by an unrelated noun can count tickets, distance, time, etc.
# The allowed continuations describe a spend, an approximation or its context.
_MONEY_CONTINUATION = re.compile(
    r"^\s*(?:$|[.,!?):;]|at most\b|max(?:imum)?\b|(?:or|and) (?:less|more|under|below|higher|up)\b|"
    r"(?:for|because|depending|per ticket|per seat|if|when|to watch|to see|but|in total)\b)"
)
_WORD_ALTERNATIVE = re.compile(
    r"\bor\s+(?:free|nothing|zero)\b|\b(?:free|nothing|zero)\s+(?:or|otherwise)\b|"
    r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"[a-z]+teen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)"
    r"\s*(?:dollars?|bucks?|cad)\b"
)


def _result(status, amount=None, *, canadian=False):
    # Only an accepted numeric proxy can carry the unspecified-currency flag.
    return {"price_value": amount, "price_status": status,
            "price_currency_unspecified": amount is not None and not canadian}


def _number(match):
    digits = match.group().replace(",", "").replace(" ", "")
    if digits.endswith("k"):
        return float(digits[:-1]) * 1000
    return float(digits)


def parse_price(raw):
    """Return one numeric proxy (if available), its parse status and currency flag."""
    text = normalize(raw)
    status = base_status(text)
    if status != "observed":
        return _result(status)
    if _FOREIGN.search(text) or any(unicodedata.category(c) == "Sc" and c != "$" for c in text):
        return _result("foreign")
    if _WRONG_SCALE.search(text):
        return _result("wrong_scale")
    if _UNSUPPORTED.search(text):
        return _result("invalid")

    canadian = bool(_CAD.search(text))
    marked = canadian or bool(_DOLLAR.search(text))
    # Remove only known currency annotations. Leave signs, comparison marks,
    # thousands separators, and all candidate endpoints for the next checks.
    body = _DOLLAR.sub("  ", _CAD.sub("  ", text)).strip()
    matches = list(_NUMBER.finditer(body))
    if not matches:
        words = text.rstrip(".!?").strip()
        if words in _WORD_AMOUNTS:
            return _result("number_word", _WORD_AMOUNTS[words])
        if words in _ZERO:
            return _result("explicit_zero", 0.0)
        if _REFUSAL.search(words) and not _QUALIFICATION.search(words):
            # A finite set of simple, unqualified object/infinitive phrases.
            if re.fullmatch(r"i (?:would not|wouldn'?t) pay(?: anything| at all| "
                            r"(?:to watch|to attend|for a ticket)(?: (?:this sport|a game|in person))?)?", words):
                return _result("explicit_zero", 0.0)
        return _result("ambiguous")

    if re.search(r"\b(?:hundreds?|thousands?|millions?|billions?)\b", body):
        return _result("invalid")
    values = [_number(match) for match in matches]
    first, last = matches[0], matches[-1]
    before = body[:first.start()]
    after = body[last.end():]
    if (not all(math.isfinite(value) for value in values) or "−" in body
            or re.search(r"[-–—]\s*$", before)
            or re.search(r"(?:\bto|[-–—])\s*[-–—]\s*\d", body)):
        return _result("invalid")

    if len(values) >= 2:
        joiner = body[first.end():last.start()].strip()
        between = before.rstrip().endswith("between") and joiner == "and"
        if len(values) != 2 or not (between or _RANGE.fullmatch(joiner)):
            return _result("multiple")

    if _WORD_ALTERNATIVE.search(text):
        return _result("multiple")
    if (before and before[-1].isalnum()) or (after and after[0].isalnum()):
        return _result("invalid")
    upper = bool(_UPPER.search(body))
    if _LOWER.search(_UPPER.sub("", body)):
        return _result("ambiguous")
    if _REFUSAL.search(_UPPER.sub("", body)):
        return _result("ambiguous")
    priced_ticket = marked and re.match(r"^\s*(?:(?:a|each|per)\s+)?(?:ticket|seat)\b", after)
    if not priced_ticket and not _MONEY_CONTINUATION.match(after):
        return _result("ambiguous")

    if len(values) == 2:
        if upper:
            return _result("ambiguous")
        if values[0] > values[1]:
            return _result("reversed")
        return _result("range", values[0] / 2 + values[1] / 2, canadian=canadian)
    if upper:
        return _result("upper_bound", values[0], canadian=canadian)

    # In arbitrary prose require a currency marker or an explicit spending cue.
    if not marked and before.strip() and not _AMOUNT_CONTEXT.search(before):
        return _result("ambiguous")
    return _result("single", values[0], canadian=canadian)
