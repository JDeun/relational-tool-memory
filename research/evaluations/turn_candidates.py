"""Extractive candidate pool for the public side of a turn.

Coordinates always count preceding system words before current user words,
even though candidate order prefers current evidence. No frame labels or
future turns are needed to construct the pool or its feature matrix.
"""

import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from turn_data import Public, clean

_WORD = re.compile(r"\w+(?:[.’'/:\-]\w+)*")
_SKIP = {"", "dontcare"}
_STOP = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "user",
        "wants",
        "with",
    ]
)
_DAYS = frozenset(
    [
        "today",
        "tonight",
        "tomorrow",
        "yesterday",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
    ]
)
_TIMES = frozenset(
    ["am", "pm", "morning", "afternoon", "evening", "noon", "midnight", "night"]
)
_COUNTS = frozenset(
    [
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "dozen",
    ]
)
_POSITIVE = {"yes", "true"}
_NEGATIVE = {"no", "false"}
_DATE = re.compile(r"\d{1,4}[-/]\d{1,2}(?:[-/]\d{1,4})?")
_TIME = re.compile(r"(?:\d{1,2}:\d{2}(?:[ap]m)?|\d{1,2}[ap]m)")

FEATURES = (
    "user",
    "system",
    "schema",
    "categorical",
    "legal_option",
    "user_mention",
    "system_mention",
    "length",
    "single",
    "left",
    "right",
    "starts",
    "ends",
    "initial_cap",
    "all_caps",
    "number",
    "digit",
    "date",
    "time",
    "count",
    "boolean",
    "date_match",
    "time_match",
    "count_match",
    "boolean_match",
    "affirmed",
    "denied",
    "user_overlap",
    "system_overlap",
    "span_overlap",
    "before_overlap",
    "after_overlap",
    "from",
    "to",
    "at",
    "in",
    "correction",
    "origin_match",
    "destination_match",
)
D = len(FEATURES)


@dataclass(frozen=True)
class Choice:
    value: str
    source: str
    lo: int
    hi: int


def words(text: str) -> list[tuple[int, int]]:
    return [m.span() for m in _WORD.finditer(text)]


@dataclass
class _Message:
    tokens: tuple[str, ...]
    spans: dict[tuple[int, int], str]
    phrases: tuple[tuple[str, int, int], ...]
    mentions: set[str]


@lru_cache(maxsize=64)
def _message(text):
    bounds = words(text)
    tokens = tuple(clean(text[a:b]) for a, b in bounds)
    spans = {
        (i, j + 1): text[left : bounds[j][1]]
        for i, (left, _) in enumerate(bounds)
        for j in range(i, min(i + 5, len(bounds)))
    }
    phrases = tuple(
        (value, i, j)
        for (i, j), raw in spans.items()
        if (value := clean(raw)) not in _SKIP
    )
    return _Message(tokens, spans, phrases, {v for v, _, _ in phrases})


def _window(d, u):
    # Stop at this USER turn even when the passed dialogue is complete.
    previous = ""
    for role, text in d.turns:
        if role == "USER":
            if u == 0:
                return _message(previous), _message(text)
            u -= 1
        previous = text if role == "SYSTEM" else ""
    raise IndexError("user turn out of range")


def _options(field):
    if field.categorical:
        return [v for x in field.options if (v := clean(x)) not in _SKIP]
    return []


def slate(d: Public, u: int, f: int) -> list[Choice]:
    """Current user, preceding system, then declared categorical options."""
    system, user = _window(d, u)
    choices = []
    for msg, role, shift in ((user, "user", len(system.tokens)), (system, "system", 0)):
        choices.extend(Choice(v, role, i + shift, j + shift) for v, i, j in msg.phrases)
    choices.extend(Choice(v, "schema", 0, 0) for v in _options(d.fields[f]))
    return choices


@lru_cache(maxsize=2048)
def _kinds(value):
    terms = value.split()
    return (
        not _DAYS.isdisjoint(terms) or bool(_DATE.fullmatch(value)),
        not _TIMES.isdisjoint(terms) or bool(_TIME.fullmatch(value)),
        value.isdigit() or value in _COUNTS,
        value in _POSITIVE or value in _NEGATIVE,
    )


def features(d: Public, u: int, f: int, choices: list[Choice]) -> np.ndarray:
    """One row per supplied candidate. Only schema and visible text are used."""
    system, user = _window(d, u)
    field = d.fields[f]
    legal = set(_options(field))
    terms = set(
        re.findall(
            r"\w+", clean(field.name.replace("_", " ") + " " + field.description)
        )
    )
    keys = terms - _STOP
    denominator = max(1, len(keys))

    def overlap(tokens):
        return len(keys.intersection(tokens)) / denominator

    context = (overlap(user.tokens), overlap(system.tokens))
    date_field = bool(terms & {"date", "day", "dates", "days"})
    time_field = bool(terms & {"time", "hour", "hours", "clock"})
    count_field = bool(
        terms & {"number", "many", "size", "quantity", "count", "people"}
    )
    bool_field = bool(terms & {"whether", "boolean"}) or bool(
        legal & (_POSITIVE | _NEGATIVE)
    )
    origin_field = bool(
        terms & {"origin", "from", "departure", "depart", "start", "pickup"}
    )
    dest_field = bool(
        terms & {"destination", "to", "arrival", "arrive", "end", "dropoff"}
    )
    yes = not _POSITIVE.isdisjoint(user.tokens)
    no = not _NEGATIVE.isdisjoint(user.tokens)
    output = np.empty((len(choices), D), dtype=np.float32)
    for idx, c in enumerate(choices):
        value = c.value
        schema = c.source == "schema"
        if schema:
            phrase = value
            body = value.split()
            before = after = ()
            position = (0.0, 0.0, False, False)
        else:
            msg, shift = (
                (user, len(system.tokens)) if c.source == "user" else (system, 0)
            )
            i, j = c.lo - shift, c.hi - shift
            phrase = msg.spans[i, j]
            body = msg.tokens[i:j]
            before = msg.tokens[max(0, i - 3) : i]
            after = msg.tokens[j : j + 3]
            n = len(msg.tokens)
            position = (i / n, j / n, i == 0, j == n)
        last = before[-1] if before else ""
        date, time, count, boolean = _kinds(value)
        from_word = last == "from"
        to_word = last == "to"
        output[idx] = (
            c.source == "user",
            c.source == "system",
            schema,
            field.categorical,
            value in legal,
            value in user.mentions,
            value in system.mentions,
            len(body) / 5,
            len(body) == 1,
            *position,
            not schema and phrase[0].isupper(),
            not schema and phrase.isupper(),
            value.isdigit(),
            any(t.isdigit() for t in value),
            date,
            time,
            count,
            boolean,
            date and date_field,
            time and time_field,
            count and count_field,
            boolean and bool_field,
            yes and value in _POSITIVE,
            no and value in _NEGATIVE,
            *context,
            overlap(body),
            overlap(before),
            overlap(after),
            from_word,
            to_word,
            last == "at",
            last == "in",
            any(x in ("instead", "actually", "change", "rather") for x in before),
            from_word and origin_field,
            to_word and dest_field,
        )
    return output
