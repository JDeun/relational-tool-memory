"""Three deterministic, training-free scores for choosing the next tool.

Inputs contain only the question, an earlier tool, its visible observation,
and the offered schemas. Higher scores are better. Ties are left to the caller.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter

_TOKEN = re.compile(r"[^\W_]+")
_GENERIC = frozenset(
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
        "get",
        "gets",
        "given",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "return",
        "returns",
        "retrieve",
        "retrieves",
        "search",
        "find",
        "finds",
        "that",
        "the",
        "this",
        "to",
        "tool",
        "function",
        "using",
        "with",
        "value",
        "input",
        "output",
        "specified",
        "provided",
        "based",
    ]
)
_RETURN = re.compile(r"\b(?:returns?|outputs?|provides?|retrieves?)\b")
_MONTH = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
_DAY = r"\d{1,2}(?:st|nd|rd|th)?"
_DATE = re.compile(
    rf"(?:\d{{4}}[-/.]\d{{1,2}}[-/.]\d{{1,2}}(?:[ t]\d{{1,2}}:\d{{2}}.*)?"
    rf"|\d{{1,2}}[-/.]\d{{1,2}}[-/.]\d{{4}}"
    rf"|{_MONTH}\.? +{_DAY},? +\d{{4}}|{_DAY} +{_MONTH}\.? +\d{{4}})"
)
_INTEGER = re.compile(r"[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)")
_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?")


def _fold(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold().strip()


def _terms(text: str) -> list[str]:
    return [word for word in _TOKEN.findall(_fold(text)) if word not in _GENERIC]


def _cosine(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / math.sqrt(len(a) * len(b))


def _view(text: str) -> tuple[set[str], set[str]]:
    tokens = _terms(text)
    grams = {word[i : i + 3] for word in tokens for i in range(len(word) - 2)}
    return set(tokens), grams


def _similarity(left, right) -> float:
    """Average binary cosine across word sets and within-word trigram sets."""
    return 0.5 * (_cosine(left[0], right[0]) + _cosine(left[1], right[1]))


def _fields(tool: dict) -> list[tuple[str, dict, bool]]:
    schema = tool.get("parameters") or {}
    required = set(schema.get("required") or ())
    properties = schema.get("properties") or {}
    return [
        (name, spec, name in required)
        for name, spec in properties.items()
        if isinstance(spec, dict)
    ]


def _document(tool: dict) -> Counter:
    text = [tool.get("description") or ""]
    for name, spec, _ in _fields(tool):
        text.extend([name, spec.get("description") or "", spec.get("format") or ""])
        typ = spec.get("type", "")
        text.append(typ if isinstance(typ, str) else " ".join(typ or []))
    return Counter(_terms(" ".join(text)))


def _bm25(
    question: str, description: str, observed: str, options: list[dict]
) -> list[float]:
    """Candidate-local BM25. A word can vote once per query field."""
    docs = [_document(opt) for opt in options]
    n = len(docs)
    lengths = [sum(doc.values()) for doc in docs]
    mean = sum(lengths) / n if n else 0.0
    if not mean:
        return [0.0] * n
    query = Counter()
    for text, weight in ((question, 1.0), (description, 0.55), (observed, 0.75)):
        for token in set(_terms(text)):
            query[token] += weight
    frequency = Counter(word for doc in docs for word in doc)
    weights = {
        word: value * math.log1p((n - frequency[word] + 0.5) / (frequency[word] + 0.5))
        for word, value in query.items()
        if frequency[word]
    }
    k1, b = 1.2, 0.75
    result = []
    for doc, length in zip(docs, lengths, strict=True):
        offset = k1 * (1 - b + b * length / mean)
        result.append(
            math.fsum(
                weights[word] * tf * (k1 + 1.0) / (tf + offset)
                for word, tf in doc.items()
                if word in weights
            )
        )
    return result


def _kind(value: str) -> str:
    text = _fold(value)
    if not text:
        return ""
    if _DATE.fullmatch(text):
        return "date"
    if _INTEGER.fullmatch(text):
        return "integer"
    if _NUMBER.fullmatch(text):
        return "number"
    if text in {"true", "false"}:
        return "boolean"
    return "string"


def _compatibility(kind: str, spec: dict, label: set[str]) -> float:
    if not kind:
        return 0.0
    raw = spec.get("type")
    types = {raw} if isinstance(raw, str) else set(raw or ())
    types = {_fold(t) for t in types} - {"null"}
    if not types:
        return 0.0
    if "array" in types:
        # The visible value is a scalar. A singleton collection needs wrapping.
        items = spec.get("items")
        wrapped = (
            0.6 * _compatibility(kind, items, label) if isinstance(items, dict) else 0.0
        )
    else:
        wrapped = 0.0
    if kind in types or (kind == "integer" and "number" in types):
        return 1.0
    if "string" in types:
        if kind == "date":
            fmt = _fold(spec.get("format") or "")
            return 1.0 if fmt in {"date", "date-time"} or "date" in label else 0.5
        return max(wrapped, 0.35)
    return wrapped


def _meaning(producer: dict) -> str:
    description = _fold(producer.get("description") or "")
    # Prefer the stated output clause to the producer's input conditions.
    part = _RETURN.split(description)[-1]
    part = re.split(
        r"[.;\n]|\b(?:given|based on|using|for a|from a)\b", part, maxsplit=1
    )[0]
    return (producer.get("name") or "") + " " + (part.strip() or description)


def _best_input(tool: dict, source, observation, kind: str) -> float:
    best = 0.0
    for name, spec, required in _fields(tool):
        field = _view(name + " " + (spec.get("description") or ""))
        fit = (
            0.45 * _similarity(source, field)
            + 0.30 * _compatibility(kind, spec, field[0])
            + 0.15 * _similarity(observation, field)
            + 0.10 * _similarity(source, _view(name))
        )
        best = max(best, fit * (1.0 if required else 0.6))
    return best


def rank(
    question: str, producer: dict, observed: str, options: list[dict]
) -> dict[str, list[float]]:
    """Return scores in the supplied order. No choice is made for tied rows."""
    question_view = _view(question)
    names = [
        _similarity(question_view, _view(opt.get("name") or "")) for opt in options
    ]
    lexical = _bm25(question, producer.get("description") or "", observed, options)
    peak = max(lexical, default=0.0)
    source = _view(_meaning(producer))
    observation = _view(observed)
    kind = _kind(observed)
    schema = [
        0.40 * (lex / peak if peak else 0.0)
        + 0.60 * _best_input(tool, source, observation, kind)
        for lex, tool in zip(lexical, options, strict=True)
    ]
    return {"name": names, "lexical": lexical, "schema": schema}
