"""Three lexical scorers using only the visible candidates for one question."""

import math
import re
import unicodedata
from collections import Counter


def _tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", text)
    return re.findall(r"[^\W_]+", text.casefold())


def _grams(tokens: list[str]) -> Counter[str]:
    counts = Counter()
    for token in tokens:
        padded = " " + token + " "
        counts.update(padded[i : i + 3] for i in range(len(token)))
    return counts


def _cosine(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(count * b[key] for key, count in a.items())
    norm2 = sum(x * x for x in a.values()) * sum(x * x for x in b.values())
    return dot / math.sqrt(norm2)


def rank(query: str, candidates: list[tuple[str, str, str]]) -> dict[str, list[float]]:
    """Score (name, description, arguments) in input order, retaining ties."""
    scores = {"bm25": [], "field": [], "char": []}
    n = len(candidates)
    if not n:
        return scores

    fields = [
        (_tokens(name), _tokens(desc), _tokens(args)) for name, desc, args in candidates
    ]
    documents = [name + desc + args for name, desc, args in fields]
    average = sum(map(len, documents)) / n
    df = Counter(term for doc in documents for term in set(doc))
    words = _tokens(query)
    grams = _grams(words)
    idf = {t: math.log1p((n - df[t] + 0.5) / (df[t] + 0.5)) for t in sorted(set(words))}
    for doc, (name, desc, args) in zip(documents, fields, strict=True):
        tf = Counter(doc)
        relative_length = len(doc) / average if average else 0.0
        k = 1.2 * (0.25 + 0.75 * relative_length)
        scores["bm25"].append(
            math.fsum(i * 2.2 * tf[t] / (tf[t] + k) for t, i in idf.items())
        )
        scores["field"].append(
            math.fsum(
                i * (2 * (t in name) + (t in desc) + (t in args))
                for t, i in idf.items()
            )
        )
        scores["char"].append(_cosine(grams, _grams(doc)))
    return scores
