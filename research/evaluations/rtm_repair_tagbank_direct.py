"""Frozen, string-only readers of the relationship between two visible literals.

Rows of history are grouped by (group, language), four per block. Only
the supplied signed receipts assign those four observations to prototypes.
"""

import re
from collections import Counter
from difflib import SequenceMatcher
from math import fsum, sqrt
from os.path import commonprefix
from unicodedata import category

import numpy as np

NAMES = ("character", "edits", "order", "ngrams", "consensus")


def _unit(features):
    scale = sqrt(fsum(value * value for value in features.values()))
    if not scale:
        return {}
    return {key: value / scale for key, value in features.items() if value}


def _combine(*channels):
    """Give nonempty channels equal energy, including on very long strings."""
    return _unit(
        {
            (i, key): value
            for i, channel in enumerate(channels)
            for key, value in _unit(channel).items()
        }
    )


def _overlap(x, y):
    return sum((Counter(x) & Counter(y)).values())


def _prefix(x, y):
    return len(commonprefix([x, y]))


def _character(x, y):
    # R7069. Dividing every count by the same total cancels in unit scaling.
    values = (
        len(x),
        len(y),
        _overlap(x, y),
        _prefix(x, y),
        _prefix(x[::-1], y[::-1]),
        sum(c.isdigit() for c in x),
        sum(c.isdigit() for c in y),
    )
    return _unit(dict(enumerate(values)))


def _edits(x, y, operations):
    """Represent the edit path without using any literal token as a rule."""
    path, positions, sizes, kinds = Counter(), Counter(), Counter(), Counter()
    previous = None
    for tag, i, j, a, b in operations:
        path[tag] += 1
        path[previous, tag] += 1
        previous = tag
        for side, text, start, end in ((0, x, i, j), (1, y, a, b)):
            width = max(len(text), 1)
            positions[tag, side, start == 0, end == len(text)] += 1
            positions[tag, side, "bin", (2 * (start + end)) // width] += 1
            sizes[tag, side, "relative"] += (end - start) / width
            sizes[tag, side, "run", min(4, end - start)] += 1
            for c in text[start:end]:
                kinds[tag, side, category(c)] += 1
    return _combine(path, positions, sizes, kinds)


def _pieces(x, n):
    return Counter(x[i : i + n] for i in range(len(x) - n + 1))


def _ratio(x, y):
    return SequenceMatcher(None, x, y, autojunk=False).ratio()


def _order_view(x, y):
    """Compare arrangement and preservation regardless of character identity."""
    n, m = len(x), len(y)
    longest = max(n, m, 1)
    common = _overlap(x, y)
    adjacent = sum((_pieces(x, 2) & _pieces(y, 2)).values())
    aligned = sum(a == b for a, b in zip(x, y, strict=False))
    from_end = sum(a == b for a, b in zip(x[::-1], y[::-1], strict=False))
    up = tuple(sorted(y))
    features = (
        n / longest,
        m / longest,
        (m - n) / longest,
        common / max(1, n),
        common / max(1, m),
        len(set(x) & set(y)) / max(1, len(set(x) | set(y))),
        _prefix(x, y) / longest,
        _prefix(x[::-1], y[::-1]) / longest,
        aligned / longest,
        from_end / longest,
        adjacent / max(1, longest - 1),
        _ratio(x, y),
        _ratio(x[::-1], y),
        _ratio(up, y),
        _ratio(up[::-1], y),
        len(set(x)) / max(1, n),
        len(set(y)) / max(1, m),
        float(x == y),
        float(x[::-1] == y),
        float(n == m == common),
        float(up == y),
        float(up[::-1] == y),
    )
    return dict(enumerate(features))


def _order(x, y):
    def words(text):
        return tuple(re.findall(r"\w+|[^\w\s]", text))

    return _combine(_order_view(tuple(x), tuple(y)), _order_view(words(x), words(y)))


def _grams(x, y, operations):
    """Track n-grams added, lost, copied in aligned spans, or retained elsewhere."""
    channels = []
    for a, b in (
        (tuple(x), tuple(y)),
        (tuple(map(category, x)), tuple(map(category, y))),
    ):
        for n in (1, 2, 3):
            left, right = _pieces(a, n), _pieces(b, n)
            copied = Counter()
            for tag, i, j, _, _ in operations:
                if tag == "equal":
                    copied.update(_pieces(a[i:j], n))
            groups = (right - left, left - right, copied, (left & right) - copied)
            channels.append(
                {
                    (k, gram): sqrt(count)
                    for k, bucket in enumerate(groups)
                    for gram, count in bucket.items()
                }
            )
    return _combine(*channels)


def _features(x, y):
    operations = SequenceMatcher(None, x, y, autojunk=False).get_opcodes()
    return (
        _character(x, y),
        _edits(x, y, operations),
        _order(x, y),
        _grams(x, y, operations),
    )


def _prototype(rows):
    result = Counter()
    for row in rows:
        result.update(row)
    return {key: value / len(rows) for key, value in result.items()}


def _compare(positive, negative):
    """Clipped squared-distance difference over squared center separation."""
    a, b = _prototype(positive), _prototype(negative)
    diff = {k: a.get(k, 0.0) - b.get(k, 0.0) for k in a.keys() | b.keys()}
    den = fsum(d * d for d in diff.values())
    sums = {k: a.get(k, 0.0) + b.get(k, 0.0) for k in diff}

    def project(query):
        if den <= 4e-24:
            return 0.0
        value = fsum((2 * query.get(k, 0.0) - sums[k]) * d for k, d in diff.items())
        return min(1.0, max(-1.0, value / den))

    return project


def scores(historyExample, example, route, receipt):
    """Return K by 128 signed scores. Zero receipts remove support observations."""
    past, requests, route, signs = map(
        np.asarray, (historyExample, example, route, receipt)
    )
    if (
        past.shape != (64, 2)
        or requests.shape != (128, 2)
        or route.shape != (128, 2)
        or route.dtype.kind not in "iu"
        or (route < 0).any()
        or (route >= [8, 2]).any()
        or signs.shape != (64,)
        or not np.isin(signs, [-1, 0, 1]).all()
    ):
        raise ValueError(
            "Expected paired strings, group and language routes, and signed receipts"
        )

    def features(pair):
        if not all(isinstance(v, str) for v in pair):
            raise ValueError("Expected visible strings")
        return _features(*pair)

    readers = {}
    for slot in range(16):
        start = 4 * slot
        labels = signs[start : start + 4]
        pos, neg = (np.flatnonzero(labels == s) for s in (1, -1))
        if len(pos) != len(neg) or len(pos) not in (1, 2):
            raise ValueError("Expected one or two examples for each polarity")
        first = [features(past[start + i]) for i in pos]
        second = [features(past[start + i]) for i in neg]
        readers[slot] = [
            _compare(a, b)
            for a, b in zip(
                zip(*first, strict=True), zip(*second, strict=True), strict=True
            )
        ]

    result = np.empty((len(NAMES), 128))
    for i, (pair, (g, lang)) in enumerate(zip(requests, route, strict=True)):
        result[:-1, i] = [
            f(x)
            for f, x in zip(
                readers[2 * int(g) + int(lang)], features(pair), strict=True
            )
        ]
    result[-1] = np.where(abs(result[:-1]) <= 1e-12, 0, np.sign(result[:-1])).mean(0)
    return result
