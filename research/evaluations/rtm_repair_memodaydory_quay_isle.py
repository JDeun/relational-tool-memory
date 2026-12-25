"""Exact paired tool-composition sensitivity from public QUAY totals only."""

import json
import sys
from collections import Counter
from itertools import combinations_with_replacement
from math import factorial, prod
from pathlib import Path

PAIRS = [
    ("internal", arm) for arm in ("direct", "linear", "late", "joint", "folded")
] + [("certain", "linear")]


def distribution(xs):
    n = len(xs)
    if not n:
        raise ValueError("empty tool set")
    dp = Counter({0: 1})
    for _ in xs:
        new = Counter()
        for total, count in dp.items():
            for x in xs:
                new[total + x] += count
        dp = new
    other = Counter()
    for ids in combinations_with_replacement(range(n), n):
        mult = factorial(n) // prod(factorial(k) for k in Counter(ids).values())
        other[sum(xs[i] for i in ids)] += mult
    if dp != other or sum(dp.values()) != n**n:
        raise ArithmeticError("inconsistent tool distributions")
    return dp


def summarize(xs):
    counts = distribution(xs)
    size = sum(counts.values())

    def quantile(numerator):
        cum = 0
        for x, m in sorted(counts.items()):
            cum += m
            if cum * 40 >= numerator * size:
                return x
        raise ArithmeticError

    return {
        "observed": sum(xs),
        "low": quantile(1),
        "high": quantile(39),
        "positive": sum(m for x, m in counts.items() if x > 0),
        "zero": counts[0],
        "negative": sum(m for x, m in counts.items() if x < 0),
        "draws": size,
    }


def analyze(data):
    tools = {str(i) for i in range(8, 16)}
    out = {}
    for seed, d in data["seeds"].items():
        out[seed] = {}
        for name, key in [("answers", "scores"), ("checks", "choices")]:
            result = out[seed][name] = {}
            for left, right in PAIRS:
                a, b = (d[key][arm]["byTool"] for arm in (left, right))
                if set(a) != tools or set(b) != tools:
                    raise ValueError("unexpected tools")
                xs = [
                    a[k]["correct"] - b[k]["correct"]
                    if key == "scores"
                    else a[k] - b[k]
                    for k in sorted(tools)
                ]
                result[left + "-" + right] = summarize(xs)
    return out


if __name__ == "__main__":
    if distribution([1, -1]) != {-2: 1, 0: 2, 2: 1} or summarize([0] * 3)["zero"] != 27:
        raise ArithmeticError("failed small examples")
    print(
        json.dumps(
            analyze(json.loads(Path(sys.argv[1]).read_text())), indent=2, sort_keys=True
        )
    )
