"""R3345–3352. Exact rational exclusion of continuous four-cell attenuations."""

import hashlib
import json
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results"
SOURCE = ROOT / "rtm-autoresearch-3344-frontier.json"
LOCK = "8a5dd7ed890f829e7dc21d154b185f2df15f106123e3d84b7dd2abe30ae8a770"
EPS = F(1, 10**12)
DEPTH = 48
CAP = 200000


def terms(panel):
    stats = panel["coefficients"]

    def get(name):
        b, a = stats[name]
        return tuple((F(v), F(u)) for v, u in zip(b, a, strict=True))

    score = [get(k) for k in stats if k.endswith("/all")]
    guards = [get(k) for k in sorted(stats) if not k.endswith("/all")]
    assert len(score) == 8 and len(guards) == 40
    mean = tuple(
        tuple(sum(t) / 8 for t in zip(*pairs, strict=True))
        for pairs in zip(*score, strict=True)
    )
    assert all(a >= 0 for row in [mean, *guards] for b, a in row)
    return mean, guards


@lru_cache(maxsize=131072)
def upper(b, a, lo, hi):
    if b <= 2 * a * lo:
        return lo * (b - a * lo)
    if b >= 2 * a * hi:
        return hi * (b - a * hi)
    return b * b / (4 * a)


def bound(row, box):
    return sum(upper(b, a, *span) for (b, a), span in zip(row, box, strict=True))


def prove(panel, target, limit, depth_limit=DEPTH):
    mean, guards = terms(panel)
    # Try guards that are hardest at full reliance first.
    guards.sort(key=lambda row: sum(b - a for b, a in row))
    code = []
    stack = [(((F(0), F(1)),) * len(mean), 0)]
    deepest = 0
    while stack:
        box, depth = stack.pop()
        deepest = max(depth, deepest)
        if bound(mean, box) + EPS < target:
            code.append("T")
            continue
        count = 0
        for row in guards:
            if bound(row, box) < -EPS:
                count += 1
                if count > limit:
                    break
        if count > limit:
            code.append("G")
            continue
        if depth >= depth_limit or len(code) + len(stack) + 3 > CAP:
            code.append("U")
            continue
        code.append("S")
        j = depth % len(mean)
        left, right = box[j]
        mid = (left + right) / 2
        for span in ((mid, right), (left, mid)):
            stack.append((box[:j] + (span,) + box[j + 1 :], depth + 1))
    assert len(code) <= CAP and len(code) == 2 * code.count("S") + 1
    return {
        "excluded": "U" not in code,
        "depth": deepest,
        "nodes": len(code),
        "byMean": code.count("T"),
        "byLoss": code.count("G"),
        "unresolved": code.count("U"),
        "tree": "".join(code),
    }


def run():
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == LOCK
    raw = json.loads(SOURCE.read_text())
    target = F(raw["target"])
    assert raw["limit"] == 4
    return {
        "run": 3352,
        "source": LOCK,
        "tolerance": str(EPS),
        "limit": 4,
        "target": str(target),
        "proofs": {
            name: prove(panel, target, 4) for name, panel in raw["models"].items()
        },
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True, allow_nan=False))
