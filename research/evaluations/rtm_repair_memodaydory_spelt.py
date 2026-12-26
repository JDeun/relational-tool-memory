"""SPELT. Estimate three retention probabilities using only report pairs."""

import json
import sys
from fractions import Fraction as Q
from pathlib import Path

SIZES = (32, 128, 512)


def moment(observations, n):
    if n <= 0 or len(observations) < n or set(observations[:n]) - set("0123"):
        raise ValueError("invalid or missing pairs")
    return Q(4 * sum(1 if x in "03" else -1 for x in observations[:n]), n)


def bound(r):
    return min(Q(1), max(Q(0), r))


def estimate(readings, n):
    if n % 2 or len(readings) != 3:
        raise ValueError("even budget for each of three attributes required")
    fresh = [moment(x["fresh"], n) for x in readings]
    passive = [moment(x["passive"], n) for x in readings]
    diff = [moment(x["passive"], n // 2) - moment(x["swap"], n // 2) for x in readings]
    raw = {
        "fresh": fresh,
        "passive": passive,
        "difference": diff,
        "pooled": [sum(fresh) / 3] * 3,
    }
    return {k: [bound(x) for x in r] for k, r in raw.items()}


def extract(data):
    groups = data["observations"]
    if (
        data["order"] != ["--", "-+", "+-", "++"]
        or len(groups) != 7
        or any(len(g) != 16 for g in groups)
    ):
        raise ValueError("incomplete population design")
    return {n: [[estimate(v, n) for v in g] for g in groups] for n in SIZES}


if __name__ == "__main__":
    print(
        json.dumps(
            extract(json.loads(Path(sys.argv[1]).read_text())),
            sort_keys=True,
            default=str,
            separators=(",", ":"),
        )
    )
