"""CROCUS. Refit each source profile using only observations from its design."""

import json
import sys
from pathlib import Path

import rtm_repair_memodaydory_magnolia as m


def add(a, b):
    return tuple(x + y for x, y in zip(a, b, strict=True))


def direct(hist):
    x, y, z, w = hist
    a = (3 * m.empirical(add(x, y))[0] - m.empirical(add(z, w))[0]) / 2
    b = (3 * m.empirical(add(x, z))[1] - m.empirical(add(y, w))[1]) / 2
    u, v, p, q = [m.empirical(h)[2] for h in hist]
    return m.project((a, b, (9 * u - 3 * v - 3 * p + q) / 4))


def combine(initial, extra, lengths):
    if len(extra) != sum(lengths):
        raise ValueError("inconsistent second-stage budget")
    start = 0
    merged = []
    for old, n in zip(initial, lengths, strict=True):
        merged.append(add(old, m.histogram(extra[start : start + n])))
        start += n
    return tuple(merged)


def lengths(design, arm):
    if design == "adaptive":
        return [192 * int(a == arm) for a in range(4)]
    return {"same": [96, 0, 0, 96], "cross": [0, 96, 96, 0], "uniform": [48] * 4}[
        design
    ]


def refit(records, second):
    pilot = [m.pilot(s) for s in records]
    results = {"pilot": [m.mixture(h) for h in pilot]}
    for design, rows in second["extra"].items():
        out = []
        for h, obs, arm in zip(pilot, rows, second["selected"], strict=True):
            hist = combine(h, obs, lengths(design, arm))
            fit = m.mixture(hist)
            if all(map(sum, hist)):
                fit["direct"] = direct(hist)
            out.append(fit)
        results[design] = out
    return results


if __name__ == "__main__":
    g, l = [json.loads(Path(x).read_text()) for x in sys.argv[1:]]
    print(
        json.dumps(
            refit(g["observed"], l),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )
