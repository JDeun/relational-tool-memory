"""FELUCCA. Exact upper envelope of deterministic one-probe policies."""

import json
from collections import Counter
from fractions import Fraction as F
from itertools import product

import rtm_repair_memodaydory_sundial as s


def policies(kind):
    """Ordered policy -> net intercept and slope in 128 * FUTURE_DEN units."""
    answers = range(4 if kind == "joint" else 2)
    lines = {}
    for action in ("stop", "Z", "E"):
        paths = [()] if action == "stop" else [((action, b),) for b in (0, 1)]
        for choices in product(answers, repeat=len(paths)):
            values = [0, 0, 0]
            for path, answer in zip(paths, choices, strict=True):
                for i, row in enumerate(s.future(path)):
                    values[i] += s.stop(row, kind, answer, len(path))[3]
            lo, mid, hi = values
            if lo + hi != 2 * mid:
                raise ArithmeticError("non-affine policy value")
            labels = [format(a, "02b") if kind == "joint" else str(a) for a in choices]
            lines[action + " " + "/".join(labels)] = (mid, hi - mid)
    return lines


def winners(lines, t):
    scores = {
        name: a * t.denominator + b * t.numerator for name, (a, b) in lines.items()
    }
    best = max(scores.values())
    return [name for name, value in scores.items() if value == best]


def envelope(lines):
    """Clip each policy to where it beats or ties every competitor."""
    intervals = []
    for name, (a, b) in lines.items():
        lo, hi = F(-1), F(1)
        for c, d in lines.values():
            if b > d:
                lo = max(lo, F(c - a, b - d))
            elif b < d:
                hi = min(hi, F(c - a, b - d))
            elif a < c:
                break
            if lo > hi:
                break
        else:
            left = winners(lines, lo)[0] == name
            right = winners(lines, hi)[0] == name
            if lo < hi and winners(lines, (lo + hi) / 2)[0] != name:
                continue  # identical line with higher priority
            if lo < hi or left:
                intervals.append(
                    {
                        "policy": name,
                        "lo": lo,
                        "hi": hi,
                        "include_lo": left,
                        "include_hi": right,
                        "length": hi - lo,
                    }
                )
    return sorted(intervals, key=lambda r: (r["lo"], r["hi"]))


def contains(interval, t):
    lo, hi = interval["lo"], interval["hi"]
    return (
        lo < t < hi
        or (lo == t and interval["include_lo"])
        or (hi == t and interval["include_hi"])
    )


def evaluate(kind, histories):
    lines = policies(kind)
    intervals = envelope(lines)
    boundaries = sorted({v for r in intervals for v in (r["lo"], r["hi"])})
    mass, counts, points = Counter(), Counter(), Counter()
    for w in histories:
        t = F(w[2] - w[0], sum(w))
        chosen = winners(lines, t)[0]
        if [r["policy"] for r in intervals if contains(r, t)] != [chosen]:
            raise ArithmeticError("interval and direct maximization disagree")
        mass[chosen] += sum(w)
        counts[chosen] += 1
        points[t] += sum(w)
    total = 3 * s.PAST_DEN**8
    if sum(mass.values()) != total or sum(r["length"] for r in intervals) != 2:
        raise ArithmeticError("incomplete history mass or domain")
    for r in intervals:
        r["probability"] = F(mass[r["policy"]], total)
        r["histograms"] = counts[r["policy"]]
    endpoints = []
    for t in boundaries:
        tied = winners(lines, t)
        endpoints.append(
            {
                "t": t,
                "chosen": tied[0],
                "maximizers": tied,
                "probability": F(points[t], total),
            }
        )
    return {
        "kind": kind,
        "candidates": len(lines),
        "intervals": intervals,
        "endpoints": endpoints,
    }


def study():
    masses = [b["masses"] for b in s.past_bins()]
    histories = list(s.posteriors(8, masses))
    return {
        "study": "FELUCCA",
        "n": 8,
        "bins": len(masses),
        "histograms": len(histories),
        "prior": "uniform over sigma = -1, 0, 1",
        "policy_labels": "action followed by answers for outcomes 0/1 or one stop answer, joint bits FZ",
        "rows": [evaluate(kind, histories) for kind in s.KINDS],
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True, indent=2))
