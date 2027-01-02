"""MILLET. Integrate frozen decision rules against the true law of each group."""

import json
import sys
from fractions import Fraction as Q
from pathlib import Path
from statistics import mean

import rtm_repair_memodaydory_rice as r

FIXED = {"ignore": 0, "half": Q(1, 2), "trust": 1, "invert": -1}
HORIZONS = (1000, 10000, 100000)


def summarize(rows, n):
    groups = [[mean(map(Q, col)) for col in zip(*group, strict=True)] for group in rows]
    avg = list(map(mean, zip(*groups, strict=True)))
    return {
        "groups": groups,
        "mean": avg,
        "calibration_calls": 6 * n,
        "after": {k: avg[-1] - Q(6 * n, 64 * k) for k in HORIZONS},
    }


def evaluate(data):
    out = {}
    for method in (*FIXED, "oracle"):
        rows = [
            [
                r.grade(
                    law, r.policy(law if method == "oracle" else (FIXED[method],) * 3)
                )
            ]
            for law in r.w.LAWS
        ]
        out[method] = summarize(rows, 0)
    for n, groups in data.items():
        for method in groups[0][0]:
            rows = []
            for i, (g, law) in enumerate(zip(groups, r.w.LAWS, strict=True)):
                scores = [
                    r.grade(law, r.policy(tuple(map(Q, run[method])))) for run in g
                ]
                best = out["oracle"]["groups"][i][-1]
                if any(x[-1] > best for x in scores):
                    raise ArithmeticError("exceeded the true optimal value")
                rows.append(scores)
            out[method + n] = summarize(rows, int(n))
    margins = {}
    for name in ("passive512", "pooled512", "half", "difference512"):
        gaps = [
            a[-1] - b[-1]
            for a, b in zip(out["fresh512"]["groups"], out[name]["groups"], strict=True)
        ]
        margins[name] = {
            "full": mean(gaps),
            "drop": [mean(gaps[:j] + gaps[j + 1 :]) for j in range(len(gaps))],
        }
    return {
        "fields": ["hit", "call", "reverse", "net"],
        "methods": out,
        "fresh512_margin": margins,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            evaluate(json.loads(Path(sys.argv[1]).read_text())),
            default=str,
            sort_keys=True,
        )
    )
