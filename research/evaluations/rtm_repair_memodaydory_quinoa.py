"""QUINOA. Transfer one frozen stopping rule to 27 different populations."""

import json
import sys
from fractions import Fraction as Q
from itertools import product
from pathlib import Path

import rtm_repair_memodaydory_kamut as k

SHIFTS = ("matched_source", "reversed_source", "residual")
LAWS = tuple(product((Q(1, 8), Q(3, 8), Q(7, 8)), repeat=3))


def match(a, law, shift):
    if shift not in SHIFTS or a not in range(6):
        raise ValueError("invalid group or intervention")
    rho = law[a % 3]
    gamma = 1 - rho if shift == "matched_source" else rho
    keep = rho if a < 3 else gamma
    leak = Q(1, 8) if shift == "residual" else 0
    return Q(1, 2) + (keep + leak) / 8


def transfer(data, choice):
    i = choice["winner"]
    case = data["cases"][i]
    selected = choice["results"][i]
    if case["mode"] != "guard" or any(
        case[t] != selected[t] for t in ("a", "n", "mode")
    ):
        raise ValueError("candidate mismatch")
    table = k.ranges(case)
    book = k.read(data)
    out = {}
    for shift in SHIFTS:
        rows = [k.row(book, table, g, match(case["a"], g, shift)) for g in LAWS]
        out[shift] = k.summarize(rows, case["n"])
        out[shift]["strict"] = k.margins(rows, 100000)[1] > 0
    return {
        "index": i,
        "case": case,
        "laws": LAWS,
        "baseline": [k.small(k.r.grade(g, book[0])) for g in LAWS],
        "shifts": out,
        "success": all(v["strict"] for v in out.values()),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            transfer(*(json.loads(Path(p).read_text()) for p in sys.argv[1:])),
            default=str,
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )
