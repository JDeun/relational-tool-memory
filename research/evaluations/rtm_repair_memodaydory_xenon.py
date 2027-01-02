"""XENON. Evaluate a fixed learned rule under joint surface and control shifts."""

import json
import sys
from fractions import Fraction as Q
from itertools import product
from pathlib import Path

import rtm_repair_memodaydory_platinum as p

SHIFTS = tuple(Q(i, 4) for i in range(5))
ERRORS = (Q(1, 32), Q(1, 2), Q(31, 32))
KEYS = (
    *p.SITES,
    *(k + "_exact" for k in p.SITES),
    "table",
    "linear",
    "nonlinear",
    "output",
)
MODES = ("value", "blind", "route", "own")
C = p.t.C[0]


def compare(a, b):
    return a["net"] - b["net"]


def crossing(start, end):
    if start == end:
        return "all" if start == 0 else None
    root = start / (start - end)
    return str(root) if 0 <= root <= 1 else None


def shift_law(error, shift):
    return p.t.Law((*p.t.ERRORS[:2], error), shift=shift)


def check(panel):
    for (err, d), v in panel.items():
        for mode, scores in v.items():
            for key, row in scores.items():
                for field, y in row.items():

                    def at(x, d=d, mode=mode, key=key, field=field):
                        return (1 - d) * panel[x, 0][mode][key][field] + d * panel[
                            x, 1
                        ][mode][key][field]

                    t = (err - ERRORS[0]) / (ERRORS[-1] - ERRORS[0])
                    if y != (1 - t) * at(ERRORS[0]) + t * at(ERRORS[-1]):
                        raise ArithmeticError("corner mismatch")
    return True


def trial(model, rows):
    panel = {
        (e, d): p.evaluate(model, rows, shift_law(e, d), C, KEYS, MODES)
        for e, d in product(ERRORS, SHIFTS)
    }
    bounds = {}
    for e in ERRORS:

        def delta(d, k, e=e):
            m = panel[e, d]
            return compare(m["value"][k], m["blind"][k])

        bounds[str(e)] = {k: crossing(delta(0, k), delta(1, k)) for k in KEYS}
    same = {
        k: all(
            s[k] == s[k + "_exact"] for data in panel.values() for s in data.values()
        )
        for k in p.SITES
    }
    return {
        "seed": model["seed"],
        "same": same,
        "verified": check(panel),
        "break_even": bounds,
        "scores": {str(e): {str(d): panel[e, d] for d in SHIFTS} for e in ERRORS},
    }


if __name__ == "__main__":
    models = json.loads(Path(sys.argv[1]).read_text())
    p.validate(models)
    rows = list(p.cases(p.a.laws()))
    print(
        json.dumps(
            [trial(model, rows) for model in models],
            sort_keys=True,
            default=float,
            allow_nan=False,
        )
    )
