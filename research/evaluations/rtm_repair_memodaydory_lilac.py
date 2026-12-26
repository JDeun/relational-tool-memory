"""LILAC. Collect paired measurements after the adaptive arm is fixed."""

import json
import sys
from pathlib import Path
from random import Random

import rtm_repair_memodaydory_gardenia as g

SEED = 1792201
N = 192
FIXED = {"same": (96, 0, 0, 96), "uniform": (48, 48, 48, 48), "cross": (0, 96, 96, 0)}


def schedules(chosen):
    if type(chosen) is not int or chosen not in range(4):
        raise ValueError("one arm index required")
    plans = {"adaptive": (chosen,) * N}
    for name, sizes in FIXED.items():
        plans[name] = tuple(a for a, n in enumerate(sizes) for _ in range(n))
    return plans


def collect(pilot, selection):
    truth = pilot["truth"]
    selected = selection["selected"]
    if len(truth) != 216 or len(selected) != len(truth):
        raise ValueError("a frozen arm is required for every history")
    plans = [schedules(a) for a in selected]
    extra = {k: [] for k in plans[0]}
    audit = []
    rng = Random(SEED)
    for row, plan in zip(truth, plans, strict=True):
        # Each design sees the same fresh events, using only its own chosen arms.
        events, raw = g.sample(row, N, rng)
        audit.append(raw)
        for name, arms in plan.items():
            extra[name].append(g.read(events, arms))
    return {
        "seed": SEED,
        "extra": extra,
        "selected": selected,
        "arm_order": g.ARMS,
        "fixed_pairs_by_arm": FIXED,
        "audit": audit,
        "format": g.FORMAT,
    }


if __name__ == "__main__":
    pilot, selection = (json.loads(Path(p).read_text()) for p in sys.argv[1:])
    print(
        json.dumps(
            collect(pilot, selection),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )
