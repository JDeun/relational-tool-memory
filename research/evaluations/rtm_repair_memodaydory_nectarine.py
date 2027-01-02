"""NECTARINE. Apply a learned population prior to a separate archive."""

import json
import sys
from fractions import Fraction
from pathlib import Path
from random import Random

import rtm_repair_memodaydory_almond as a
import rtm_repair_memodaydory_chestnut as c


def mixed(w, p):
    if not 0 <= p <= 1:
        raise ValueError("bad retention")
    x, y = p.as_integer_ratio()
    return c.reduce_weights([8 * x * k + (y - x) * sum(w) for k in w])


def lock(rows, estimates):
    w = c.archive(rows)
    opts = {k: Fraction(v) for k, v in estimates.items()}
    opts.update(trust=Fraction(1), reset=Fraction(0), half=Fraction(1, 2))
    return {k: c.tree(mixed(w, v), "soft", n=1) for k, v in opts.items()}


def panel(record):
    group = record["id"]
    devices = list(a.HYPS)
    Random(1778201 + group).shuffle(devices)
    rng = Random(1778301 + group)
    estimates = record["estimates"]
    bundles = []
    for i, h in enumerate(devices):
        rows = [
            [*z, 1 if rng.randrange(32) < a.response(h, z) else -1]
            for z in a.CONTROL
            for _ in range(2)
        ]
        bundles.append({"index": i, "rows": rows, "models": lock(rows, estimates)})
    return {"id": group, "estimates": estimates, "bundles": bundles}


if __name__ == "__main__":
    print(
        json.dumps(
            [panel(r) for r in json.loads(Path(sys.argv[1]).read_text())],
            sort_keys=True,
        )
    )
