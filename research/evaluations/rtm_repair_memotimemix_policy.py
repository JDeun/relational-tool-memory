"""R8329. Mix two one-question strategies before observing any answer."""

import rtm_repair_memotimehedge_policy as p
from rtm_repair_memotimemix_opt import mix

io, PINS = p.io, p.PINS
REG = "7e7d5a4ff0fee84d21a5ce8160d8bcccf1e5cadb"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memotimemix-{label}.json"


DEST = file(8329, "policy")


def report():
    data = io.load(p.DEST, PINS[8326])
    rows = []
    for r in data["reward"]:
        row = p.stack([mix(batch) for batch in r])
        choice, pick = p.schedule(row["arms"])
        rows.append({**row, "choice": choice, "pick": pick})
    return {
        "run": 8329,
        "registration": REG,
        "sources": [PINS[8326]],
        "layout": "Choose exactly one branch with probability weight or its complement. Each branch asks once and uses only its own reply.",
    }, p.stack(rows)


if __name__ == "__main__":
    io.save(DEST, *report())
