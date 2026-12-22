"""R8279. Compare spending one local intervention on a stored or a current case."""

import rtm_repair_memopairroute_policy as p
from rtm_repair_memoauditwhich_score import historical, inspect_record, paths
from rtm_repair_memopairroute_metrics import metrics

io, PINS = p.io, p.PINS
LOCK = "5a80266a439c396af682ce21d03979f02fc97660da6391bdb29bf5e7420feebc"
COMMIT = "a6c2dae95a3fa2fec73c6a412b07372ef112b096"
DEST = p.file(8279, "score")


def report():
    if PINS.get(8278) != LOCK:
        raise ValueError("Check priorities not frozen")
    h = io.load(p.DEST, LOCK)
    z = io.load(p.p.file(8276, "score"), PINS[8276])
    source = io.load(p.p.old.old.DEST, PINS[8167])
    observed = inspect_record(source, h, historical)
    a = paths(h, z["repReply"], observed)
    result = metrics(a, z["target"], z["repKeep"], z["group"], z["kind"])
    result.update(observed=observed, audited=h["audit"].sum(1))
    return {
        "run": 8279,
        "registration": p.REG,
        "sources": [PINS[8167], PINS[8276], LOCK],
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "Current or historical local check, one observed by each policy. Error probabilities .1, .5 (primary), .9. Disagreement on the historical record identifies an all-or-none polarity flip.",
    }, result


if __name__ == "__main__":
    io.save(DEST, *report())
