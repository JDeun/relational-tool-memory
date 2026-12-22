"""R7561. Reuse the prespecified call and loss criteria unchanged."""

import numpy as np
import rtm_repair_memoskip_score as trial
import rtm_repair_memoskiptest_policy as p

io, PINS = p.io, p.PINS
DEST = p.file(7561, "score")
LOCK = "LOCK7560"
COMMIT = "COMMIT7560"


def evaluate(z):
    if not np.array_equal(z["readers"], p.READERS):
        raise ValueError("Unexpected reader order")
    y = trial.evaluate(dict(z, readers=np.array(p.trial.METHODS[:7])))
    return dict(y, readers=p.READERS.copy(), totalReduction=(1 - y["usage"]) / 3)


def report():
    if LOCK != PINS[7560]:
        raise ValueError("Changed predictions")
    return {
        "run": 7561,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "R7543 scoring on R7560. Usage is mean additional calls. Total reduction assumes two prior calls and one potential repeat.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
