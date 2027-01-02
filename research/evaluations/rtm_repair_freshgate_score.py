"""R7139. Evaluate the frozen actions against fresh requests and measured states."""

import rtm_repair_freshgate_policy as p
import rtm_repair_orientuse_score as earlier

io, PINS = p.io, p.PINS
DEST = p.file(7139, "score")
LOCK = "900e9bafcb4cabfc7744f82b460050887d3c1755417fbfcdacd917815edd9db1"
COMMIT = "89796251334628a272b506642fd7d89e3ff16347"
GAPS = earlier.GAPS


def report():
    if PINS[7138] != LOCK:
        raise ValueError("Unregistered predictions")
    data = io.load(p.current.src.DEST, PINS[7132])
    fixed = io.load(p.DEST, LOCK)
    verifier = io.load(p.current.src.file(7137, "verify"), PINS[7137])
    return {
        "run": 7139,
        "registration": p.REG,
        "sources": [PINS[7132], PINS[7137], LOCK],
        "commit": COMMIT,
        "freeze": LOCK,
        "methods": p.POLICIES,
        "readers": p.READERS,
        "gaps": GAPS,
        "layout": "World by model, world, reply side, policy, reader averaged over both inspected variants. Mean by mixture, error rate, model, policy and reader. Quality by mixture, error, policy and fraction of records correct, reversed or unused. Delta from learned adaptive internal to the specified controls. Leave-outs reoptimize controls. Acceptance uses mixture 0, error 20 percent and both restoration tests.",
    }, earlier.evaluate(
        fixed["decision"],
        fixed["state"],
        data["index"],
        fixed["mix"],
        fixed["noise"],
        verifier["passed"],
    )


if __name__ == "__main__":
    io.save(DEST, *report())
