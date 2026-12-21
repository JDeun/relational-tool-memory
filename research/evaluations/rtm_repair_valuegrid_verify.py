"""R7233. Independently replay evidence, stopping, direct choices and group counts."""

import numpy as np
import rtm_repair_gainpair_verify as grid
import rtm_repair_latetrust_verify as trust
import rtm_repair_stopaudit_verify as stop
import rtm_repair_valuegrid_score as score
from rtm_repair_valuelate_tools import execute

p, src, io, PINS = score.p, score.src, score.io, score.PINS
DEST = p.file(7233, "verify")


def audit(data, fixed, raws, alpha, estimate, mass, passed, policy, result):
    if passed.shape != (2,) or passed.dtype.kind != "b":
        raise ValueError("Expected both R7230 physical checks")
    index, bank = data["index"], fixed["bank"]
    q, state = trust.rebuild(data["gram"], alpha, estimate)
    matched = trust.validate(policy, (q, state, bank), data["historyExample"], execute)
    calls, stopped = stop.rebuild(q, estimate[1])
    if not np.array_equal(calls, policy["calls"]) or not np.array_equal(
        stopped, policy["stopState"]
    ):
        raise ValueError("Changed target inspections or final corrections")
    votes = np.stack([grid.rebuild(data, raw) for raw in raws])
    if not np.array_equal(votes, policy["grid"]):
        raise ValueError("Changed direct predictions")

    def extract(prefix):
        return {
            k[len(prefix)].lower() + k[len(prefix) + 1 :]: v
            for k, v in result.items()
            if k.startswith(prefix) and len(k) > len(prefix)
        }

    prior = extract("full")
    trust.audit(bank, state, mass, index, passed, prior)
    counts = stop.totals(calls, stopped, bank, mass[1], index)
    stop.compare(extract("stop"), stop.confirm(counts, prior, passed))
    expected = grid.check(
        index, fixed, votes, state[..., 6, :], stopped[..., 1, :], mass[1], passed
    )
    # The fourth relation gain is 2, the third episode gain is 1.
    expected["fixed"] = expected["mean"][..., 68 + 3 * 9 + 2]
    expected["fixedDelta"] = expected["mean"][..., 46] - expected["fixed"]
    unprefixed = {k: v for k, v in result.items() if not k.startswith(("full", "stop"))}
    stop.compare(unprefixed, expected)
    return {
        "matched": np.r_[
            matched, calls.size, stopped.size, votes.size, expected["mean"].size
        ],
        "passed": passed,
        "accepted": expected["accepted"],
        "both": expected["both"],
        "fullBoth": prior["both"],
        "stopAccept": result["stopAccept"],
        "stopBoth": result["stopBoth"],
    }


def report():
    alpha = io.load(p.old.orientation.fit.DEST, PINS[7126])["alpha"]
    estimate = io.load(p.old.cal.DEST, PINS[7159])["estimate"]
    mass = io.load(p.old.cal.file(7160, "score"), PINS[7160])["mass"]
    data = io.load(src.DEST, PINS[7225])
    fixed = io.load(p.panel.DEST, PINS[7228])
    passed = io.load(src.file(7230, "verify"), PINS[7230])["passed"]
    policy = io.load(p.DEST, PINS[7231])
    result = io.load(score.DEST, PINS[7232])
    raws = (
        io.load(src.file(n, name), PINS[n]) for n, name in enumerate(src.MODELS, 7226)
    )
    return {
        "run": 7233,
        "registration": p.REG,
        "sources": [
            PINS[n]
            for n in (7126, 7159, 7160, 7225, 7226, 7227, 7228, 7230, 7231, 7232)
        ],
        "layout": "Independent replay of archive replies, orientations, correction paths, costs and direct votes. Integer counts reselect the strongest direct reader after each omission. Passed contains both physical checks from R7230.",
    }, audit(data, fixed, raws, alpha, estimate, mass, passed, policy, result)


if __name__ == "__main__":
    io.save(DEST, *report())
