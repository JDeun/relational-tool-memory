"""R7176. Check transferred posterior edits, function replies and expected hits."""

import numpy as np
import rtm_repair_querytrust_score as score
from rtm_repair_causeuse_check import _WORLDS, _corrections
from rtm_repair_causeuse_counts import totals
from rtm_repair_causeuse_verify import validate
from rtm_repair_orientfit_check import features

p = score.p
io, PINS = score.io, score.PINS
DEST = p.file(7176, "verify")


def rebuild(gram, alpha, estimate):
    if (
        gram.shape != (16, 4, 4, 4)
        or alpha.shape != (12,)
        or estimate.shape != (2, 17)
        or not np.isfinite(estimate).all()
        or ((estimate < 0) | (estimate > 1)).any()
    ):
        raise ValueError("Invalid panel")
    z = np.prod(_WORLDS, axis=1)[:, None] * (features(gram) @ alpha)
    q = np.exp(-np.logaddexp(0.0, -z))
    copy = np.column_stack((np.tile([0, 0.5, 1], (17, 1)), estimate.T))[..., None]
    state = np.empty((17, 4, 2, 2, 2, 7, 16), np.int8)
    for w, v, b, t in np.ndindex(4, 2, 2, 2):
        state[:, w, v, b, t, 0] = w
        state[:, w, v, b, t, 1:] = _corrections(q[w], _WORLDS[w], v, b, t, copy)
    return q, state


def report():
    from rtm_repair_querybank_tools import execute

    alpha = io.load(p.old.orientation.fit.DEST, PINS[7126])["alpha"]
    estimate = io.load(p.old.cal.DEST, PINS[7159])["estimate"]
    mass = io.load(p.old.cal.file(7160, "score"), PINS[7160])["mass"]
    data = io.load(p.panel.src.DEST, PINS[7168])
    bank = io.load(p.panel.DEST, PINS[7171])["bank"]
    passed = io.load(p.panel.src.file(7173, "verify"), PINS[7173])["passed"]
    policy = io.load(p.DEST, PINS[7174])
    result = io.load(score.DEST, PINS[7175])
    q, state = rebuild(data["gram"], alpha, estimate)
    sizes = validate(policy, (q, state, bank), data["historyExample"], execute)
    expected = totals(bank, state, mass, data["index"], passed)
    if result.keys() != expected.keys() or not all(
        np.allclose(result[k], x, atol=1e-12, rtol=0) for k, x in expected.items()
    ):
        raise ValueError("Inconsistent state frequency count")
    return {
        "run": 7176,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7126, 7159, 7160, 7168, 7171, 7173, 7174, 7175)],
        "layout": "Counts as in R7164. State votes were independently rebuilt from both model captures in R7173.",
    }, {"matched": sizes, "both": expected["both"], "passed": passed}


if __name__ == "__main__":
    io.save(DEST, *report())
