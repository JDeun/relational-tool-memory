"""R7164. Cross-check responses, edits, routed predictions and policy comparisons."""

import numpy as np
import rtm_repair_causeuse_score as score
from rtm_repair_causeuse_check import reconstruct
from rtm_repair_causeuse_counts import totals

p = score.p
io, PINS = score.io, score.PINS
DEST = p.file(7164, "verify")


def validate(policy, rebuilt, examples, execute):
    q, state, bank = rebuilt
    if not np.allclose(policy["q"], q, atol=1e-12, rtol=0):
        raise ValueError("Inconsistent prior orientation")
    for k, x in (("state", state), ("bank", bank)):
        if not np.array_equal(policy[k], x):
            raise ValueError(f"Changed {k}")
    rows = examples.reshape(16, 4, 2)
    for slot, v, b in np.ndindex(16, 2, 2):
        item, result = rows[slot, v + 2 * b]
        if (
            execute(slot // 2, b, item) != result
            or policy["replies"][slot, v, b] != result
        ):
            raise ValueError("Changed inspection output")
    signs = np.array([[1, 1], [-1, -1], [-1, 1], [1, -1]])
    matches = signs[:, :, None, None] * np.array([1, -1])[None, None, :, None]
    if not np.array_equal(policy["matches"], np.repeat(matches, 16, axis=-1)):
        raise ValueError("Inconsistent evidence")
    return np.array(
        [q.size, state.size, bank.size, policy["replies"].size, policy["matches"].size]
    )


def report():
    from rtm_repair_blindpair_tools import execute

    alpha = io.load(p.orientation.fit.DEST, PINS[7126])["alpha"]
    data = io.load(p.panel.src.DEST, PINS[7153])
    fixed = io.load(p.panel.DEST, PINS[7156])
    passed = io.load(p.panel.src.file(7158, "verify"), PINS[7158])["passed"]
    estimate = io.load(p.cal.DEST, PINS[7159])["estimate"]
    mass = io.load(p.cal.file(7160, "score"), PINS[7160])["mass"]
    policy = io.load(p.DEST, PINS[7162])
    result = io.load(score.DEST, PINS[7163])
    rebuilt = reconstruct(data, fixed, alpha, estimate)
    sizes = validate(policy, rebuilt, data["historyExample"], execute)
    _, state, bank = rebuilt
    expected = totals(bank, state, mass, data["index"], passed)
    if result.keys() != expected.keys() or not all(
        np.allclose(result[k], x, atol=1e-12, rtol=0) for k, x in expected.items()
    ):
        raise ValueError("Inconsistent aggregate comparison")
    return {
        "run": 7164,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7126, 7153, 7156, 7158, 7159, 7160, 7162, 7163)],
        "layout": "Recomputed counts for priors, corrected states, votes, function responses and match signs. Integrate over edit frequencies before scoring each ticket.",
    }, {"matched": sizes, "both": expected["both"], "passed": passed}


if __name__ == "__main__":
    io.save(DEST, *report())
