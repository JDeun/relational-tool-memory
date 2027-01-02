"""R7200. Recompute the reversal regions, support and weighted decisions."""

import numpy as np
import rtm_repair_guardedit_score as score
from rtm_repair_guardedit_check import rebuild
from rtm_repair_stopaudit_counts import totals
from rtm_repair_stopaudit_verify import compare

p, src, io, PINS = score.p, score.src, score.io, score.PINS
DEST = p.file(7200, "verify")


def replay(q, posterior, f):
    state = rebuild(q, posterior)
    if not np.array_equal(f["state"], state):
        raise ValueError("Unexpected robust decision")
    # Point-mass calibrations expose each grid decision without any thresholding.
    calibration = np.eye(5)[np.arange(17) % 5]
    grid = rebuild(q, calibration)[:5, ..., 0, :]
    h = np.array([[1, 1], [-1, -1], [-1, 1], [1, -1]])
    reversed_sign = h[grid] != h[None, :, None, None, None, None, :]
    support = np.tensordot(posterior, reversed_sign, axes=(1, 0))
    if not np.allclose(f["support"], support, rtol=0, atol=1e-12):
        raise ValueError("Incorrect agreement mass")
    return state


def evaluate(counts, passed):
    risk = counts["wrong"].sum(1)
    safe = (
        risk[0, 2] - risk[0, 0] <= 0.025 + 5e-12
        and risk[1, 2] * 2 <= risk[1, 0] + 1e-11
    )
    u = counts["mean"].mean(1)
    gaps = np.zeros((2, 2, 3))
    accepted = np.zeros((2, 2), bool)
    for m in (0, 1):
        best = max(
            u[0, m, 2, i] for i in (*range(1, 23), *range(25, 44), *range(49, 68))
        )
        for j, r in enumerate((0, 46)):
            effect = u[:2, m, 2, r] - u[:2, m, 0, r]
            diff = u[0, m, 2, r] - best
            gaps[m, j] = [*effect, diff]
            accepted[m, j] = (
                passed[m]
                and safe
                and effect[0] >= -0.005 - 1e-12
                and min(effect[1], diff) >= 0.01 - 1e-12
            )
    return {
        "mean": counts["mean"],
        "wrong": counts["wrong"],
        "gaps": gaps,
        "safer": np.asarray(safe),
        "accepted": accepted,
        "both": accepted.all(0),
    }


def report():
    prior = io.load(src.DEST, PINS[7192])
    posterior = io.load(p.old.cal.DEST, PINS[7159])["posterior"][1]
    mass = io.load(p.old.cal.file(7160, "score"), PINS[7160])["mass"][1]
    index = io.load(src.panel.src.DEST, PINS[7186])["index"]
    passed = io.load(src.file(7194, "verify"), PINS[7194])["passed"]
    f = io.load(p.DEST, PINS[7198])
    result = io.load(score.DEST, PINS[7199])
    state = replay(prior["q"], posterior, f)
    counts = totals(np.full_like(state, 2), state, prior["bank"], mass, index)
    compare(result, evaluate(counts, passed))
    return {
        "run": 7200,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7159, 7160, 7186, 7192, 7194, 7198, 7199)],
        "layout": "Replay every calibration count, point-mass posterior and action. Integer frequency count of outcomes and independent adoption checks.",
    }, {
        "matched": np.array([state.size, f["support"].size, counts["mean"].size]),
        "both": result["both"],
        "safer": result["safer"],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
