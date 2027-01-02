"""R7197. Audit stopping decisions, budgets and accuracy by independent counts."""

import numpy as np
import rtm_repair_stopaudit_score as score
from rtm_repair_stopaudit_check import rebuild
from rtm_repair_stopaudit_counts import totals

p, src, io, PINS = score.p, score.src, score.io, score.PINS
DEST = p.file(7197, "verify")


def confirm(counts, prior, passed):
    fixed = np.take(prior["mean"][0].mean(0), [0, 1, 6], axis=1)
    risk = prior["wrong"][0].mean(0)[[0, 1, 6]]
    used = counts["usage"][0].mean(0)
    wrong = counts["wrong"][0].mean(0)
    best, random = [], []
    gaps = np.empty((2, 3, 2, 3))
    accepted = np.zeros((2, 3, 2), bool)
    safe = []
    budget = used[:, 1] + 2 * used[:, 2]
    for j, b in enumerate(budget):
        options = []
        for a, d in ((0, 1), (1, 2), (0, 2)):
            if a - 1e-12 <= b <= d + 1e-12:
                w = (b - a) / (d - a)
                options.append((1 - w) * risk[a] + w * risk[d])
        best.append(min(options))
        random.append(np.dot(used[j], risk))
        ok = (
            b <= 1.6 + 1e-12
            and wrong[j] <= risk[2] + 0.005 + 1e-12
            and best[j] - wrong[j] >= 0.01 - 1e-12
        )
        safe.append(ok)
        for m in (0, 1):
            all_readers = counts["mean"][0, :, m, j].mean(0)
            strongest = max(
                all_readers[i] for i in (*range(1, 23), *range(25, 44), *range(49, 68))
            )
            for h, r in enumerate((0, 46)):
                value = all_readers[r]
                diff = np.array(
                    [
                        value - fixed[m, 2, r],
                        value - np.dot(used[j], fixed[m, :, r]),
                        value - strongest,
                    ]
                )
                gaps[m, j, h] = diff
                accepted[m, j, h] = (
                    ok
                    and passed[m]
                    and diff[0] >= -0.005 - 1e-12
                    and min(diff[1:]) >= 0.01 - 1e-12
                )
    return {
        **counts,
        "budget": budget,
        "randomWrong": np.asarray(random),
        "bestWrong": np.asarray(best),
        "fullWrong": np.asarray(risk[2]),
        "gaps": gaps,
        "accept": np.asarray(safe),
        "accepted": accepted,
        "both": accepted[:, 1].all(0),
    }


def compare(result, expected):
    if result.keys() != expected.keys() or not all(
        result[k].shape == x.shape and np.allclose(result[k], x, atol=1e-12, rtol=0)
        for k, x in expected.items()
    ):
        raise ValueError("Different cumulative risk or budget")


def report():
    f = io.load(src.DEST, PINS[7192])
    estimate = io.load(p.old.cal.DEST, PINS[7159])["estimate"][1]
    mass = io.load(p.old.cal.file(7160, "score"), PINS[7160])["mass"][1]
    index = io.load(src.panel.src.DEST, PINS[7186])["index"]
    prior = io.load(src.file(7193, "score"), PINS[7193])
    passed = io.load(src.file(7194, "verify"), PINS[7194])["passed"]
    frozen = io.load(p.DEST, PINS[7195])
    result = io.load(score.DEST, PINS[7196])
    calls, state = rebuild(f["q"], estimate)
    if not np.array_equal(calls, frozen["calls"]) or not np.array_equal(
        state, frozen["state"]
    ):
        raise ValueError("Changed stopping or correction decision")
    counts = totals(calls, state, f["bank"], mass, index)
    compare(result, confirm(counts, prior, passed))
    return {
        "run": 7197,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7159, 7160, 7186, 7192, 7193, 7194, 7195, 7196)],
        "layout": "Checks every stopping action, independently integrated choices and each two-point mixture at the same mean budget.",
    }, {
        "matched": np.array([calls.size, state.size, counts["mean"].size]),
        "accept": result["accept"],
        "both": result["both"],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
