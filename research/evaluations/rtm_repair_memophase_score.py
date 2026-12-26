"""R7729. Measure blind intervals, discrimination and costs after a regime reversal."""

import numpy as np
import rtm_repair_memophase_policy as p
from rtm_repair_memopairgoal_score import decode, interval

io, PINS = p.io, p.PINS
LOCK = "a4133ba40ecd0cd05e7f90f67114073b9054910423e92f5b842eb439ab3865e8"
COMMIT = "6009bad7df93057e7b2f3fb7bbea74179ee8d522"
DEST = p.file(7729, "score")


def check(z):
    audit = z["audit"]
    truth = z["truth"]
    if truth.shape != (12, 512, 64, 2) or audit.shape != (64, 6):
        raise ValueError("Incomplete scenario")
    np.testing.assert_array_equal(audit.reshape(32, 2, 6).sum(1), 1)
    np.testing.assert_array_equal(z["reverse"] & audit, False)
    last = np.repeat(z["start"][:, :, None, :], 6, axis=2)
    for t, row in enumerate(audit):
        last[:, :, row] = truth[:, :, t, None]
        np.testing.assert_array_equal(z["pick"][:, :, t], last)
    np.testing.assert_allclose(z["belief"][..., 4], 0.5, rtol=0, atol=1.0e-12)
    np.testing.assert_array_equal(z["reverse"][..., 2], False)


def evaluate(x, z):
    check(z)
    truth, pick, flip = z["truth"], z["pick"], z["reverse"]
    correct = truth[..., None, :] == pick
    records = correct.all(-1)
    relation = (correct[..., 0] == correct[..., 1]) ^ flip
    restore = records.mean(1)
    parity = relation.mean(1)
    response = decode(x["vote"], truth, pick, flip)
    belief = z["belief"] - 0.5
    direction = np.where(abs(belief) <= 1.0e-12, 0, np.sign(belief))
    identified = ((1 + direction * (1 - 2 * z["cause"][:, None, :, None])) / 2).mean(1)
    steady = np.arange(12) % 4 < 2
    moved = ~steady
    fixed = relation[steady].mean(2)
    after = relation[moved, :, 32:].mean(2)
    ci = np.stack(
        [interval(fixed[..., 0] - fixed[..., i]) for i in (3, 4)]
        + [interval(after[..., 0] - after[..., 1])]
    )
    answer = response[steady].mean(0)
    passed = (
        (ci[:2, 1] >= 0.02).all()
        and ci[2, 1] >= 0.01
        and (ci[:, 0] > 0).all()
        and (answer[0, :, 0] > answer[3:5, :, 0]).all()
    )

    def periods(a):
        return np.stack(
            [
                a[steady].mean((0, 1)),
                a[moved, :32].mean((0, 1)),
                a[moved, 32:48].mean((0, 1)),
                a[moved, 32:].mean((0, 1)),
            ]
        )

    return {
        "restore": restore,
        "parity": parity,
        "response": response,
        "identified": identified,
        "ci": ci,
        "records": periods(restore),
        "relations": periods(parity),
        "causes": periods(identified),
        "answer": answer,
        "passed": np.array(passed),
    }


def report():
    if LOCK != PINS[7728]:
        raise ValueError("Changed schedule")
    return {
        "run": 7729,
        "registration": p.REG,
        "sources": [PINS[7722], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Periods are steady, pre-reversal, first 16 after, full 32 after. Identification gives half credit for ties. Confidence intervals compare adaptive to odd and even for steady, and to fixed memory after reversal.",
    }, evaluate(io.load(p.src.file(7722, "policy"), PINS[7722]), io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
