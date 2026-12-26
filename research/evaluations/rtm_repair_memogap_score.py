"""R7732. Fixed and changed cause tests of the elapsed-time correction."""

import numpy as np
import rtm_repair_memogap_policy as p
from rtm_repair_memopairgoal_score import decode, interval

io, PINS = p.io, p.PINS
LOCK = "122aa42d2438ab631fde8ed95246dbd11f1b4a47cd695c6af380d90e81333488"
COMMIT = "b826a1f2c96d6f847af09d3d7f62c1a41d8ce4dc"
DEST = p.file(7732, "score")


def check(z):
    if z["truth"].shape != (24, 512, 64, 2):
        raise ValueError("Incorrect path set")
    audit = z["audit"]
    np.testing.assert_array_equal(audit.reshape(32, 2, 8).sum(1), 1)
    np.testing.assert_array_equal(z["reverse"] & audit, False)
    np.testing.assert_array_equal(z["age"], p.age(audit[:, 0]))
    np.testing.assert_array_equal(
        z["reverse"][:, :, :, 0], z["reverse"][:, :, :, 1] & (z["age"] == 1)
    )
    np.testing.assert_array_equal(z["reverse"][..., 3], False)
    np.testing.assert_array_equal(z["pick"][..., 0, :], z["pick"][..., 1, :])
    np.testing.assert_array_equal(
        z["switch"], np.tile(np.repeat([64, 32, 25, 39], 2), 3)
    )


def expected_oracle(z):
    factor = (2 * z["cause"] - 1) * (4 * z["rate"][:, None] - 1)
    prod = np.ones(len(factor))
    expected = np.empty_like(factor, dtype=float)
    for t, observed in enumerate(z["audit"][:, 7]):
        if observed:
            prod[:] = 1.0
        else:
            prod *= factor[:, t]
        np.testing.assert_array_equal(
            z["reverse"][:, :, t, 7],
            np.broadcast_to((prod < 0)[:, None], (len(factor), 512)),
        )
        expected[:, t] = (1 + abs(prod)) / 2
    return expected.mean(1)


def evaluate(x, z):
    check(z)
    truth, pick, flip = z["truth"], z["pick"], z["reverse"]
    correct = truth[..., None, :] == pick
    records = correct.all(-1)
    relation = (correct[..., 0] == correct[..., 1]) ^ flip
    restore = records.mean(1)
    parity = relation.mean(1)
    response = decode(x["vote"], truth, pick, flip)
    d = z["belief"] - 0.5
    direction = np.where(abs(d) <= 1.0e-12, 0, np.sign(d))
    identified = ((1 + direction * (1 - 2 * z["cause"][:, None, :, None])) / 2).mean(1)
    steady = z["switch"] == 64
    usual = z["switch"] == 32
    extra = ~(steady | usual)

    def periods(a):
        return np.stack(
            [
                a[steady].mean((0, 1)),
                *[
                    np.stack(
                        [a[i, z["switch"][i] :].mean(0) for i in np.flatnonzero(mask)]
                    ).mean(0)
                    for mask in (usual, extra)
                ],
            ]
        )

    fixed = relation[steady].mean(2)

    def post(mask):
        sub = np.stack(
            [relation[i, :, z["switch"][i] :].mean(1) for i in np.flatnonzero(mask)]
        )
        return interval(sub[..., 0] - sub[..., 2])

    ci = np.stack(
        [interval(fixed[..., 0] - fixed[..., i]) for i in (1, 4, 5)]
        + [post(usual), post(extra)]
    )
    answer = response[steady].mean(0)
    passed = (
        (ci[:, 1] >= np.array([0.01, 0.02, 0.02, 0.01, 0.01])).all()
        and (ci[:, 0] > 0).all()
        and (answer[0, :, 0] > answer[4:6, :, 0]).all()
    )
    elapsed = np.stack(
        [parity[steady][:, z["age"] == k].mean((0, 1)) for k in (0, 1, 2)]
    )
    return {
        "restore": restore,
        "parity": parity,
        "response": response,
        "ci": ci,
        "records": periods(restore),
        "relations": periods(parity),
        "causes": periods(identified),
        "elapsed": elapsed,
        "answer": answer,
        "oracle": expected_oracle(z),
        "passed": np.array(passed),
    }


def report():
    if LOCK != PINS[7731]:
        raise ValueError("Changed schedule")
    return {
        "run": 7732,
        "registration": p.REG,
        "sources": [PINS[7722], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Steady, after switch at 32, after switch at 25 or 39. Average paths within condition, then conditions equally. CI compares against original, odd, even and against no discount twice. Elapsed bins use the primary schedule.",
    }, evaluate(io.load(p.src.file(7722, "policy"), PINS[7722]), io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
