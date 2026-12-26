"""R7651. Score fixed decisions under every old-to-current transition."""

import numpy as np
import rtm_repair_memoceiling_policy as p

io, PINS = p.io, p.PINS
LOCK = "72e41472918641207de16de663c31b40e1324a3eed177950c01d018a7a108eb9"
COMMIT = "204e25916a2f3a795e99d547f14c04a8e49e782e"
DEST = p.file(7651, "score")


def cases(z):
    if (
        z["action"].shape != (5, 256, 256, 4)
        or not np.isfinite(z["action"]).all()
        or z["action"].min() < 0
        or z["action"].max() > 1
    ):
        raise ValueError("Invalid branch probability")
    w = z["weight"] / 80**4
    a = np.einsum("oh,thrs,cr->tocs", w, z["action"], w, optimize=True)
    mass = np.zeros((*a.shape, 4))
    calls = np.zeros(a.shape)
    for error, left in np.ndindex(4, 2):
        bit = 1 << left
        check = a if error & bit else (1 - a) / 3
        freq = p.recent.MASS[None, None, :2, error, None] / 160
        calls += freq * (1 + check)
        mass[..., error & ~bit] += freq * (1 - check)
        mass[..., 0] += freq * check
    np.testing.assert_allclose(mass.sum(-1), 1, rtol=0, atol=1.0e-12)
    np.testing.assert_allclose(calls, 1.25, rtol=0, atol=1.0e-12)
    return a, mass, calls


def evaluate(x, z):
    a, mass, calls = cases(z)
    t = z["quarters"][:, None, None] / 4
    weights = np.where(np.eye(2, dtype=bool), t, 1 - t) / 2
    average = np.einsum("toc,tocse->tse", weights, mass)
    restore = mass[..., 0]
    total = average[..., 0]
    if (
        np.min(total[:, 0] - total[:, 1]) < -1.0e-12
        or np.min(restore[..., 2] - restore[..., 3]) < -1.0e-12
    ):
        raise ArithmeticError("Invalid bounds")

    vote = x["vote"]
    if vote.shape != (2, 64, 8, 4, 17) or not np.isin(vote, (-1, 0, 1)).all():
        raise ValueError("Invalid captures")
    target = np.array(
        [
            [1 - 2 * (l ^ r ^ x1 ^ x2) for x1, x2 in np.ndindex(2, 2)]
            for _, l, r in np.ndindex(2, 2, 2)
        ]
    )
    response = np.zeros((5, 4, 2, 17))
    for e in range(4):
        read = vote[:, :, :, np.arange(4) ^ e, :]
        score = ((1 + read * target[None, None, :, :, None]) / 2).mean((1, 2, 3))
        response += average[:, :, e, None, None] * score
    advantage = total[:, 0] - total[:, 1]
    np.testing.assert_allclose(advantage[2], 0.0, rtol=0, atol=1.0e-12)
    gain = response[3, 2] - response[3, 3]
    ok = (
        total[3, 2] - total[3, 3] >= 0.01 - 1.0e-12
        and min(gain[:, 0]) >= 0.0025 - 1.0e-12
        and min(gain[:, 14]) >= -1.0e-12
    )
    return {
        "total": total,
        "restore": restore,
        "calls": calls,
        "response": response,
        "weights": weights,
        "route": a,
        "advantage": advantage,
        "historyValue": np.array(advantage[3] >= 0.001 - 1.0e-12),
        "candidate": np.array(ok),
        "gain": gain,
    }


def report():
    if LOCK != PINS[7650]:
        raise ValueError("Changed decisions")
    return {
        "run": 7651,
        "registration": p.REG,
        "sources": [PINS[7644], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "By persistence, old and current state, policy. Total and response average the regimes for each persistence. Bounds assume known fault probabilities and conditionally fixed expected cost.",
    }, evaluate(
        io.load(p.recent.src.file(7644, "policy"), PINS[7644]), io.load(p.DEST, LOCK)
    )


if __name__ == "__main__":
    io.save(DEST, *report())
