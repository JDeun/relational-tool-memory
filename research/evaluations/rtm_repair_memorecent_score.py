"""R7648. Integrate both historical epochs, true state, verification branch and response."""

import numpy as np
import rtm_repair_memorecent_policy as p

io, PINS = p.io, p.PINS
LOCK = "048f9c37fb0dfdaff57f9d3986f29bac85b54a4660b0982b2b3aa292e273850f"
COMMIT = "c9c0d42ea30953673bd1d77795a3039a16365963"
DEST = p.file(7648, "score")


def odds(z):
    h, w = p.histories()
    np.testing.assert_array_equal(z["history"], h)
    np.testing.assert_array_equal(z["historyMass"], w)
    np.testing.assert_array_equal(z["preferMismatch"], p.decide(h))
    np.testing.assert_array_equal(z["mass"], p.MASS)
    # Integral until the last normalization. 2 * 80**8 fits in int64.
    a = (w @ z["preferMismatch"].transpose(2, 0, 1).astype(np.int64) @ w.T).transpose(
        1, 2, 0
    ) / (2 * 80**8)
    oracle = np.array([1.0, 0.0, 0.5])
    v = np.empty((3, 3, 9, 2))
    v[:, :, :5, 1] = a
    v[:, :, 5:8, 1] = [0.25, 1.0, 0.0]
    v[:, :, 8, 1] = oracle
    v[..., 0] = (1 - v[..., 1]) / 3
    if v.min() < 0 or v.max() > 1:
        raise ValueError("Invalid branch probability")
    return v


def transitions(z):
    route = odds(z)
    mass = np.zeros((3, 3, 9, 4))
    calls = np.zeros((3, 3, 9))
    for e, side in np.ndindex(4, 2):
        flag = 2 >> side
        more = route[..., int(bool(e & flag))]
        weight = z["mass"][None, :, e, None] / 160
        mass[..., 0] += weight * more
        mass[..., e & ~flag] += weight * (1 - more)
        calls += weight * (1 + more)
    np.testing.assert_allclose(mass.sum(-1), 1, rtol=0, atol=1.0e-12)
    np.testing.assert_allclose(calls, 1.25, rtol=0, atol=1.0e-12)
    return mass, calls, route


def evaluate(x, z):
    mass, calls, route = transitions(z)
    target = np.array(
        [
            1 - 2 * (a ^ b ^ l ^ r)
            for _, l, r in np.ndindex(2, 2, 2)
            for a, b in np.ndindex(2, 2)
        ]
    ).reshape(8, 4)
    vote = x["vote"]
    if vote.shape != (2, 64, 8, 4, 17) or not np.isin(vote, (-1, 0, 1)).all():
        raise ValueError("Invalid captures")
    by_error = []
    for e in range(4):
        seen = vote[:, :, :, np.arange(4) ^ e, :]
        by_error.append(
            ((1 + seen * target[None, None, :, :, None]) / 2).mean((1, 2, 3))
        )
    response = np.einsum("abse,emk->absmk", mass, np.stack(by_error))
    restore = mass[..., 0]
    np.testing.assert_allclose(restore[:, 2], 0.8125, rtol=0, atol=1.0e-12)
    if (restore > restore[..., 8:9] + 1.0e-12).any():
        raise ValueError("Exceeded conditional bound")
    weights = np.array([[3, 1, 0], [1, 3, 0], [0, 0, 0]]) / 8
    total = np.einsum("ij,ijs->s", weights, restore)
    metric = np.einsum("ij,ijsmk->smk", weights, response)
    reversal = (restore[0, 1] + restore[1, 0]) / 2
    gain = metric[0] - metric[5]
    checks = np.array(
        [
            total[0] - total[1],
            total[0] - total[2],
            total[0] - total[5],
            *gain[:, 0],
            reversal[0] - reversal[5],
            *gain[:, 14],
        ]
    )
    required = np.array([0.001, 0.001, 0.01, 0.0025, 0.0025, 0.0, 0.0, 0.0])
    return {
        "restore": restore,
        "calls": calls,
        "response": response,
        "weights": weights,
        "route": route,
        "errors": mass,
        "total": total,
        "metric": metric,
        "reversal": reversal,
        "gain": gain,
        "checks": checks,
        "required": required,
        "passed": np.array((checks + 1.0e-12 >= required).all()),
    }


def report():
    if LOCK != PINS[7647]:
        raise ValueError("Unexpected decision rule")
    return {
        "run": 7648,
        "registration": p.REG,
        "sources": [PINS[7644], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Old regime, recent and current regime, policy, then backbone and reading for responses. Weighted marginal assumes a regime reversal in one quarter of cases. Constant 1.25 expected calls for each policy.",
    }, evaluate(io.load(p.src.file(7644, "policy"), PINS[7644]), io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
