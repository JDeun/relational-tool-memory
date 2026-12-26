"""R7654. Evaluate stable, reversed, and contaminated error histories."""

import numpy as np
import rtm_repair_memouniform_policy as p

io, PINS = p.io, p.PINS
LOCK = "b4bc244671abfe1083e7eabe3c1d6bd38a52af63b81f4cddd1e8541872cf9d8e"
COMMIT = "42bc86cbdf3e328de392c00db37948b244104a9f"
DEST = p.file(7654, "score")


def distribution():
    b = np.arange(21)
    return np.column_stack([40 + b, 20 - b, 20 - b, b]) / 80


def transitions(a, mass):
    result = np.zeros((*a.shape, 4))
    calls = np.zeros(a.shape)
    for error, bit in np.ndindex(4, 2):
        flag = 1 << bit
        weight = mass[:, error, None] / 2
        check = a if error & flag else (1 - a) / 3
        result[..., 0] += weight * check
        result[..., error & ~flag] += weight * (1 - check)
        calls += weight * (1 + check)
    np.testing.assert_allclose(calls, 1.25, rtol=0, atol=1.0e-12)
    np.testing.assert_allclose(result.sum(-1), 1, rtol=0, atol=1.0e-12)
    return result, calls


def integrate(action):
    if (
        action.shape != (256, 3)
        or not np.isfinite(action).all()
        or action.min() < 0
        or action.max() > 1
    ):
        raise ValueError("Invalid actions")
    mass = distribution()
    hist = mass[:, p.HISTORY]
    a = hist.prod(-1) @ action
    # Symmetric action. Force the first audit, leaving three independent draws.
    forced = []
    for i in range(4):
        per = np.moveaxis(action.reshape(4, 4, 4, 4, 3), i, 0)
        np.testing.assert_array_equal(per, action.reshape(per.shape))
        idx = p.HISTORY[:, 0] == i
        failed = hist[:, idx, 1:].prod(-1) @ action[idx]
        forced.append(transitions(failed, mass)[0][..., 0])
    residual, calls = transitions(np.broadcast_to(a[:, None], (21, 21, 3)), mass)
    return residual, calls, np.stack(forced, 1), a


def evaluate(x, z):
    residual, calls, forced, route = integrate(z["action"])
    restore = residual[..., 0]
    i = np.arange(21)
    diagonal = restore[i, i]
    if np.min(diagonal[:, 0] - diagonal[:, 2]) < -1.0e-12:
        raise ArithmeticError("Stable-regime loss")
    np.testing.assert_allclose(restore[:, 5], 0.8125, atol=1.0e-12, rtol=0)
    vote = x["vote"]
    if vote.shape != (2, 64, 8, 4, 17) or not np.isin(vote, (-1, 0, 1)).all():
        raise ValueError("Invalid predictions")
    target = np.array(
        [
            [1 - 2 * (l ^ r ^ x1 ^ x2) for x1, x2 in np.ndindex(2, 2)]
            for _, l, r in np.ndindex(2, 2, 2)
        ]
    )
    response = np.zeros((21, 3, 2, 17))
    for e in range(4):
        read = vote[:, :, :, np.arange(4) ^ e, :]
        score = ((1 + read * target[None, None, :, :, None]) / 2).mean((1, 2, 3))
        response += residual[i, i, :, e, None, None] * score
    total = diagonal.mean(0)
    gain = (response[:, 0] - response[:, 2]).mean(0)
    ok = (
        total[0] - total[2] >= 0.01 - 1.0e-12
        and min(gain[:, 0]) >= 0.0025 - 1.0e-12
        and min(gain[:, 14]) >= -1.0e-12
    )
    return {
        "restore": restore,
        "calls": calls,
        "forced": forced,
        "response": response,
        "route": route,
        "total": total,
        "gain": gain,
        "passed": np.array(ok),
    }


def report():
    if LOCK != PINS[7653]:
        raise ValueError("Changed policy")
    return {
        "run": 7654,
        "registration": p.REG,
        "sources": [PINS[7644], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Recent by current joint error probability in steps of 1/80, then method. Responses use equal regimes. Forced audits leave three correct current-distribution draws.",
    }, evaluate(
        io.load(p.prior.recent.src.file(7644, "policy"), PINS[7644]),
        io.load(p.DEST, LOCK),
    )


if __name__ == "__main__":
    io.save(DEST, *report())
