"""R7663. Exact integration of source reliability, noisy rechecks and interventions."""

import numpy as np
import rtm_repair_memoconfirm_policy as p

io, PINS = p.io, p.PINS
LOCK = "41b9be15ba51fb344ec1b0f9ec977bf100ac49e22d48d8bf669a0290c2702c5a"
COMMIT = "69ae7cec687c06d1a5a658c2e469be2d14367000"
DEST = p.file(7663, "score")


def one_tool(z):
    for name, t in p.decisions().items():
        np.testing.assert_array_equal(z[name], t)
    h = z["historyMass"] / 100**4
    rho = z["switch"][:, None, None]
    current = 0.5 * ((1 - rho) * h + rho * h[::-1])
    # Conditional error pair, now-favored source and audits. Flatten 2 x 9 x 4.
    weights = (current[..., None] * z["risk"][None, :, None, :] / 100).reshape(
        len(rho), -1
    )
    state, k, error = np.indices((2, 9, 4)).reshape(3, -1)
    o = error >> 1
    r = error & 1
    pick = z["repeatChoice"][k]
    choice = np.stack(
        [
            pick,
            pick,
            pick,
            np.ones_like(pick),
            np.zeros_like(pick),
            np.full_like(pick, 0.5),
            1 - state,
        ],
        axis=-1,
    )
    miss = o[:, None] * (1 - choice) + r[:, None] * choice
    return weights, k, o ^ r, miss


def outcomes(z):
    w, k, conflict, miss = one_tool(z)
    i, j = np.indices((len(k), len(k)))
    prefer = 0.5 + 0.5 * (conflict[i] - conflict[j])
    left = np.repeat(prefer[..., None], 7, -1)
    left[..., 0] = z["checkLeft"][k[i], k[j], conflict[i], conflict[j]]
    left[..., 1] = 0.5
    # One source is overwritten by the trusted intervention, leaving at most one error.
    errors = np.zeros((len(k), len(k), 7, 4))
    errors[..., 1] = left * miss[j]
    errors[..., 2] = (1 - left) * miss[i]
    errors[..., 0] = 1 - errors[..., 1] - errors[..., 2]
    weight = w[:, :, None] * w[:, None, :]
    residual = np.einsum("rij,ijme->rme", weight, errors)
    calls = np.einsum("rij,ijm->rm", weight, 2 + left + (1 - left))
    np.testing.assert_allclose(residual.sum(-1), 1, rtol=0, atol=1.0e-12)
    np.testing.assert_allclose(calls, 3.0, rtol=0, atol=1.0e-12)
    np.testing.assert_allclose(residual[3, 0], residual[3, 5], atol=1.0e-12, rtol=0)
    np.testing.assert_allclose(residual[:, 3], residual[:, 4], atol=1.0e-12, rtol=0)
    if np.max(residual[..., 0] - residual[:, 6:7, 0]) > 1.0e-12:
        raise ValueError("Exceeded known-source bound")
    return residual, calls


def evaluate(x, z):
    residual, calls = outcomes(z)
    vote = x["vote"]
    if vote.shape != (2, 64, 8, 4, 18) or not np.isin(vote, (-1, 0, 1)).all():
        raise ValueError("Invalid predictions")
    target = np.array(
        [
            [1 - 2 * (l ^ r ^ x1 ^ x2) for x1, x2 in np.ndindex(2, 2)]
            for _, l, r in np.ndindex(2, 2, 2)
        ]
    )
    response = np.zeros((6, 7, 2, 18))
    for e in range(4):
        read = vote[:, :, :, np.arange(4) ^ e, :]
        score = ((1 + read * target[None, None, :, :, None]) / 2).mean((1, 2, 3))
        response += residual[:, :, e, None, None] * score
    restore = residual[..., 0]
    gain = response[1, 0] - response[1, 3]
    checks = np.array(
        [*(restore[1, 0] - restore[1, [2, 3, 4]]), *gain[:, 0], *gain[:, 14]]
    )
    required = np.array([0.001, 0.01, 0.01, 0.0025, 0.0025, 0.0, 0.0])
    return {
        "errors": residual,
        "calls": calls,
        "restore": restore,
        "response": response,
        "gain": gain,
        "checks": checks,
        "required": required,
        "passed": np.array((checks + 1.0e-12 >= required).all()),
    }


def report():
    if LOCK != PINS[7662]:
        raise ValueError("Changed decisions")
    return {
        "run": 7663,
        "registration": p.REG,
        "sources": [PINS[7659], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "By independent source reversal probability, decision rule, backbone and reading. Two cheap repeat calls and one trusted observation per case.",
    }, evaluate(io.load(p.src.file(7659, "policy"), PINS[7659]), io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
