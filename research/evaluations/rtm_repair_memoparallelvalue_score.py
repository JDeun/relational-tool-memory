"""R7928. Bayes risk and empirical fixed-reader accuracy are separate quantities."""

import numpy as np
import rtm_repair_memoparallelvalue_policy as p

io, PINS, src = p.io, p.PINS, p.src
LOCK = "bbede5b9de5b8043937acab8e308f066e8ec05b7270e0fa085cabf1491ffd7ab"
COMMIT = "b04799f0f8924f0338bacc02ccfc4ebf53d2e019"
DEST = p.file(7928, "score")


def evaluate(z, x):
    v = z["vote"]
    if v.shape != (2, 64, 2, 2, 2, 19) or not np.isin(v, [-1, 0, 1]).all():
        raise ValueError("Invalid votes")
    action = x["action"]
    choice = np.stack([action[..., 0, 0], action[..., 1, 1], action[..., 2, 0]], -1)
    if choice.shape != (5, 25, 5, 3) or action.min() < 0:
        raise ValueError("Invalid action shape")
    np.testing.assert_allclose(choice.sum(-1), 1, atol=1e-12, rtol=0)
    np.testing.assert_allclose(action.sum((-1, -2)), 1, atol=1e-12, rtol=0)
    first, last, check = np.broadcast_arrays(
        x["rates"][:, 0, None], x["rates"][:, 1, None], x["current"][None, :]
    )
    # Rechecks always occupy the last position, with the retained source first.
    u = np.stack([first, last, first], -1)
    w = np.stack([last, check, check], -1)
    a, b = x["cost"]
    prob = choice[None, ...] * x["prior"][:, None, :, None, None] / 5
    loss = np.einsum("sabrk,abk->sr", prob, a * u + b * w)
    calls = prob[..., 1:].sum((1, 2, 4))
    opt = np.diag(loss[:, :3])
    excess = loss - opt[:, None]
    if excess.min() < -1e-12:
        raise ArithmeticError("Posterior decisions not optimal")
    raw = v[..., 3].reshape(2, 16, 8, 2, 2).mean(2)
    groups = np.zeros((2, 16, 3, 5))
    for t, h, j in np.ndindex(2, 2, 2):
        rate = np.where(h == t, 1 - u, u) * np.where(j == t, 1 - w, w) / 2
        scores = (1 + (1 - 2 * t) * raw[:, :, h, j]) / 2
        groups += np.einsum("mf,sabrk,abk->mfsr", scores, prob, rate, optimize=True)
    return {
        "groups": groups,
        "summary": groups.mean(1),
        "loss": loss,
        "excess": excess,
        "value": excess[:, 0],
        "calls": calls,
    }


def report():
    if LOCK != PINS[7927]:
        raise ValueError("Changed posterior schedules")
    return {
        "run": 7928,
        "registration": p.REG,
        "sources": [PINS[7903], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Loss, calls and excess by true persistence and assumed policy. Value equals risk of omitting old history minus the minimum. Summary indexes model, true persistence and assumed policy for R7903 path 3.",
    }, evaluate(io.load(src.file(7903, "policy"), PINS[7903]), io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
