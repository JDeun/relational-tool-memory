"""R7666. Infer whether a resolved conflict transfers to another tool."""

import numpy as np
import rtm_repair_memotransfer_policy as p

io, PINS = p.io, p.PINS
LOCK = "deb7a71bc23dc8dcb17f0a9d9bdc1a04383509a42e43e18e272d31eeda8b7aa0"
COMMIT = "69ae7cec687c06d1a5a658c2e469be2d14367000"
DEST = p.file(7666, "score")


def outcomes(z):
    follow = np.zeros((3, 3, 5))
    follow[..., 0] = (z["history"] @ z["follow"])[:, None]
    follow[..., 1] = 0.5
    follow[..., 2] = 1
    follow[..., 4] = [1.0, 0.5, 0.0]
    errors = np.zeros((3, 3, 5, 4))
    calls = np.zeros((3, 3, 5))
    both = np.zeros((3, 3, 5))
    conflict = z["conflict"]
    for left, right, chosen in np.ndindex(4, 4, 2):
        prob = z["checkLeft"][left, right]
        w = z["weight"][None, :, left, right, None] * (
            prob if chosen == 0 else 1 - prob
        )
        calls += w * 3
        checked, other = (left, right) if chosen == 0 else (right, left)
        if conflict[other]:
            if not conflict[checked] and np.any(w):
                raise ValueError("Unresolved priority error")
            same = z["repeatCorrect"][checked] == z["repeatCorrect"][other]
            restore = follow if same else 1 - follow
            both += w * restore
        else:
            restore = float(z["repeatCorrect"][other])
        errors[..., 0] += w * restore
        errors[..., 1 << chosen] += w * (1 - restore)
    np.testing.assert_allclose(errors.sum(-1), 1, rtol=0, atol=1.0e-12)
    np.testing.assert_allclose(calls, 3.0, rtol=0, atol=1.0e-12)
    np.testing.assert_allclose(
        errors[:, 1, :, 0], np.full((3, 5), errors[0, 1, 0, 0]), rtol=0, atol=1.0e-12
    )
    if np.max(errors[..., 0] - errors[:, :, 4:5, 0]) > 1.0e-12:
        raise ValueError("Exceeded conditional bound")
    return errors, calls, both / 0.39**2


def evaluate(x, z):
    residual, calls, both = outcomes(z)
    vote = x["vote"]
    if vote.shape != (2, 64, 8, 4, 18) or not np.isin(vote, (-1, 0, 1)).all():
        raise ValueError("Invalid decisions")
    target = np.array(
        [
            [1 - 2 * (l ^ r ^ x1 ^ x2) for x1, x2 in np.ndindex(2, 2)]
            for _, l, r in np.ndindex(2, 2, 2)
        ]
    )
    response = np.zeros((3, 3, 5, 2, 18))
    for e in range(4):
        read = vote[:, :, :, np.arange(4) ^ e, :]
        score = ((1 + read * target[None, None, :, :, None]) / 2).mean((1, 2, 3))
        response += residual[..., e, None, None] * score
    restore = residual[..., 0]
    i = np.arange(3)
    total = restore[i, i].mean(0)
    metric = response[i, i].mean(0)
    gain = metric[0] - metric[1]
    checks = np.array([*(total[0] - total[1:4]), *gain[:, 0], *gain[:, 14]])
    required = np.array([0.0025] * 3 + [0.0005] * 2 + [0.0] * 2)
    return {
        "restore": restore,
        "calls": calls,
        "response": response,
        "errors": residual,
        "doubleConflict": both,
        "total": total,
        "metric": metric,
        "gain": gain,
        "checks": checks,
        "required": required,
        "passed": np.array((checks + 1.0e-12 >= required).all()),
    }


def report():
    if LOCK != PINS[7665]:
        raise ValueError("Changed decisions")
    return {
        "run": 7666,
        "registration": p.REG,
        "sources": [PINS[7659], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Historical concordance, current concordance, decision rule, backbone and reading. Double conflict reports the conditional restoration of both records.",
    }, evaluate(
        io.load(p.prior.src.file(7659, "policy"), PINS[7659]), io.load(p.DEST, LOCK)
    )


if __name__ == "__main__":
    io.save(DEST, *report())
