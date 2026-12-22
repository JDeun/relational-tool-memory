"""R7585. Fixed audit budget, hidden fallback, and a reliability reversal."""

import numpy as np
import rtm_repair_memoaudit_score as prior
import rtm_repair_memosigned_policy as p

io, PINS, src = p.io, p.PINS, p.src
DEST = src.file(7585, "score")
LOCK = "cf851b6819f1b9812052a17b3c86c5eb45e375ac06aa5143f7ca692ae4e4059d"
COMMIT = "3c08746d6d71203f423f4bdb1f74cdd156ea539b"
DEN = 256 * prior.DEN


def compare(z):
    if not np.array_equal(z["methods"], p.METHODS):
        raise ValueError("Changed methods")
    result = prior.evaluate(dict(z, methods=prior.p.METHODS))
    counts = prior.integrate(z["paths"], z["rates"])[0].sum((1, 2))
    stable = counts[:, 0, [0, 5]]
    reverse = counts[:, 1, [0, 5]]
    hidden = counts[:, 0, 4]
    np.testing.assert_array_equal(hidden, counts[:, 1, 4])
    diff = stable - reverse
    exposed = stable + reverse - 2 * hidden[:, None]
    reduced = (
        (abs(exposed[:, 0]) <= DEN // 200)
        & (abs(exposed[:, 0]) < abs(exposed[:, 1]))
        & (diff[:, 0] > 0)
    )
    sign = z["paths"].copy()
    sign[:] = z["paths"][..., [0, 2, 1], :]
    opposite = prior.integrate(sign, z["rates"])[0].sum((1, 2))
    np.testing.assert_array_equal(opposite, counts[:, ::-1])
    safe = (counts[:, 1, 0] - hidden) >= -DEN // 200
    cut = np.array([4, 4, 4, 1, 1, 4, 4]) * (DEN // 200)
    passed = (
        (result["adjusted"] <= 0.05)
        & (result["language"] > 0).all(1)
        & (result["paired"].sum(1) >= cut)
        & safe[:, None]
    )
    return dict(
        result,
        passed=passed,
        safe=safe,
        exposure=exposed / (2 * DEN),
        direction=diff / (2 * DEN),
        reduced=reduced,
    )


def evaluate(z):
    result = compare(z)
    v = z["votes"]
    x = p.choose(z["margin"])
    if not np.array_equal(
        v,
        np.where(
            z["use"][..., None, None, None, None, None],
            x,
            np.array([1, -1])[:, None, None, None, None],
        ),
    ):
        raise ValueError("Changed source routing")
    key = np.where(
        np.eye(2, dtype=bool)[:, :, None, None], [1, -1], np.array([1, -1])[:, None]
    )
    total = (1 + v * key[..., None, None, None]).mean((1, 2, 3, 4, 5, 6)) / 2
    fn = p.functions(x)
    acc = (1 + fn * np.array([1, -1])[:, None, None, None]).mean((1, 2, 3)) / 2
    np.testing.assert_array_equal(acc[:, 0], acc[:, 3])
    np.testing.assert_array_equal(total[:, 0], total[:, 3])
    return dict(result, function=acc, routed=total)


def report():
    if LOCK != PINS[7584]:
        raise ValueError("Changed choices")
    return {
        "run": 7585,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Expected and conflict by model, stable/reversed, method. Exposure and direction for signed then original feedback. Function and routed by model, state, sign, neural readings plus full and off.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
