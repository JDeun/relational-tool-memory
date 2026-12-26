"""R7579. Separate direction-free response from source discrimination."""

import numpy as np
import rtm_repair_memoaudit_score as prior
import rtm_repair_memoveto_policy as p

io, PINS = p.io, p.PINS
DEST = p.file(7579, "score")
LOCK = "ed4c1ef52d594d16139de185b9de3aa7c05c6b5d54d2041e9dd061550fa7701f"
COMMIT = "0ecbb639f215f4fd43351da098330379117e1a0c"


def evaluate(z):
    if not np.array_equal(z["methods"], p.METHODS) or not np.array_equal(
        z["opposite"], z["paths"][..., 1][..., [0, 2, 1]]
    ):
        raise ValueError("Missing opposite sign")
    y = prior.evaluate(dict(z, methods=p.old.METHODS))
    v = z["paths"].copy()
    v[..., 1] = z["opposite"]
    opposite = prior.integrate(v, z["rates"])[0][..., 1].sum((1, 2)) / (256 * prior.DEN)
    expected = y["expected"]
    old = expected[..., 1]
    hidden = expected[..., 4]
    exposure = (old + opposite) / 2 - hidden
    direction = (old - opposite) / 2
    np.testing.assert_allclose(exposure + direction, old - hidden, atol=1e-14, rtol=0)
    # The reliability pair distribution is symmetric to swapping sources.
    np.testing.assert_allclose(opposite, old[:, ::-1], atol=1e-14, rtol=0)
    total = y["paired"].sum(1)
    cut = np.array([1, 1, 1, 1, 4, 4, 0]) * (256 * prior.DEN // 200)
    passed = (
        (y["adjusted"] <= 0.05)
        & (y["language"] > 0).all(1)
        & (total >= cut)
        & (total > 0)
        & (y["gain"][:, 1, None] >= -0.005)
    )
    return dict(
        y, passed=passed, opposite=opposite, exposure=exposure, direction=direction
    )


def report():
    if LOCK != PINS[7578]:
        raise ValueError("Changed choices")
    return {
        "run": 7579,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "R7578 order. Exposure and direction are computed on the old learned reader under stable and reversed reliability.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
