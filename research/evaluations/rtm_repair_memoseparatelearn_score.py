"""R7964. Score held-out recheck choices using the R7952 intervention."""

import numpy as np
import rtm_repair_memoseparatecheck_score as check
import rtm_repair_memoseparatelearn_policy as p

io, PINS, src = p.io, p.PINS, p.src
LOCK = "ff2696ce777f8d736cbc47df4d4821fba1621a25c887d7f56f90a7198aa55505"
COMMIT = "042a3e055148ce612813d74aef040c93a7887aaf"
DEST = p.file(7964, "score")


def summarize(g):
    if g.shape != (2, 16, 5, 17, 7) or not np.isfinite(g).all():
        raise ValueError("Expected scores for six policies and no call")
    avg = g.mean(2)
    primary = avg[..., 0, :1]
    allocations = primary - avg[..., 0, 1:5]
    folds = allocations[..., 0].reshape(2, 4, 4).mean(-1)
    gain = allocations.mean(1)
    lead = (
        primary - np.concatenate((avg[..., check.DIRECT, 0], avg[..., 8, 4:5]), -1)
    ).mean(1)
    keep = (gain >= 0.005 - 1e-12).all(1) & ((folds > 1e-12).sum(1) >= 3)
    return {
        "groups": g,
        "summary": avg.mean(1),
        "gain": gain,
        "lead": lead,
        "folds": folds,
        "keep": keep,
        "directPass": (lead >= 0.02 - 1e-12).all(1),
    }


def evaluate(d, z, saved, x):
    def replay(first):
        return check.outcomes(
            d, z, {**x, "choice": x["choice"][..., [first, 1, 2, 3, 4]]}
        )

    main = replay(0)
    reduced = replay(5)
    np.testing.assert_allclose(main[..., 1:], reduced[..., 1:], atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        main[..., [1, 2, 5]], saved["groups"][..., [1, 0, 5]], atol=1e-12, rtol=0
    )
    np.testing.assert_array_equal(
        saved["returns"], d["runs"][:, :2, 1:].astype(np.int64)
    )
    return summarize(
        np.concatenate((main[..., :5], reduced[..., :1], main[..., 5:6]), -1)
    )


def report():
    if PINS[7963] != LOCK:
        raise ValueError("Changed held-out choices")
    return {
        "run": 7964,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7945, 7948, 7952, 7963)],
        "freeze": LOCK,
        "commit": COMMIT,
        "policies": (*p.NAMES, "skip"),
        "methods": check.METHODS,
        "layout": "Model, family, true rates, reader, allocation. Folds show primary minus random. Exploratory screen on dependent training sets, no p-values or adoption.",
    }, evaluate(
        io.load(src.DEST, PINS[7945]),
        io.load(src.file(7948, "policy"), PINS[7948]),
        io.load(p.parent.file(7952, "score"), PINS[7952]),
        io.load(p.DEST, LOCK),
    )


if __name__ == "__main__":
    io.save(DEST, *report())
