"""R7562. Reconstruct decisions using reader names and the independent R7544 code."""

import numpy as np
import rtm_repair_memoskip_verify as trial
import rtm_repair_memoskiptest_policy as p


def verify(x, z, y):
    labels = (
        "previous feedback",
        "feedback",
        "vector",
        "external",
        "direct",
        "disabled",
        "cosine",
    )
    for row in (z, y):
        np.testing.assert_array_equal(row["readers"], labels)
    names = list(x["methods"])
    view = {
        k: np.stack([x[k][..., names.index(l)] for l in (*labels, "off", "full")], -1)
        for k in ("margin", "paths")
    }
    out = trial.verify(view, z, y)
    usage = out["counts"].mean((2, 3))
    total = 1 - (2 + usage) / 3
    np.testing.assert_allclose(y["usage"], usage, rtol=0, atol=1e-12)
    np.testing.assert_allclose(y["totalReduction"], total, rtol=0, atol=1e-12)
    return dict(out, totalReduction=total)


def report():
    io, pins = p.io, p.PINS
    x = io.load(p.source.DEST, pins[7554])
    z = io.load(p.DEST, pins[7560])
    y = io.load(p.file(7561, "score"), pins[7561])
    return {
        "run": 7562,
        "registration": p.REG,
        "sources": [pins[n] for n in (7554, 7560, 7561)],
        "layout": "Repeat savings, budget controls and shared observations recomputed from the frozen predictions.",
    }, verify(x, z, y)


if __name__ == "__main__":
    p.io.save(p.file(7562, "verify"), *report())
