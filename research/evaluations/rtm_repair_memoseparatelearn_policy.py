"""R7963. Cross-fit the value of checking an earlier rather than a later record."""

import numpy as np
import rtm_repair_memoseparatecheck_policy as parent
from rtm_repair_memointent_policy import sign
from rtm_repair_memoseparatecheck_score import _collisions

io, PINS, src = parent.io, parent.PINS, parent.src
REG = "1179ad866dbd618432e323e4cac09fbb96b41435"


def file(n, label):
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoseparatelearn-{label}.json"
    )


DEST = file(7963, "policy")
NAMES = (
    "learned",
    "random",
    "impact x risk",
    "magnitude only",
    "ridge learned",
    "ridge magnitude only",
)


def inputs(d, z):
    m = z["margins"]
    if m.shape != (2, 3, 64, 2, 2, 2, 17) or not np.isfinite(m).all():
        raise ValueError("Unexpected reader margins")
    np.testing.assert_array_equal(sign(m), z["vote"])
    np.testing.assert_array_equal(d["profiles"], src.TRUST)
    # Preserve sign. Contributions from the joint channel remain in both masks.
    key = d["testKey"][..., 0, :, :]
    coef = z["coef"].reshape(3, 3, 19)
    scale = np.column_stack((np.ones(3), 1 - 2 * np.asarray(src.TRUST)))
    terms = np.einsum("...ij,kij,pk->p...i", key, coef, scale, optimize=True)
    for model in m:
        np.testing.assert_allclose(terms.sum(-1), model[..., 8], atol=1e-12, rtol=0)
    internal = np.concatenate((m[..., :1], m[..., :1] - m[..., 14:16]), -1)
    direct = np.concatenate((m[0, ..., 8:9], terms[..., :2]), -1)
    return np.concatenate((internal, direct[None]), 0), np.concatenate(
        (z["vote"][..., 0], z["vote"][:1, ..., 8]), 0
    )


def policy(d, z, a):
    from rtm_repair_memoseparatelearn_fit import fit

    np.testing.assert_array_equal(a["rates"], parent.RATES)
    np.testing.assert_array_equal(z["rates"], parent.RATES)
    m, v = inputs(d, z)
    local, weights = zip(*(fit(x, y) for x, y in zip(m, v, strict=True)), strict=True)
    choices = np.ones((2, 169, 64, 2, 2, 2, 6), dtype=np.int8)
    choices[..., 2] = a["choice"][..., 0]
    choices[..., 4:6] = local[2]
    for r in (0, 1):
        choices[r, ..., 0] = local[r][..., 0]
        choices[r, ..., 3] = local[r][..., 1]
    _collisions(d, choices)
    coef = np.stack(weights)
    if (
        coef.shape != (3, 4, 2, 14)
        or not np.isfinite(coef).all()
        or np.any(coef[:, :, 1, 8:] != 0)
    ):
        raise ValueError("Invalid raw coefficients")
    return {
        "choice": choices,
        "weights": coef,
        "profile": a["profile"],
        "rates": a["rates"],
    }


def report():
    return {
        "run": 7963,
        "registration": REG,
        "sources": [PINS[n] for n in (7945, 7948, 7951)],
        "policies": NAMES,
        "layout": "Four consecutive held-out blocks of 16 tools. Coefficients by reader (Qwen, Gemma, ridge), block, full or magnitude-only, intercept plus 13 slopes in original units. Choice axes follow R7951 with six rules. Development only.",
    }, policy(
        io.load(src.DEST, PINS[7945]),
        io.load(src.file(7948, "policy"), PINS[7948]),
        io.load(parent.DEST, PINS[7951]),
    )


if __name__ == "__main__":
    io.save(DEST, *report())
