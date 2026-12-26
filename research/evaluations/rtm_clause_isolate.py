"""R5987. Compare the two-write interaction to a fitted scalar multiple of the product."""

import numpy as np
import rtm_clause_decision as d

REG = "615689e35932dec1630e3a4f22bdf5cc646ab725"
DEST = d.file(5987, "isolate-plan")
ARMS = (
    "interaction",
    "additive",
    "joint",
    "approx",
    "product",
    "external",
    "linear",
    "always",
    "ignore",
)


def fit(interaction, product):
    if interaction.shape != (2, 192) or product.shape != interaction.shape:
        raise ValueError("Need the two histories for all 192 displays")
    z = product[:, :64].ravel()
    y = interaction[:, :64].ravel()
    norm = z @ z
    if norm <= 0 or not np.isfinite(norm):
        raise ValueError("No variation")
    slope = z @ y / norm
    return slope, slope * product


def one(v, i):
    interaction = v["interaction"][i]
    original = v["margins"][i]
    slope, approx = fit(interaction, original[4])
    raw = np.stack([interaction, v["unbound"][i], original[0], approx, *original[4:7]])
    plan = d.calibrated(raw)
    for k in ("margins", "scale", "validation", "decisions", "sender"):
        np.testing.assert_array_equal(plan[k][[2, 4, 5, 6]], v[k][i, [0, 4, 5, 6]])
    return {**plan, "slope": np.asarray(slope)}


def report():
    prev = d.io.load(d.DEST, d.PINS[5981])
    a, b = [one(prev, i) for i in range(2)]
    return {
        "run": 5987,
        "registration": REG,
        "source": d.PINS[5981],
        "models": d.feed.MODELS,
        "arms": ARMS,
        "axes": "R5981 layout. slope is shared over signs, from the first 64 training notices only.",
    }, {**{k: np.stack([a[k], b[k]]) for k in a}, "q": prev["q"]}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    d.io.save(DEST, *report())
