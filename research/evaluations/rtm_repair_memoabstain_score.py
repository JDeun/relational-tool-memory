"""R7519. Compare abstention with equal-usage random selection within each language."""

import numpy as np
import rtm_repair_memoabstain_policy as p

io, PINS = p.io, p.PINS
DEST = p.file(7519, "score")
LOCK = "abbb3ebdab50166cf7ebe123f924eea843b59bb18f90a66448af16b9ce5c9527"
COMMIT = "2a68f78de835ed08a33bfd225e8c5bdf3fb26272"


def evaluate(z):
    r, u, f, t = (z[k] for k in ("read", "use", "follow", "prob"))
    if (
        r.shape != (2, 32, 2, 2, 2, 2, 2, 3)
        or r.dtype.kind != "i"
        or not np.isin(r, (-1, 0, 1)).all()
        or u.shape != (2, 32, 2, 2, 2)
        or u.dtype.kind != "b"
        or f.dtype.kind != "b"
        or u.shape != f.shape
        or t.shape != u.shape
        or not np.isfinite(t).all()
        or ((t < 0) | (t > 1)).any()
        or not np.array_equal(t * 0.75 > 0.5, u)
        or (u & ~f).any()
    ):
        raise ValueError("Invalid assignment")
    axes = (1, 3, 4)
    counts = u.sum(axes)
    active = f.sum(axes)
    if not (active == 64).all():
        raise ValueError("Expected one choice per alias swap")
    random = f * (counts / 64)[:, None, :, None, None]
    weights = np.stack([u, np.zeros_like(u), f, random], -1)
    same = np.eye(2, dtype=bool)
    receipt = np.array([1, -1])[:, None]
    key = np.where(same[:, :, None, None], [1, -1], receipt)
    earned = (1 + r * key[..., None]) / 2
    keep = (1 + receipt * key) / 2
    gain = (earned - keep[..., None]).mean((5, 6))
    bylang = 0.75 + np.einsum("rilmkj,rilmka->rlja", gain, weights) / 128
    acc = bylang.mean(1)
    valid = (
        (acc[..., 0] - acc[..., 1] >= 0.01)
        & (acc[..., 0] - acc[..., 3] >= 0.01)
        & (acc[..., 0] > acc[..., 2])
        & (bylang[..., 0] >= 0.75).all(1)
    )
    # Leave precision undefined for zero selections. The zero counts are explicit.
    actual = (u & same).sum(axes)
    forecast = (u * t).sum(axes)
    return {
        "language": bylang,
        "accuracy": acc,
        "counts": counts,
        "valid": valid,
        "correctCount": actual,
        "predictedCount": forecast,
        "pointsOverCopy": np.einsum("rilmkj,rilmk->rlj", gain, u) * 4,
    }


def report():
    if LOCK != PINS[7518]:
        raise ValueError("Changed decisions")
    return {
        "run": 7519,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Backbone, reader (internal, trained direct, cosine), policy (abstain, always copy, follow original request estimate, equal usage random). Counts of selected source judgments before multiplying by the two slips and worlds.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
