"""R7454. Enumerate 4,096 latent states per quartet, before any interventions."""

import numpy as np
import rtm_repair_memoinfluence_policy as p
from rtm_repair_memorecheck_score import probabilities, weights

io, PINS = p.io, p.PINS
DEST = p.file(7454, "score")
LOCK = "260a195e1c4a32dc9d7179a527ef8e4c05cc25b5645dd58887419bd50573ca0a"
COMMIT = "79c39d852f199f565e26d5e35b143a86df2cbefc"


def allocate(change, similarity):
    # change: state, four items, model, language, method. Comparison only inside the quartet.
    strong = change == change.max(1, keepdims=True)
    weak = change == change.min(1, keepdims=True)
    base = weights(similarity)[..., 0, None, None, None]
    return np.stack(
        (
            strong / strong.sum(1, keepdims=True),
            np.full(change.shape, 0.25),
            np.broadcast_to(base, change.shape),
            weak / weak.sum(1, keepdims=True),
        ),
        axis=-1,
    )


def group(z, g, t, x, y, mass):
    a, b = t ^ x, t ^ y
    rows = g[None, :]
    read = z["read"].transpose(1, 3, 4, 0, 2, 5)
    ignore = z["ignore"].transpose(1, 3, 0, 2, 4)
    observed = read[rows, a, b]
    probe = ignore[rows, b]
    share = allocate(abs(observed - probe), z["sim"][rows, a, b])
    # Truth and old error indicators enter only after the allocation.
    sign = (1 - 2 * t)[..., None, None, None]
    keep = (1 + observed * sign) / 2
    drop = (1 + probe * sign) / 2
    gain = (read[rows, t, b] - observed) * sign / 2
    hit = (share * x[..., None, None, None, None]).sum(1)
    corrected = keep.mean(1)[..., None] + (share * gain[..., None]).mean(1)
    rates = np.concatenate(
        (corrected, keep.mean(1)[..., None], drop.mean(1)[..., None]), -1
    )
    return tuple(
        np.einsum("de,emkr->dmkr", mass, block.mean(2)) for block in (hit, rates)
    )


def judge(rates, bars, passed):
    primary = rates[:, :, :, 0]
    gains = primary[..., :1] - primary[..., 1:3]
    mean = gains.mean(0)
    omitted = (mean.sum(0) - mean) / 7
    return (
        passed[:, None]
        & (mean.mean(0) >= bars[:2] - 1e-12)
        & (gains.mean(1).min(0) >= -bars[2] - 1e-12)
        & (omitted.min(0) > 1e-12)
    )


def evaluate(z):
    if not np.array_equal(z["groups"], np.arange(32).reshape(4, 8).T):
        raise ValueError("Expected eight fixed quartets")
    t, x, y, law = probabilities(z["env"])
    states = np.indices((8,) * 4).reshape(4, -1).T
    mass = law[:, states].prod(-1)
    np.testing.assert_allclose(mass.sum(1), 1.0, atol=1e-12, rtol=0)
    results = [group(z, g, t[states], x[states], y[states], mass) for g in z["groups"]]
    hit, rate = [np.stack(part, axis=1) for part in zip(*results, strict=True)]
    return {"hit": hit, "rate": rate, "valid": judge(rate, z["bars"], z["passed"])}


def report():
    if LOCK != PINS[7453]:
        raise ValueError("Changed predictions")
    return {
        "run": 7454,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Environment, group, model, method, policy. Largest choice change, uniform, low similarity, smallest change, keep both, ignore past. Hit measures old errors per recheck. Average after separate language-specific allocations.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
