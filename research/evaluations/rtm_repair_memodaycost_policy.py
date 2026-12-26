"""R8389. Estimate the value of a second lookup before seeing any outcomes."""

import numpy as np
import rtm_repair_memodaypair_data as base

io, PINS, MODELS = base.io, base.PINS, base.MODELS
REG = "a256e5223b0d90401929df6c5672d4bef1a04c3c"
NAMES = ("policy", "score", "verify")
PREDICTORS = ("internal", "external", "direct", "oracle")
ARMS = (0, 1, 2, 9)
SEED = 838901


def file(n, label):
    if n not in range(8389, 8392) or label != NAMES[n - 8389]:
        raise ValueError("Unknown run")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaycost-{label}.json"


def read(n):
    if n not in range(8389, 8392):
        raise ValueError("Unknown run")
    return io.load(file(n, NAMES[n - 8389]), PINS[n])


def freeze(p, mass):
    """Price each possible first receipt, then assign matched panel rotations."""
    p, mass = np.asarray(p), np.asarray(mass)
    n = len(mass)
    if (
        n == 0
        or n % 4
        or mass.shape != (n, 4, 4)
        or p.shape != (2, n, 21, 4, 10, 4)
        or any(
            x.dtype.kind != "f" or not np.isfinite(x).all() or (x < 0).any()
            for x in (p, mass)
        )
    ):
        raise ValueError("Expected complete probability trees for four equal panels")
    np.testing.assert_allclose(p.sum(-1, dtype=float), 1, atol=2e-7, rtol=0)
    mass = mass.astype(np.float64, copy=False)
    total = mass.sum(-1, keepdims=True)
    np.testing.assert_allclose(total.sum(1), 1, atol=1e-12, rtol=0)
    conditional = np.divide(mass, total, out=np.zeros_like(mass), where=total > 0)

    forecast = np.take(p, ARMS, axis=-2).astype(np.float64, copy=False)
    one = forecast[:, :, 1:5]
    both = forecast[:, :, 5:].reshape(2, n, 4, 4, 4, 4, 4)
    # Evaluate retaining the first action and revising it under the same
    # possible second forecast. This allows inconsistent learned posteriors.
    previous = one.argmax(-1, keepdims=True)[:, :, :, None]
    retained = np.take_along_axis(both, previous, axis=-1)[..., 0]
    gain = (both.max(-1) - retained).mean(axis=4)
    value = (gain * conditional[None, ..., None]).sum(axis=3)
    uncertainty = 1 - one.max(-1).mean(axis=3)

    offset = np.random.default_rng(SEED).permutation(np.arange(n) % 4)
    fork = (offset + np.arange(4)[:, None]) % 4
    return {"value": value, "uncertainty": uncertainty, "fork": fork}


def report():
    tree = base.read(8386)
    if len(tree["mass"]) != 1024:
        raise ValueError("R8389 requires 1024 complete forecast trees")
    return {
        "run": 8389,
        "registration": REG,
        "sources": [PINS[8386]],
        "models": MODELS,
        "predictors": PREDICTORS,
        "arms": ARMS,
        "seeds": [SEED],
        "layout": "Model, history, possible first day code, predictor.",
        "value": (
            "Mean predicted top-one gain from revising the first decision under "
            "each two-receipt posterior. All predictors share the conditional "
            "second-receipt law. Unreachable first receipts have zero value."
        ),
        "uncertainty": "One minus mean target confidence after the first receipt.",
        "fork": (
            "Panel by history. Each panel contains 256 histories per fork. "
            "The four rotations assign each history once to each fork."
        ),
    }, freeze(tree["p"], tree["mass"])


if __name__ == "__main__":
    io.save(file(8389, "policy"), *report())
