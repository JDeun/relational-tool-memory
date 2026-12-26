"""R7969. Freeze transfer votes and one-call policies without test fitting."""

import numpy as np
import rtm_repair_memoseparate_policy as old
import rtm_repair_memoseparatelearn_fit as learn
import rtm_repair_memoseparatelearn_policy as alloc
import rtm_repair_memotransfercheck_data as src
from rtm_repair_memoseparatecheck_score import _collisions

io, PINS = src.io, src.PINS
DEST = src.file(7969, "policy")
METHODS = (
    *old.METHODS[:10],
    "ridge neutral",
    "ridge drop old",
    "ridge drop recent",
    "ridge drop joint",
    *old.METHODS[14:],
)
POLICIES = alloc.NAMES


def fixed(raw, prior):
    keys = {
        k
        for k in prior
        if k == "params"
        or k.startswith(
            tuple(
                t + "_"
                for t in (
                    "internal",
                    "external",
                    "constant",
                    "early",
                    "unpaired",
                    "wide",
                    "statewide",
                )
            )
        )
    }
    if len(keys) != 31 or any(
        k in raw for k in ("trainError", "loss", "trainTime", "trainBaseTime")
    ):
        raise ValueError("Unexpected archive")
    for key in keys:
        np.testing.assert_array_equal(raw[key], prior[key], err_msg=key)
    return old.validate(raw, frozen=True)


def allocate(d, x):
    coeff = d["weights"]
    if (
        coeff.shape != (3, 2, 14)
        or not np.isfinite(coeff).all()
        or coeff[:, 1, 8:].any()
    ):
        raise ValueError("Invalid allocator")
    info, _ = alloc.inputs(d, x)
    i, j = np.indices((13, 13)).reshape(2, -1)
    profile = np.where(i - j >= 2, 0, np.where(j - i >= 2, 2, 1))
    choice = np.ones((2, 169, 64, 2, 2, 2, 6), np.int8)
    for reader, m in enumerate(info):
        design = learn._features(m[profile], i, j)
        w = coeff[reader]
        advantage = design @ w[:, 1:].T + w[:, 0]
        if not np.isfinite(advantage).all():
            raise ValueError("Nonfinite transfer")
        action = 1 + old.sign(advantage)
        if reader == 2:
            choice[..., 4:] = action
        else:
            choice[reader, ..., 0] = action[..., 0]
            choice[reader, ..., 3] = action[..., 1]
            choice[reader, ..., 2] = alloc.parent.tickets(
                design[..., 5], design[..., 6]
            )
    _collisions(d, choice)
    return {"profile": profile, "choice": choice}


def readers(d, raw, prior):
    if len(raw) != 2 or len(prior) != 2:
        raise ValueError("Need both archives")
    coef, ridge = old.base.controls(d, d["coef"])
    key = d["testKey"][..., 0, :, :]
    blocks = []
    for e, f in src.TRUST:
        layer = (np.array([1, 1 - 2 * e, 1 - 2 * f]) @ coef.reshape(3, 57)).reshape(
            3, 19
        )
        blocks.append((key * layer).sum(-1))
    parts = np.stack(blocks)
    np.testing.assert_allclose(parts.sum(-1), ridge[..., 0], atol=1e-12, rtol=0)
    direct_neutral = np.broadcast_to(ridge[1:2], ridge.shape)
    rows = []
    for r, b in zip(raw, prior, strict=True):
        main, drop = fixed(r, b)
        neutral = np.broadcast_to(main[1:2, ..., :1], ridge.shape)
        rows.append(
            np.concatenate(
                (main, ridge, neutral, direct_neutral, ridge - parts, drop), -1
            )
        )
    margins = np.stack(rows)
    x = {
        "margins": margins,
        "vote": old.sign(margins),
        "rates": old.RATES,
        "mix": old.mix(),
        "coef": coef,
    }
    _collisions(d, x["vote"])
    return x


def policy(d, raw, prior):
    x = readers(d, raw, prior)
    return {**x, **allocate(d, x)}


def report():
    raw = [
        io.load(src.file(7967 + i, m), PINS[7967 + i]) for i, m in enumerate(src.MODELS)
    ]
    prior = [
        io.load(src.baseline.file(7946 + i, m), PINS[7946 + i])
        for i, m in enumerate(src.MODELS)
    ]
    return {
        "run": 7969,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7946, 7947, 7966, 7967, 7968)],
        "methods": METHODS,
        "policies": POLICIES,
        "layout": "Seventeen signed reads and six two-ticket allocations. Keep both positions and the original trust. R7966 coefficients only, no fitting on this panel.",
    }, policy(io.load(src.DEST, PINS[7966]), raw, prior)


if __name__ == "__main__":
    io.save(DEST, *report())
