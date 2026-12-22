"""R7855. Require a reliability advantage as well as a strength advantage."""

import numpy as np
import rtm_repair_memopickrisk_policy as prior

src, io, PINS = prior.src, prior.io, prior.PINS
REG = "9bc21ab588dcef1325290185d28cd1e2383bee1b"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memopickguard-{label}.json"


DEST = file(7855, "policy")
NAMES = (
    "both",
    "recent four",
    "pooled",
    "gap",
    "strength adjusted",
    "reliability only",
    "learned",
    "forced",
    "direct",
)


def policy(x, table):
    a = x["strength"]
    estimate = table[..., [0, 2, 1, 0]]
    if (
        a.shape != (64, 2, 2, 2, 2)
        or not ((a >= 0) & (a <= 1)).all()
        or estimate.shape != (9, 5, 4)
    ):
        raise ValueError("Invalid confidence or estimates")
    q = prior.QUALITY
    law = prior.prior.audit.law
    past = np.stack([law(8, q), law(8, q[::-1])])
    mass = np.einsum(
        "riq,jq,kd->rdqijk", past, law(4, q), law(12, prior.DRIFT)
    ).reshape(2, 2, 5, -1)
    l = np.maximum(0.5, (13 - np.arange(13)) / 14)
    u, v = a.reshape(-1, 2).T
    probabilities = []
    for k, gap in enumerate([0, 0, 0, 0.1]):
        r = estimate[..., k, None]
        stronger = (2 * l - 1) * u[:, None, None, None] > (2 * r - 1) * v[
            :, None, None, None
        ] + 1e-12
        both = stronger & (l > r + gap + 1e-12)
        probabilities.append(both.reshape(len(u), -1) @ mass.swapaxes(-1, -2))
    older = (
        np.stack(probabilities, -1)
        .transpose(0, 2, 1, 3, 4)
        .reshape(2, 64, 2, 2, 2, 2, 5, 4)
        .clip(0, 1)
    )
    if (older[..., 0] > x["older"][..., :2].min(-1) + 1e-12).any() or (
        older[..., 3] > older[..., 0] + 1e-12
    ).any():
        raise ValueError("Inconsistent override")
    return {"older": older}


def report():
    return {
        "run": 7855,
        "registration": REG,
        "sources": [PINS[7852], PINS[7819]],
        "policies": NAMES,
        "layout": "R7852 audit layout. Override only if both reliability and strength-adjusted reliability favor earlier evidence.",
    }, policy(
        io.load(prior.DEST, PINS[7852]),
        io.load(prior.prior.DEST, PINS[7819])["estimates"],
    )


if __name__ == "__main__":
    io.save(DEST, *report())
