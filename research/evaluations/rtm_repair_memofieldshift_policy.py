"""R7819. Gate new reports by averaging stable and changing source models."""

import numpy as np
import rtm_repair_memofieldaudit_policy as audit

prior = audit.prior
io, PINS = prior.io, prior.PINS
QUALITY, DRIFT = audit.QUALITY, audit.DRIFT
REG = "279fa59171ebcd2c7719fbba624344c15c9f9ae1"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memofieldshift-{label}.json"


DEST = file(7819, "policy")
NAMES = (
    "combine",
    "pool",
    "recent",
    "always",
    "past",
    "shared",
    "separate",
    "recent majority",
)


def scores():
    # Likelihood of each observed success count on the same prior grid.
    q = np.arange(20, 41) / 40.0
    early = audit.law(8, q)
    recent = audit.law(4, q)
    joint = early[:, None] * recent[None]
    common = joint.mean(2)
    separate = early.mean(1)[:, None] * recent.mean(1)[None]
    shared = (joint * q).mean(2) / common
    fresh = np.broadcast_to((recent * q).sum(1) / recent.sum(1), common.shape)
    posterior = (common * shared + separate * fresh) / (common + separate)
    i, j = np.indices(common.shape)
    return np.stack(
        [
            posterior,
            (i + j + 1) / 14,
            (j + 1) / 6,
            np.ones_like(shared),
            (i + 1) / 10,
            shared,
            fresh,
            j >= 3,
        ],
        -1,
    )


def integrate(f):
    # The two source regimes change the frequency of a given history,
    # never the decision made for that history.
    q = QUALITY / 20
    early = np.stack([audit.law(8, q), audit.law(8, q[::-1])])
    recent = audit.law(4, q)
    masses = (early[:, :, None] * recent[None, None]).reshape(2, 45, 5)
    required = f[..., None] * np.maximum(1 - 2 * (np.arange(13) + 1) / 14, 0)
    out = []
    for col in scores().reshape(45, 8).T:
        idx = np.argsort(col)
        tail = masses[:, idx[::-1]].cumsum(1)[:, ::-1]
        loc = np.searchsorted(2 * col[idx] - 1 + 1e-12, required)
        tail = np.pad(tail, ((0, 0), (0, 1), (0, 0)))
        out.append(np.einsum("r...kq,kd->r...dq", tail[:, loc], audit.law(12, DRIFT)))
    return np.clip(np.stack(out, -1), 0.0, 1.0)


def policy(x):
    m = x["margins"]
    if m.shape != (2, 64, 2, 2, 3) or not np.isfinite(m).all():
        raise ValueError("Need three selectors")
    return {
        "accept": integrate(np.minimum(abs(m), 1)),
        "drift": DRIFT,
        "quality": QUALITY,
        "estimates": scores(),
    }


def report():
    return {
        "run": 7819,
        "registration": REG,
        "sources": [PINS[7810]],
        "methods": NAMES,
        "layout": "Regime (unchanged, previous quality reversed), model, tool, language, request, selector, drift, quality, policy. Estimates indexed by correct reports among 8 old and 4 recent, then policy. Always and recent majority encode binary decisions.",
    }, policy(io.load(prior.DEST, PINS[7810]))


if __name__ == "__main__":
    io.save(DEST, *report())
