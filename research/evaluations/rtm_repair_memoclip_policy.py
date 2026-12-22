"""R7587. Freeze full and differential votes with and without a shared norm cap."""

import numpy as np
import rtm_repair_memosigned_policy as prior

io, PINS, src = prior.io, prior.PINS, prior.src
REG = "7e44ba596395dcf43a5321857863de3c304eb57b"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoclip-{label}.json"


DEST = file(7587, "policy")
METHODS = ("change", "limited change", "full", "limited full")


def grid(r):
    x = r["logits"][:, :, 0]
    y = r["clip"]
    if x.shape != (7, 3, 2, 1024, 2) or y.shape != x.shape:
        raise ValueError("Unexpected logits")
    full = prior.gap(
        np.stack([x, y], 2).reshape(7, 3, 2, 2, 32, 2, 2, 2, 2, 2, 2)
    ).transpose(4, 5, 6, 7, 8, 3, 0, 1, 2)
    off = prior.gap(r["off"].reshape(32, 2, 2, 2, 2, 2, 2))[..., None, None, None, None]
    return prior.choose(np.concatenate([full - off, full], -1))


def policy(raw):
    paths = prior.histories(prior.functions(np.stack([grid(r) for r in raw])))
    return {
        "paths": paths,
        "groups": np.arange(32).reshape(4, 8).T,
        "rates": prior.RATES,
        "methods": np.array(METHODS),
    }


def report():
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7582)]
    z = policy(raw)
    ref = io.load(prior.DEST, PINS[7584])
    np.testing.assert_array_equal(z["paths"][..., 0], ref["paths"][..., 0])
    return {
        "run": 7587,
        "registration": REG,
        "sources": [PINS[n] for n in (7582, 7583, 7584)],
        "layout": "R7584 observation order. Votes for signed vs limited under displacement then final logit decisions.",
    }, z


if __name__ == "__main__":
    io.save(DEST, *report())
