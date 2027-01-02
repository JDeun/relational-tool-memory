"""R7722. Freeze relation-only, selective, direct and distilled choices."""

import numpy as np
import rtm_repair_memochannel_policy as channel
import rtm_repair_memopolar_policy as polar
import rtm_repair_memoselective_data as src
from rtm_repair_memodisplay_policy import gap
from rtm_repair_memodisplay_score import target
from rtm_repair_memokernel_policy import features, fit

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(7722, "policy")
METHODS = (
    "relation",
    "original relation",
    "joint relation",
    "base difference",
    "sum",
    "left",
    "right",
    "off",
    "external relation",
    "external original relation",
    "bilinear",
    "numeric first",
    "all features",
    "side product",
    "episode",
    "combined",
    "selective",
    "external combined",
    "imitate",
    "train labels",
    *channel.METHODS[1:],
)


def design(signals):
    return features(signals).reshape(-1, 6, 6)[:, 3:, 3:].reshape(-1, 9)


def symmetric(r, k):
    g = gap(r["logits"][:, k : k + 4])
    return (g[:, 0] - g[:, 1] - g[:, 2] + g[:, 3]) / 4


def distilled(train, test):
    x = design(train["signals"])
    y = np.stack([symmetric(train, 16).ravel(), target().ravel()], 1)
    w = fit(x, y)
    return w.T.reshape(2, 3, 3), (design(test["signals"]) @ w).reshape(4, 1024, 2)


def policy(d, weights, old, raw):
    if any(len(p) != 2 for p in (weights, old, raw)):
        raise ValueError("Two backbones required")
    shared = []
    for r in raw:
        if (
            r["logits"].shape != (4, 29, 1024, 2)
            or r["restoreError"].shape != (12, 29)
            or r["restoreError"].any()
            or not np.isfinite(r["logits"]).all()
        ):
            raise ValueError("Invalid extended panel")
        shared.append(
            dict(r, logits=r["logits"][:, :25], restoreError=r["restoreError"][:, :25])
        )
    z = polar.policy(d, weights, shared)
    extra = np.stack([symmetric(r, 25) for r in raw])
    kernel, predicted = map(
        np.stack,
        zip(*(distilled(a, b) for a, b in zip(old, raw, strict=True)), strict=True),
    )
    direct = channel.policy(raw)["margin"][..., 1:]
    m = np.concatenate(
        [z["margins"][..., :17], extra[..., None], predicted, direct], -1
    )
    if not np.isfinite(m).all():
        raise ValueError("Nonfinite prediction")
    vote = np.where(abs(m) <= 1e-12, 0, np.sign(m)).astype(np.int8)
    evidence = np.stack([r["signals"] for r in raw])
    gate = abs(evidence[..., 3:].sum(-1)) < 0.5 * abs(evidence[..., :3].sum(-1))
    inactive = ~gate.any(-1)
    np.testing.assert_array_equal(m[..., 0][inactive], m[..., 16][inactive])
    both = gate.all(-1)
    np.testing.assert_array_equal(m[..., 15][both], m[..., 16][both])
    return {
        "margins": m,
        "vote": vote,
        "stats": z["stats"],
        "kernel": kernel,
        "gate": gate,
    }


def report():
    d = io.load(src.DEST, PINS[7719])
    weights = [
        io.load(src.base.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7672)
    ]
    old = [
        io.load(src.previous.file(n, m), PINS[n])
        for n, m in enumerate(src.MODELS, 7705)
    ]
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7720)]
    return {
        "run": 7722,
        "registration": REG,
        "sources": [PINS[n] for n in (7672, 7673, 7705, 7706, 7719, 7720, 7721)],
        "methods": METHODS,
        "layout": "Backbone, world, display, method. Only the previous panel trains kernels. Gate flags are per tool, based on its own evidence before saturation.",
    }, policy(d, weights, old, raw)


if __name__ == "__main__":
    io.save(DEST, *report())
