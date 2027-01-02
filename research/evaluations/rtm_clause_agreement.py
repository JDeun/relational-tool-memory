"""R5990. Hold direction fixed and estimate reliability using calibration quartets."""

import numpy as np
import rtm_clause_isolate as source

d = source.d
REG = "1eb48f3815b2edb1a929d252e473f53a7115c0fc"
DEST = d.file(5990, "agreement-plan")
ARMS = (
    "interactionSplit",
    "productSplit",
    "interactionPooled",
    "productPooled",
    "jointSplit",
    "interaction",
    "product",
    "joint",
    "ignore",
)


def estimate(margin, agree, calib, split):
    if (
        margin.shape != (2, 192)
        or agree.shape != (192,)
        or calib.shape != (32,)
        or not np.isfinite(margin).all()
    ):
        raise ValueError("One margin per orientation and notice")
    category = agree.astype(int) if split else np.zeros(192, dtype=int)
    selected = category[calib].reshape(8, 4)
    if np.any(selected != selected[:, :1]):
        raise ValueError("Memory agreement must be invariant to order")
    label = np.outer([1, -1], np.tile(d.SIGN, 8))
    signed = margin[:, calib] * label
    hit = ((signed > 0) + 0.5 * (signed == 0)).reshape(2, 8, 4).mean((0, 2))
    mask = selected[:, 0, None] == np.arange(2)
    count = mask.sum(0)
    reliability = np.maximum(0.5, (1 + hit @ mask) / (2 + count))
    direction = np.sign(margin)
    strength = reliability[category] - 0.5
    q = d.policy.Q
    prob = 0.5 + strength * direction[(q < 0.5).astype(int)] * abs(2 * q[:, None] - 1)
    return prob, count, reliability, hit


def one(v, raw, i):
    signs = np.sign(raw["axes"][i])
    agree = (signs[1] == signs[2]).all(-1)
    calib = np.argsort(d.feed.shuffle())[64:96]
    cur = v["margins"][i]
    result = [
        estimate(cur[j], agree, calib, split)
        for j, split in ((0, True), (4, True), (0, False), (4, False), (2, True))
    ]
    post, count, reliability, hit = map(np.stack, zip(*result, strict=True))
    sender = np.concatenate([post, v["sender"][i, [0, 4, 2, 8]]])
    prob = d.policy.states(sender)
    return {
        "agree": agree,
        "count": count,
        "reliability": reliability,
        "hit": hit,
        "sender": sender,
        "prob": prob,
        **d.policy.inspect(prob),
    }


def report():
    v = d.io.load(source.DEST, d.PINS[5987])
    raw = d.io.load(d.DEST, d.PINS[5981])
    a, b = [one(v, raw, i) for i in range(2)]
    return {
        "run": 5990,
        "registration": REG,
        "sources": [d.PINS[n] for n in (5981, 5987)],
        "arms": ARMS,
        "models": d.feed.MODELS,
        "axes": "count and reliability=model,first five arms,disagreement/agreement. Pooled uses column 0. Other arrays follow R5981.",
    }, {**{k: np.stack([a[k], b[k]]) for k in a}, "q": d.policy.Q}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    d.io.save(DEST, *report())
