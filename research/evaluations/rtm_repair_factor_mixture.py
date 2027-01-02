"""R6437. Derive a label-free random read distribution under the design prior."""

import numpy as np
import rtm_repair_priority_score as priority

score = priority.score
direct = score.direct
io = priority.io
PINS = priority.PINS
REG = "31e76a8fe7135cc6469741644548b0e6a09bda27"


def file(n, tag):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-factor-{tag}.json"


DEST = file(6437, "mixture")


def randomize(delta):
    norm = np.abs(delta).sum()
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("No directional information to sample")
    return abs(delta) / norm, np.sign(delta).astype(np.int8)


def distribution(c, z, d, h, v):
    # Prior predictive weights only. No current text, live tool receipt,
    # held-out drift, model outputs, or empirical calibration labels.
    raw = direct.signed_mass(c, z) / z["weight"].sum()
    alt = raw[d["switch"]]
    result = np.zeros(len(v["part"]))
    prior = h["mass32"].mean(0)
    for j, mu in enumerate(h["mean32"]):
        pick = v["pick32"][j, 1]
        active = pick > 0
        ids = v["map32"][j, 1][active]
        if ids.min() < 0:
            raise ValueError("Missing reachable channel")
        mass = ((1 - mu) * raw[active] + mu * alt[active]) * pick[active, None]
        result += prior[j] * np.bincount(
            ids.ravel(), mass.ravel(), minlength=len(result)
        )
    return result


def report():
    inputs = (
        (6376, score.prior.channel.support.DEST),
        (6378, score.prior.channel.balance.mixed.DEST),
        (6407, direct.drift.DEST),
        (6408, direct.history.DEST),
        (6412, score.channel.DEST),
    )
    c, z, d, h, v = (io.load(path, PINS[n]) for n, path in inputs)
    delta = distribution(c, z, d, h, v)
    prob, orient = randomize(delta)
    part = v["part"].sum(-1)
    sign = np.where(abs(part) < 1e-14, 0, np.sign(part)).astype(np.int8)
    return {
        "run": 6437,
        "registration": REG,
        "sources": [PINS[n] for n, path in inputs],
        "layout": "Prior signed channel masses, probability of a random reference, reference orientation, observed-channel orientation. Sampling weights include no held ticket information.",
    }, {"delta": delta, "prob": prob, "orient": orient, "sign": sign, "pure": v["pure"]}


if __name__ == "__main__":
    io.save(DEST, *report())
