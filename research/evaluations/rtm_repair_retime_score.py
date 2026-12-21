"""R6698. Paired transfer of online reliability into internal and direct answers."""

import numpy as np
import rtm_repair_retime_policy as policy
from rtm_repair_drift_score import edge

src = policy.src
io = src.io
PINS = src.PINS
DEST = src.file(6698, "score")
METRICS = ("recovery", "loss", "accuracy", "priority")


def grade(choice, gate, slope, topic, first):
    if (
        choice.shape != (2, 2, 7, 4, 2, 48, 4, 2, 32)
        or gate.shape != (2, 4, 2, 48)
        or gate.dtype.kind != "b"
        or not gate[1].all()
        or not np.isin(choice, [-1, 0, 1]).all()
        or slope.shape != (48, 4, 2, 32)
        or not np.isfinite(slope).all()
        or not np.isin(np.stack((topic, first)), [0, 1]).all()
    ):
        raise ValueError("Invalid matched replay")
    want = 1 - 2 * np.stack([topic, topic, first, first]).astype(int)
    priority = 1 - 2 * topic.astype(int)
    blocks = []
    for mask in gate:
        selected = np.where(mask[..., None, None, None], choice, choice[:, :, :1])
        action = selected[:, :, :, :, 0]
        text = selected[:, :, :, :, 1]
        payoff = 0.61375 + 0.21375 * (action * slope).mean(4)
        intent = action == priority[:, None, None, None]
        good = text == want[..., None, None, None]
        loss = good[:, :, :1] & ~good
        blocks.append(
            np.stack([payoff, loss.mean(4), good.mean(4), intent.mean(4)], -1)
        )
    return np.stack(blocks, axis=1)


def report():
    p = io.load(policy.DEST, PINS[6697])
    clean = io.load(src.DEST, PINS[6693])["clean"]
    time = io.load(src.file(6694, "evidence"), PINS[6694])["time"]

    def old(n, label):
        return io.load(
            io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-{label}.json", PINS[n]
        )

    mass = old(6441, "source-mass")
    topic = old(6596, "replica-score")["topic"].astype(int)
    first = old(6598, "replica-harm")["literalGold"][:, 0].astype(int)
    sampled = np.take_along_axis(clean, time[None, ..., None], axis=3)
    coeff = np.stack([edge(mass, row, topic) for row in sampled]).transpose(3, 0, 1, 2)
    result = np.stack(
        [grade(p["choice"][j], p["active"][j], coeff, topic, first) for j in range(2)]
    )
    return {
        "run": 6698,
        "registration": src.REG,
        "freeze": PINS[6697],
        "sources": [PINS[n] for n in (6441, 6596, 6598, 6693, 6694, 6697)],
        "metrics": METRICS,
        "layout": "Model, seed, activation, trust rule, reader, style, condition, population, path and metric. Each metric averages 48 tickets. First two text questions require priority, last two require mention order. Recovery requests explicitly ask to consult prior results.",
    }, {"metric": result}


if __name__ == "__main__":
    io.save(DEST, *report())
