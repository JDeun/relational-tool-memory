"""R9685. Held-out utility test with separate calibration on each direct arm."""

import numpy as np
import rtm_repair_memodayutility_data as m
from rtm_repair_memodaytwinnative_score import contrasts


def evaluate(lock, truth, labels):
    ix = lock["key"]
    scores = lock["scores"]
    if (
        ix.shape != (len(truth), 3, 2, 4, 32)
        or not np.array_equal(ix[..., :2, :], ix[..., 2:, :])
        or scores.shape != (2, 11, len(lock["unique"]), 16, 16)
        or not np.isfinite(scores).all()
        or not np.isin(truth, (-1, 1)).all()
        or labels.shape != (16, 16, 2)
        or not np.isin(labels, (0, 1)).all()
    ):
        raise ValueError("Unaligned labels, scores or restoration")
    site = np.arange(32) % 16
    j = ix[..., 1, :]
    side = (truth[:, None] < 0).astype(int)
    table = ((scores[..., None] > 0) == labels).sum(-2, dtype=np.int8)
    hits = table[:, :, j, site, side]
    ctx = (hits[..., :16] + hits[..., 16:]).mean(-2).transpose(0, 3, 1, 2, 4)
    gain, ci = contrasts(ctx)
    fixed = (
        (gain[:, 1] >= 1)
        & (ci[:, 1, :, 0] > 0)
        & (gain[:, 0] >= -1)
        & (gain[:, 2] >= -1)
    )
    win = (gain[:, 0] >= 8) & (ci[:, 0, :, 0] > 0) & (gain[:, 1:] >= -1).all(1)
    distribution = np.zeros((2, 3, 5), np.int64)
    for i in (0, 1):
        for c in range(3):
            ticks = lock["ticks"][i, 0, j[:, c], site]
            distribution[i, c] = np.bincount(
                np.abs(ticks.astype(int) - 4).ravel(), minlength=5
            )
    return {
        "context": ctx,
        "mean": ctx.mean(-2).sum(-1),
        "gain": gain,
        "ci": ci,
        "restored": np.asarray(True),
        "better": fixed[:, 7:9].all(1),
        "internal": win[:, 1:7].all(1),
        "amount": distribution,
    }


def report():
    labels = m.prev.prev.focus.labels(m.read(9679)["index"]).reshape(16, 16, 2)
    return m.meta(
        9685,
        [9679, 9680, 9684],
        "Per model, copy condition and route. Utility minus each comparator. Magnitude counts pool sites and both twins.",
        seed=946101,
        arms=m.ARMS,
    ), evaluate(m.read(9684), m.read(9680)["truth"], labels)


if __name__ == "__main__":
    m.io.save(m.file(9685, "score"), *report())
