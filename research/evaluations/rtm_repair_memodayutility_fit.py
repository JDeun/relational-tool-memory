"""R9681. Estimate utility of each magnitude on the two previous panels only."""

import numpy as np
import rtm_repair_memodaytrustscale_data as train
import rtm_repair_memodayutility_data as m


def bins(prob):
    if not ((0 <= prob) & (prob <= 1)).all():
        raise ValueError("Invalid relevance")
    return np.searchsorted([0.25, 0.5, 0.75], prob, side="right")


def fit(scores, prob, labels):
    if (
        scores.shape != (2, 2, 7, 3, 9, 16, 16)
        or not np.isfinite(scores).all()
        or prob.shape != (2, 2, 16, 16)
        or labels.shape != (2, 16, 16, 2)
        or not np.isin(labels, (0, 1)).all()
    ):
        raise ValueError("Unexpected calibration panels")
    out = np.zeros((2, 7, 3, 4, 5, 2), np.int64)
    group = bins(prob)
    for j in (0, 1):
        selected = scores[:, :, :, :, 4 :: 1 - 2 * j] > 0
        for side in (0, 1):
            ok = selected == labels[:, None, None, None, None, :, :, j ^ side]
            for b in range(4):
                out[:, :, :, b, :, side] += (
                    ok & (group == b)[:, :, None, None, None]
                ).sum((0, -1, -2))
    return out


def report():
    labels = np.stack(
        [
            m.prev.prev.focus.labels(panel["index"]).reshape(16, 16, 2)
            for panel in (m.prev.read(9648), train.read(9658))
        ]
    )
    prob = np.stack([train.read(n)["prob"] for n in (9660, 9661)], axis=1)
    counts = fit(train.read(9662)["scores"], prob, labels)
    return m.meta(
        9681,
        [9648, 9658, 9660, 9661, 9662],
        "Training on two previously scored panels only. Model, path, bank, question relevance bin, magnitude, chosen versus other source. Both directions equally weighted.",
    ), {"counts": counts}


if __name__ == "__main__":
    m.io.save(m.file(9681, "fit"), *report())
