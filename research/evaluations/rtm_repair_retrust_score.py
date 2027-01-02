"""R6690. Error calibration and post-change recovery from sealed decisions."""

import numpy as np
import rtm_repair_retrust_predict as predict
from rtm_repair_drift_score import edge

search = predict.search
io = search.io
PINS = search.PINS
FREEZE = "9774483abf136e35eddfd8527fcff7f3a3ff9390"
DEST = search.file(6690, "score")


def transitions(p, square):
    if (
        p.shape != (4, 4, 2, 32, 720, 2)
        or p.shape != square.shape
        or not np.isfinite(p).all()
        or not np.isfinite(square).all()
    ):
        raise ValueError("Missing forecasts")
    focus = (np.arange(32) % 2)[None, None, :, None, None]
    q = np.take_along_axis(p[:, 1], focus, axis=-1)[..., 0]
    per = np.take_along_axis(square[:, 1], focus, axis=-1)[..., 0]
    switch = []
    for t, direction in ((240, 1), (480, -1)):
        mask = direction * (q - 0.5) > 0
        crossed = mask[..., t : t + 240]
        missing = ~crossed.any(-1)
        delay = np.where(missing, 240, crossed.argmax(-1))
        switch.append(
            np.stack(
                [per[..., t : t + 48].mean(-1), delay, missing, mask[..., t - 1]], -1
            )
        )
    return np.stack(switch, 1)


def report():
    a = io.load(search.file(6688, "stream"), PINS[6688])
    y = io.load(predict.DEST, PINS[6689])
    p = y["p"]
    signs = y["action"]
    if signs.shape != (2, 6, 4, 2, 32, 720) or not np.isin(signs, [-1, 0, 1]).all():
        raise ValueError("Unsealed decision layout")

    def old(n, label):
        return io.load(
            io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-{label}.json", PINS[n]
        )

    mass = old(6441, "source-mass")
    topic = old(6596, "replica-score")["topic"].astype(int)
    coeff = np.stack(
        [edge(mass, h, topic[t]) for h, t in zip(a["clean"], a["ticket"], strict=True)]
    )
    reward = 0.61375 + 0.21375 * (signs * coeff).mean(-1)
    square = (p - a["damage"]) ** 2
    brier = square.mean((-1, -2))
    switch = transitions(p, square)
    return {
        "run": 6690,
        "registration": search.REG,
        "selection": predict.stream.SELECTION,
        "freeze": FREEZE,
        "sources": [PINS[k] for k in (6441, 6596, 6688, 6689)],
        "layout": "Brier by estimator, scenario, population and path averaged over both sources before current checks. Switch by estimator, onset or recovery, population, path, metric (first 48 focal Brier, lag capped at 240, failure, already above or below threshold at previous step). Reward by model, rule, scenario, population and path. All index the same paid observations.",
    }, {"brier": brier, "switch": switch, "action": signs, "reward": reward}


if __name__ == "__main__":
    io.save(DEST, *report())
