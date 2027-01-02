"""R8846. Compare sparse and continuous monitoring with a fixed probe count."""

import numpy as np
import rtm_repair_memodaycadence_data as data
from rtm_repair_memodaystopflip_score import score

SEED = 884401


def changes(a, b, signals):
    per = (a[:, 3] - b[:, 3]) / 1024
    sample = np.random.default_rng(SEED).integers(64, size=(4096, 64))
    ci = np.quantile(per[:, sample].mean(-1), [0.025, 0.975], axis=-1).T
    counts = np.stack([(signal >= 0).sum((1, 2)) for signal in signals], axis=-1)
    old, new = counts[0]
    return {
        "monitorCount": counts,
        "extraDelta": per.mean(1),
        "extraCI": ci,
        "efficient": np.asarray(old > 0 and 10 * new <= 7 * old and ci[0, 0] > 0),
    }


def report():
    lock, truth = data.read(8844), data.read(8845)
    candidate = score(lock, truth, SEED)
    continuous = score({"choice": lock["continuousChoice"]}, truth, SEED)
    np.testing.assert_array_equal(
        lock["continuousChoice"][:, :2], lock["choice"][:, :2]
    )
    np.testing.assert_array_equal(lock["continuousCalls"].sum(-1), 3)
    np.testing.assert_array_equal(lock["calls"].sum(-1), 3)
    diff = changes(
        candidate["hits"],
        continuous["hits"],
        (lock["continuousSignal"], lock["signal"]),
    )
    return {
        "run": 8846,
        "registration": data.REG,
        "sources": [data.PINS[8844], data.PINS[8845]],
        "seed": SEED,
        "layout": "Same gates as R8841, sparse routing. Continuous hits by condition, strategy and stream. Additional gain and CI of sparse vs continuous recovery, per full stream. Monitor counts order continuous then sparse. All displaced calls were reallocated.",
    }, {
        **candidate,
        "continuousHits": continuous["hits"],
        "continuousEarly": continuous["early"],
        **diff,
    }


if __name__ == "__main__":
    data.io.save(data.file(8846, "score"), *report())
