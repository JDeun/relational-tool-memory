"""R9363. Evaluate a frozen calibration table before changing the reader."""

import numpy as np
import rtm_repair_memodayconfidencelog_fit as m
from rtm_repair_memodayprobehistory_score import resample


def expand(bank, live):
    reply = live["probe"][:, :, :, 2]
    # No extra information in the primary evaluation. The fourth phase alone
    # is supplied with an externally corrected reply at already queried sites.
    rows = [0, 1, 2, 1, 1]
    messages = reply[:, :, rows].copy()
    messages[:, :, 3] = np.where(messages[:, :, 3] != 0, bank["truth"], 0)
    return m.apply(
        bank["totals"],
        live["first"][:, :, rows],
        messages,
        live["last"][:, :, rows, 2],
        live["group"],
    )


def grade(fit, bank, live):
    sign, cell = expand(bank, live)
    np.testing.assert_array_equal(sign[:, :, :3], live["sign"][:, :, :, 2])
    level = fit["level"][cell]
    prob = np.stack(
        [
            np.ones(cell.shape),
            np.full(cell.shape, fit["constant"]),
            level / 8,
            fit["trust"][cell],
        ],
        -1,
    )
    truth = sign == bank["truth"][:, :, None]
    brier = ((prob - truth[..., None]) ** 2).mean(3)
    per = brier[:, :, :3].mean(2)
    diff = per[..., [0, 1, 3]] - per[..., 2, None]
    draws = np.random.default_rng(936301).integers(128, size=(4096, 128))
    freq = np.stack([np.bincount(row, minlength=128) for row in draws])
    gain, ci = resample(diff.mean(1), freq)
    restored = np.asarray(
        np.array_equal(sign[:, :, 1], sign[:, :, 4])
        and np.array_equal(prob[:, :, 1], prob[:, :, 4])
    )
    adopt = (
        restored
        & (gain[:2] >= 0.005).all()
        & (ci[:2, 0] > 0).all()
        & (diff.mean(0)[:, 1] >= -0.01).all()
    )
    count = np.bincount(level[:, :, :3].ravel() - 4, minlength=5)
    success = np.bincount(level[:, :, :3][truth[:, :, :3]] - 4, minlength=5)
    return {
        "sign": sign,
        "cell": cell,
        "level": level,
        "brier": brier,
        "gain": gain,
        "ci": ci,
        "count": count,
        "success": success,
        "restored": restored,
        "adopt": np.asarray(adopt),
    }


def report():
    return {
        "run": 9363,
        "registration": m.REG,
        "sources": [m.PINS[k] for k in (9360, 9361, 9362)],
        "seed": 936301,
        "layout": "Clean, transient, persistent, external correction, reversal. Loss axes certain, constant, rounded and continuous. Primary paired improvements average only the first three channels.",
    }, grade(m.read(9360), m.read(9361), m.read(9362))


if __name__ == "__main__":
    m.io.save(m.file(9363, "score"), *report())
