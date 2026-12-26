"""R8711. Join clean current targets and count the risk of trusting agreement."""

import numpy as np
import rtm_repair_memodaytwin_data as data
from rtm_repair_memodaytwin_grade import grade
from rtm_repair_memodaytwin_service import generate


def report():
    raw, lock = data.read(8709), data.read(8710)
    order = data.prior.permutation().argsort()
    target = data.prior.read(8707)["target"]
    pred = lock["prediction"]
    out = grade(pred[:, :, :, :, order], target)
    lower = out["interval"][..., 0]
    gate = (out["delta"][:, :, 0] >= 0.02) & (lower[:, :, 0] > 0) & (lower[:, :, 1] > 0)
    unique = ((out["delta"][:, :, 4:9] >= 0.02) & (lower[:, :, 4:9] > 0)).all(-1)
    _, hid = generate(data.SEED, data.prior.permutation())
    bad = hid["error"][:, 0]
    group = raw["disagreements"][..., None] == np.arange(3)
    counts = group.sum(axis=(1, 2))
    damaged = (group & bad[..., None]).sum(axis=(1, 2))
    selected = raw["mask"]
    wrongChecked = (selected & bad).sum(axis=(2, 3))
    fixed = (selected & bad & ~hid["recheckError"]).sum(axis=(2, 3))
    broken = (selected & ~bad & hid["recheckError"]).sum(axis=(2, 3))
    return {
        "run": 8711,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8707, 8709, 8710)],
        "arms": data.ARMS,
        "layout": "Model, independent or common error, reader. Group size and true damage by number of inconsistent hypotheses. Recheck statistics use policy then regime.",
    }, {
        **out,
        "target": target,
        "gate": gate,
        "unique": unique,
        "counts": counts,
        "damaged": damaged,
        "wrongChecked": wrongChecked,
        "fixed": fixed,
        "broken": broken,
    }


if __name__ == "__main__":
    data.io.save(data.file(8711, "score"), *report())
