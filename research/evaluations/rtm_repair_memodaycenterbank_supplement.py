"""R9035 sensitivity. Keep both ends of an address swap together."""

import numpy as np
import rtm_repair_memodaycenterbank_data as data
from rtm_repair_memodaycenterbank_score import group_difference, interval


def paired(gains):
    if gains.shape != (3, 6, 32):
        raise ValueError("Expected all 32 paired questions")
    return interval(gains.reshape(3, 6, 2, 2, 8).sum(3).reshape(3, 6, 16))


def describe():
    lock = data.read(9034)
    pred = lock["pred"]
    truth = data.labels()
    _, delta = group_difference(pred, truth)
    print("paired CI", paired(delta)[:2].tolist())
    changed = lock["wrong"]
    for subset in (changed, ~changed):
        print(
            "exchange group" if subset[changed].any() else "unaffected group",
            (pred == truth)[:, :, subset].sum((2, 3)).tolist(),
        )
    a = data.read(9033)
    print("setup ms", a["setupMs"], "write ms", a["writeMs"].tolist())
    print(
        "general KL nonzero",
        np.count_nonzero(a["general"][:, 1]),
        "max",
        a["general"][:, 1].max(),
    )
    print("unconditional changed sign given stale", np.sum(pred[1, 4] != pred[1, 0]))
    for domain, i in (("choir", 0), ("bicycle", 32)):
        print(domain, (pred == truth)[:2, :, i : i + 32].sum((2, 3)).tolist())


if __name__ == "__main__":
    describe()
