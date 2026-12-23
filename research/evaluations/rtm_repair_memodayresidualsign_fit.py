"""R9180. Learn only from the old B reports before opening the new model outputs."""

import numpy as np
import rtm_repair_memodayquerysign_normal as normal
import rtm_repair_memodayreflect_linear as linear
import rtm_repair_memodayresidualsign_data as data
from rtm_repair_memodayresidualsign_train import mean_state


def reflected_late(raw):
    v = raw["x"] + raw["a"]
    origin = raw["origin"][np.arange(64) % 2, None].astype(float)
    return raw["y"].astype(float) - 2 * (v.astype(float) - origin)


def fit(train, labels, original):
    if not np.isin(labels, (0, 1)).all() or labels.shape != (64, 4):
        raise ValueError("Invalid B training labels")
    if train["errors"].shape != (32,) or not np.all(np.abs(train["errors"]) <= 1e-4):
        raise ValueError("Training MLP mismatch")
    np.testing.assert_array_equal(train["origin"], mean_state(train["x"], train["a"]))
    normal.check({"labels": labels}, train, original)
    result = {
        k: v
        for k, v in original.items()
        if k.split("_")[0] in ("internal", "x", "y", "joint")
    }
    target = 2 * labels.astype(float) - 1
    result.update(linear.fit(train["x"] + train["a"], target, "v"))
    for name, neg in (
        ("center", train["center"]),
        ("zero", train["zero"]),
        ("late", reflected_late(train)),
    ):
        result.update(
            linear.fit(
                np.vstack((train["y"], neg)),
                np.vstack((target, -target)),
                name,
                copies=2,
            )
        )
    return result


def report():
    labels = data.prev.read(9155)["labels"]
    np.testing.assert_array_equal(labels, data.read(9178)["labels"])
    return {
        "run": 9180,
        "registration": data.REG,
        "sources": [data.PINS[k] for k in (9155, 9157, 9178, 9179)],
        "layout": "R9157 query, x, y and joint heads. New v, centroid and zero reflections, dedicated late head. No evaluation states or labels in any reader.",
    }, fit(data.read(9179), labels, data.prev.read(9157))


if __name__ == "__main__":
    data.io.save(data.file(9180, "fit"), *report())
