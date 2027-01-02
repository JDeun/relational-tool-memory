"""R9157. Train signed query and matched direct readers only on B."""

import numpy as np
import rtm_repair_memodayquerysign_data as data
import rtm_repair_memodayquerysign_normal as normal
import rtm_repair_memodayreflect_linear as linear


def check_raw(raw, training):
    if (
        raw["errors"].shape != (32, 4)
        or raw["errors"].max() > 1e-5
        or raw["check"].max() > 1e-5
    ):
        raise ValueError("Failed signed query invariants")
    if training and raw["prior"].max() > 1e-4:
        raise ValueError("Prior training input mismatch")


def fit(bank, raw):
    check_raw(raw, True)
    target = 2 * bank["labels"].astype(float) - 1
    p = raw["y"]
    late = p.astype(float) - 2 * raw["a"].astype(float)
    heads = {}
    for name, neg in (("internal", raw["minus"]), ("bypass", late)):
        heads.update(
            linear.fit(
                np.concatenate([p, neg]),
                np.concatenate([target, -target]),
                name,
                copies=2,
            )
        )
    for key in ("x", "a", "y"):
        heads.update(linear.fit(raw[key], target, key))
    heads.update(linear.fit(np.concatenate([raw["x"], p], axis=-1), target, "joint"))
    normal.check(bank, raw, heads)
    return heads


def report():
    return {
        "run": 9157,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9155, 9156)],
        "layout": "Two languages. One query-conditioned and one late-correction ridge reader, four independent direct readers. The same B reports for each, neither test labels nor held-out states.",
    }, fit(data.read(9155), data.read(9156))


if __name__ == "__main__":
    data.io.save(data.file(9157, "fit"), *report())
