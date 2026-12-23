"""R8679. Join current targets only after freezing the archived replies and choices."""

import numpy as np
import rtm_repair_memodaylag_data as data
from rtm_repair_memodaylag_grade import PERIODS, grade
from rtm_repair_memodaylag_service import generate


def report():
    x, lock = data.read(8677), data.read(8678)
    public, hid = generate(data.SEED)
    for k, v in public.items():
        np.testing.assert_array_equal(x[k], v)
    rule = data.prior.permutation()[x["prompt"]] % 4
    flag = np.take_along_axis(x["current"], (rule // 2)[..., None], axis=-1)[..., 0]
    target = np.where(flag == rule % 2, x["dates"][..., 0], x["dates"][..., 1])
    out = grade(lock["pred"] == target, hid["start"], hid["end"])
    d = out["delta"]
    lo = out["interval"][..., 0]
    adapted = (
        (d[:, 1, 2] >= 0.02)
        & (lo[:, 1, 2] > 0)
        & (lo[:, 0, 0] > -0.01)
        & (lo[:, 1, 5] > -0.01)
    )
    unique = ((d[:, :, 0, 6:] >= 0.02) & (lo[:, :, 0, 6:] > 0)).all((1, 2))
    t = np.arange(64)
    turned = (hid["start"][:, None] <= t) & (t < hid["end"][:, None])
    state = np.stack([np.zeros_like(turned), turned])
    estimates = np.stack([x["posterior"], x["window"]])
    brier = ((estimates - state) ** 2).mean(axis=(2, 3))
    used = lock["observed"] >= 0
    after = lock["observed"] == hid["correct"]
    fixes = (used & after & hid["damaged"]).sum(axis=(2, 3, 4))
    breaks = (used & ~after & ~hid["damaged"]).sum(axis=(2, 3, 4))
    return {
        "run": 8679,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8677, 8678)],
        "arms": data.ARMS,
        "periods": PERIODS,
        "layout": "Backbone, regime, period, arm. Paired differences vs arms 1 onward. Adaptation gates vs static, lastEight, random first. Descriptive state Brier for filter/window and receipt counts.",
    }, {
        **out,
        "target": target,
        "adapted": adapted,
        "unique": unique,
        "brier": brier,
        "fixes": fixes,
        "breaks": breaks,
    }


if __name__ == "__main__":
    data.io.save(data.file(8679, "score"), *report())
