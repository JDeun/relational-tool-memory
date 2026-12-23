"""R9152. Split a measured response into a common part and an odd part."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaypairedloss_data as second
import rtm_repair_memodayreflect_data as first
from rtm_prefix_locks import PINS
from rtm_repair_memodayreflect_linear import predict

REG = "4ce6507ea47b33ef7119cc552db86702199ef831"
NAMES = ("data", "score", "verify")


def file(n, label):
    if n not in range(9152, 9155) or label != NAMES[n - 9152]:
        raise ValueError("Unknown secant stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaysecant-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9152]), PINS[n])


def split(yes, no, signs, f):
    mid = (yes + no) / 2
    delta = (yes - no) / 2
    s = signs[..., None]
    internal = np.where(s == 1, yes, no)
    np.testing.assert_allclose(mid + s * delta, internal, atol=1e-12, rtol=0)
    return mid, delta, np.stack([internal, s * delta, s * f]) > 0


def cross(fits, raws):
    for name in ("loc", "sd", "w", "bias"):
        np.testing.assert_array_equal(fits[0]["axis_" + name], fits[1]["axis_" + name])
    sign = np.stack([r["direction"][0] for r in raws])
    np.testing.assert_array_equal(sign[:, 0], -sign[:, 1])
    result = {
        key: [] for key in ("axis", "positive", "negative", "mid", "delta", "actions")
    }
    for s, r in zip(sign, raws, strict=True):
        f = predict(r["x16"], fits[0], "axis")
        result["axis"].append(f)
        rows = np.arange(64)
        idx = (s[0] > 0).astype(int)
        np.testing.assert_array_equal(r["signed"][1 - idx, rows], r["y17"])
        y = r["signed"][idx, rows]
        bank = []
        for head in fits:
            yes = predict(r["y17"], head, "internal")
            no = predict(y, head, "internal")
            bank.append((yes, no, *split(yes, no, s, f)))
        for key, values in zip(
            ("positive", "negative", "mid", "delta", "actions"),
            zip(*bank, strict=True),
            strict=True,
        ):
            result[key].append(np.stack(values))
    return {"sign": sign} | {k: np.stack(v) for k, v in result.items()}


def report():
    return {
        "run": 9152,
        "registration": REG,
        "sources": [PINS[n] for n in (9119, 9120, 9144, 9145)],
        "layout": "Two held-out panels, two midpoint penalties. Original signed, odd-only and direct-axis decisions by tenant, policy-language and report. Parameters from disjoint A/B training, no new model calls.",
    }, cross(
        [first.read(9119), second.read(9144)], [first.read(9120), second.read(9145)]
    )


if __name__ == "__main__":
    io.save(file(9152, "data"), *report())
