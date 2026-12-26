"""R6382. Independently sum over response partitions and policy ties."""

from math import comb

import numpy as np
import rtm_repair_cause_confirm as confirm
import rtm_repair_cause_shift as shift

support = shift.support
io = shift.io
PINS = shift.PINS
DEST = support.file(6382, "check")


def reweight(c, z, error, weak):
    first, second, code, episode, count = z["context"].T
    x = support.PAIR[first]
    q = support.PAIR[second]
    design = np.stack([x * 0, x * 0 + 1, x, 1 - x], axis=1)
    result = []
    for h in zip(c["kind"], c["mask"], c["reverse"], strict=True):
        y = confirm.boolean(q, h)
        expected = confirm.boolean(design, h)
        p = np.ones(len(x))
        for j in range(4):
            p *= np.where((code >> j) % 2 == expected[:, j], 1 - error, error)
        agreements = count + (episode == y)
        reliable = (1 - weak) ** agreements * weak ** (5 - agreements)
        unreliable = weak**agreements * (1 - weak) ** (5 - agreements)
        multiplier = np.array([comb(4, int(k)) for k in count])
        result.append(
            p
            * (reliable + unreliable)
            * multiplier
            / 2
            / 24
            / (24 if h[0] == 0 else 36)
        )
    w = np.array(result).T
    np.testing.assert_allclose(w.sum(), 1, rtol=0, atol=1e-14)
    return w


def recompute(c, z, weights):
    label = z["target"] * 2 - 1
    out = []
    for bit in c["answers"]:
        chosen = np.where(
            bit == 1,
            (label * z["weight"]) @ bit[:, None],
            (label * z["weight"]) @ (1 - bit[:, None]),
        )
        credit = weights * (1 + np.sign(chosen) * label) / 2
        out.append(np.stack([credit[:, c["kind"] == k].sum(1) for k in range(3)], 1))
    return np.stack(out, 1)


def report():
    c = io.load(support.DEST, PINS[6376])
    z = io.load(shift.balance.mixed.DEST, PINS[6378])
    b = io.load(shift.balance.DEST, PINS[6380])
    s = io.load(shift.DEST, PINS[6381])
    original = recompute(c, z, reweight(c, z, 0.1, 0.2))
    np.testing.assert_allclose(
        original, b["credit"] / 2 / z["weight"].sum(), atol=1e-14, rtol=0
    )
    gain = original.sum(-1) + int(b["tick"]) / 100 * original[:, :, 1]
    mask = np.isclose(gain, gain.max(-1, keepdims=True), rtol=0, atol=1e-17)
    policy = mask / mask.sum(-1, keepdims=True)
    np.testing.assert_array_equal(policy, b["policy"][-1])
    rates = []
    for e, r in s["grid"]:
        parts = recompute(c, z, reweight(c, z, e / 20, r / 10))
        expected = (parts[None] * b["policy"][..., None]).sum((1, 2))
        rates.append(np.column_stack([expected.sum(1), expected * 3]))
    error = abs(np.stack(rates) - s["rate"])
    np.testing.assert_allclose(error, 0, atol=1e-12, rtol=0)
    return {
        "run": 6382,
        "registration": shift.balance.REG,
        "sources": [PINS[k] for k in (6376, 6378, 6380, 6381)],
        "layout": "Independent floating mass reconstruction. Nominal action ties verified exactly. Absolute errors by stress population, method and class.",
    }, {"error": error}


if __name__ == "__main__":
    io.save(DEST, *report())
