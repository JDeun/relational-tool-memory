"""R7852. Freeze switches from learned weights to earlier evidence using finite audits."""

import numpy as np
import rtm_repair_memofieldshift_policy as prior
import rtm_repair_memopick_data as src

io, PINS = src.io, src.PINS
REG = "1ab4030ee35bab7c94365c1e0a06a50e7c93062f"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memopickrisk-{label}.json"


DEST = file(7852, "policy")
DRIFT, QUALITY = prior.DRIFT, prior.QUALITY / 20
NAMES = (
    "strength and audits",
    "audits",
    "strength",
    "known rates",
    "learned",
    "old",
    "check",
    "forced",
    "direct",
)


def channels(d):
    v = d["support"]
    if v.shape != (64, 2, 2, 2, 2, 3, 3, 2) or not (v >= 0).all():
        raise ValueError("Invalid counts")
    np.testing.assert_array_equal(v[..., 0, :, :, :], v[..., 1, :, :, ::-1])
    a, b = np.moveaxis(v[..., 0, :2, :, :].sum(-2), -1, 0)
    return abs(a - b) / np.maximum(1, a + b), np.sign(a - b)


def policy(d, table):
    strength, vote = channels(d)
    estimate = table[..., 0]
    if estimate.shape != (9, 5) or not ((estimate >= 0.5) & (estimate <= 1)).all():
        raise ValueError("Invalid reliability")
    law = prior.audit.law
    past = np.stack([law(8, QUALITY), law(8, QUALITY[::-1])])
    curr = law(4, QUALITY)
    change = law(12, DRIFT)
    mass = np.einsum("riq,jq,kd->rdqijk", past, curr, change).reshape(2, 2, 5, -1)
    old = np.maximum(1 - 2 * (1 + np.arange(13)) / 14, 0)

    def integrated(s):
        earlier = s[..., 0, None, None, None] * old
        check = s[..., 1, None, None, None] * (2 * estimate[..., None] - 1)
        test = (earlier > check + 1e-12).reshape(-1, 585)
        return np.einsum("ij,rdqj->ridq", test, mass, optimize=True)

    a, b = strength.reshape(-1, 2).T
    fixed = 0.5 * a > 0.8 * b + 1e-12
    ideal = (1 - 2 * DRIFT[:, None]) * a[:, None, None] > (2 * QUALITY - 1) * b[
        :, None, None
    ] + 1e-12
    parts = np.broadcast_arrays(
        integrated(strength), integrated(np.ones(2)), fixed[:, None, None], ideal
    )
    older = np.stack(parts, -1).reshape(2, 64, 2, 2, 2, 2, 5, 4)
    return {
        "strength": strength,
        "vote": vote,
        "older": older.clip(0, 1),
        "drift": DRIFT,
        "quality": QUALITY,
    }


def report():
    return {
        "run": 7852,
        "registration": REG,
        "sources": [PINS[7840], PINS[7819]],
        "policies": NAMES,
        "layout": "Probability of forcing earlier evidence by regime, tool, probe, observed versions, drift, quality, rule. Integrate all audit counts after making each decision.",
    }, policy(
        io.load(src.DEST, PINS[7840]), io.load(prior.DEST, PINS[7819])["estimates"]
    )


if __name__ == "__main__":
    io.save(DEST, *report())
