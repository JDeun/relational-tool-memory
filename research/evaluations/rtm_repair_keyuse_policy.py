"""R7393. Freeze the item-number intervention and an external linear readout."""

import numpy as np
import rtm_repair_forwardguard_policy as guard
import rtm_repair_keyuse_data as src

io, PINS, REG = src.io, src.PINS, src.REG
SOURCES = (7384, 7390, 7391, 7392)
DEST = src.file(7393, "policy")
EPS = 1e-12


def sign(x):
    return np.where(abs(x) > EPS, np.sign(x), 0).astype(np.int8)


def paired(values):
    return sign(values[..., ::2] - values[..., 1::2])


def train(calibration, logits, hidden):
    if (
        logits.shape != (23, 320, 2)
        or calibration.shape != (64, 4)
        or hidden.shape[0] != 320
    ):
        raise ValueError("Unexpected key-use panel")
    label = 1 - 2 * (calibration[:, 2] ^ calibration[:, 3])
    l = logits.astype(float)
    evidence = paired(l[..., 0] - l[..., 1])
    variants = evidence[3:21].reshape(9, 2, 160).transpose(0, 2, 1)
    target = label[::2, None] * np.array([1, -1])
    rate = 0.5 + 0.5 * (variants[:, :32] * target).mean((1, 2))
    best = int(np.argmax(rate))
    h = hidden.astype(float)
    n = np.linalg.norm(h, axis=1, keepdims=True)
    if (n <= 0).any():
        raise ValueError("Empty neutral hidden state")
    h /= n
    kernel = h @ h[:64].T
    alpha = np.linalg.solve(kernel[:64] + 0.1 * np.eye(64), label)
    direct = paired(kernel @ alpha)[:, None] * np.array([1, -1], dtype=np.int8)
    neutral = np.repeat(evidence[0, :, None], 2, axis=1)
    votes = np.stack(
        (neutral, evidence[1:3].T, direct, variants[best], variants[best, :, ::-1]), -1
    )
    return {
        "votes": votes,
        "selected": np.array(best),
        "calibration": rate,
        "variants": variants,
        "alpha": alpha,
    }


def checks(r):
    x = r["logits"].astype(float)
    v = paired(x[..., 0] - x[..., 1])
    return np.array(
        [
            abs(x[21] - x[18]).max(),
            abs(x[22] - x[17]).max(),
            np.count_nonzero(v[21] != v[18]),
            np.count_nonzero(v[22] != v[17]),
            max(r["ordinaryError"]),
            np.count_nonzero(r["ordinaryFirst"] != r["ordinaryLast"]),
        ]
    )


def route_keys(z, key):
    fixed, follow = np.moveaxis(z["votes"][0, ..., 5:7], -1, 0)
    if (
        not np.array_equal(
            follow, np.broadcast_to((1 - 2 * key.T)[:, None, :], follow.shape)
        )
        or not np.isin(fixed, (-1, 1)).all()
    ):
        raise ValueError("Inspection key does not match corrected rule")
    return np.stack([fixed, follow], -1)


def inputs():
    d = io.load(src.DEST, PINS[7390])
    x = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7391)]
    return d, x, io.load(guard.DEST, PINS[7384])


def report():
    d, x, z = inputs()
    cross = route_keys(z, d["key"])
    rows = [train(d["route"][:64, :4], r["logits"], r["hidden"]) for r in x]
    gate = np.stack([checks(r) for r in x])
    return {
        "run": 7393,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "layout": "Calibration-only choice, neutral final-state ridge and votes in order neutral, explicit token, external ridge, selected internal and opposite key. Cross references fixed/inspection number by forward ticket, prior orientation and observed rule. No test targets for selection.",
    }, {
        **{k: np.stack([row[k] for row in rows]) for k in rows[0]},
        "checks": gate,
        "passed": (gate <= 1e-5).all(1),
        "cross": cross,
        "allow": z["allow"][:, 1],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
