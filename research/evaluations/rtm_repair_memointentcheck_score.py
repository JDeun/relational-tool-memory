"""R7796. Integrate stale histories and one corrective execution over hidden versions."""

import numpy as np
import rtm_repair_memofixedref_data as anchor
import rtm_repair_memointentcheck_policy as p
from rtm_repair_memodisplay_score import target
from rtm_repair_memofixedref_score import labels
from rtm_repair_memoretrust_score import adjusted

io, PINS = p.io, p.PINS
LOCK = "deec0f3fa4121f7b25147d0ffa1f2138a6857d5d3842c0c621c33892d2263f7f"
COMMIT = "5cacd3e965802f73dbe901aaaeb7c3ac71632a5d"
DEST = p.file(7796, "score")


def attenuation(vote, order):
    if vote.shape != (2, 64, 2, 2, 6) or not np.isin(vote, (-1, 0, 1)).all():
        raise ValueError("Invalid intent decisions")
    if order.shape != (2, 64, 2, 2, 2, 6) or not np.isin(order, (-1, 0, 1)).all():
        raise ValueError("Invalid check order")
    # Expected sign of agreement with the actual version. An unchecked
    # choice has the semantic sign times (1 - 2 * change_probability).
    route = vote * np.array([1.0, -1.0])[:, None]
    left = route[:, :, :, :, None, None, :] * np.array([1.0, 0.5, 0.0])[:, None]
    right = route[:, p.NEXT, :, None, :, None, :] * np.array([1.0, 0.5, 0.0])[:, None]
    l, r = np.broadcast_arrays(left, right)
    choose = (1 + order[..., None, :]) / 2
    one = np.ones_like(l)

    def blend(a, b, c, d):
        return np.stack(
            [
                a,
                (b + c) / 2,
                choose * b + (1 - choose) * c,
                (1 - choose) * b + choose * c,
                d,
            ],
            -1,
        ).mean((3, 4))

    return blend(l, one, l, one), blend(r, r, one, one), blend(l * r, r, l, one)


def slopes(ref, d):
    # For any fixed selection errors, the observed version pair is uniform
    # because each assignment was uniform and hidden from the selector.
    x = d["vote"][..., [0, 4]] * labels()[None, ..., None]
    pair = ref["vote"][..., [0, 18]] * target()[None, ..., None]
    side = x.reshape(2, 4, 64, 2, 8, 2, 2).mean((1, 4))
    joint = pair.reshape(2, 4, 64, 2, 8, 2).mean((1, 4))
    return side[..., 0, :], side[..., 1, :], joint


def evaluate(ref, d, m, z):
    l, r, lr = [a[..., None] for a in attenuation(m["vote"], z["order"])]
    a, b, c = [s[:, :, :, None, None, None, :] for s in slopes(ref, d)]
    individual = 0.5 + (l * a + r * b) / 4
    pair = 0.5 + lr * c / 2
    table = np.stack(
        np.broadcast_arrays(0.5 + (l + r) / 4, (1 + l + r + lr) / 4, individual, pair),
        -1,
    )
    groups = table.reshape(2, 16, 4, 2, 3, 6, 5, 2, 4).mean((2, 3))
    np.testing.assert_array_equal(groups[:, :, 2, :, 1:4, :, 0], 0.75)
    np.testing.assert_array_equal(groups[:, :, :, :, 4, :, :2], 1)
    np.testing.assert_array_equal(
        groups[:, :, :, :, 1], (groups[:, :, :, :, 2] + groups[:, :, :, :, 3]) / 2
    )
    gain = groups[:, :, 1, 0, 2, 0] - groups[:, :, 1, 0, 1, 0]
    direct = groups[:, :, 1, 0:1, 2, 0, 2:] - groups[:, :, 1, 1:3, 2, 1, 2:]
    a = adjusted(gain[..., [0, 2]])
    b = adjusted(direct.reshape(2, 16, 4)).reshape(2, 2, 2)
    mean = gain.mean(1)
    keep = (
        (mean[:, 0] >= 0.01)
        & (mean[:, 2] >= 0.005)
        & (mean[:, 3] >= -0.005)
        & (a <= 0.05).all(1)
    )
    superior = keep & (direct.mean(1) >= 0.01).all((1, 2)) & (b <= 0.05).all((1, 2))
    return {
        "groups": groups,
        "overall": groups.mean(1),
        "gain": mean,
        "adjusted": a,
        "againstDirect": b,
        "keep": keep,
        "superior": superior,
    }


def report():
    if PINS[7795] != LOCK:
        raise ValueError("Changed check selections")
    return {
        "run": 7796,
        "registration": p.REG,
        "sources": [PINS[7774], PINS[7780], PINS[7792], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Model, family, probability (0, .25, .50), router, check (none, uniform one, low, high, both), downstream reader (internal, mimic), metric (mean version, both versions, mean individual answer, joint answer). Uniform over hidden mappings and independent requests.",
    }, evaluate(
        io.load(p.base.file(7774, "policy"), PINS[7774]),
        io.load(anchor.file(7780, "policy"), PINS[7780]),
        io.load(p.mix.DEST, PINS[7792]),
        io.load(p.DEST, LOCK),
    )


if __name__ == "__main__":
    io.save(DEST, *report())
