"""R7784. Enumerate the old worlds, two version changes and checks separately."""

import numpy as np
import rtm_repair_memowhichside_policy as p
from rtm_repair_memodisplay_score import target
from rtm_repair_memofixedref_score import labels
from rtm_repair_memoretrust_score import adjusted

io, PINS = p.io, p.PINS
LOCK = "daf451680683178dc8785c54efc4ed0be0e098a048fc479cd760a483dd5eadd9"
COMMIT = "f41f8d758df37917770a49dedde4de025f25c13d"
DEST = p.file(7784, "score")


def groups(v, ref, order):
    if order.shape != (2, 4, 1024, 5, 4) or not np.isin(order, (-1, 0, 1)).all():
        raise ValueError("Invalid side choice")
    side = labels()
    pair = target()
    scores = np.zeros((2, 1024, 5, 6, 5))
    for old in range(4):
        left = 0.5 * (1 + order[:, old, ..., None])
        for change, weight in enumerate([9, 3, 3, 1]):
            truth = old ^ change

            def points(observed, truth=truth):
                q = (1 + v[:, observed] * side[truth, :, :, None]) / 2
                both = q.prod(2)
                wrong = (1 - q).prod(2)
                actual = (1 + ref[:, observed] * pair[truth]) / 2
                return np.stack(
                    [
                        q.mean(2),
                        both,
                        wrong,
                        both + wrong,
                        np.broadcast_to(actual[..., None], both.shape),
                    ],
                    -1,
                )

            a = points(old ^ (change & 2))[..., None, :]
            b = points(old ^ (change & 1))[..., None, :]
            scores += (
                weight
                / 64
                * np.concatenate(
                    [
                        points(old)[..., None, :],
                        left * a + (1 - left) * b,
                        points(truth)[..., None, :],
                    ],
                    -2,
                )
            )
    return scores.reshape(2, 16, 64, 5, 6, 5).mean(2)


def evaluate(ref, d, z):
    g = groups(d["vote"][..., p.READ], ref["vote"][..., 0], z["order"])
    overall = g.mean(1)
    diff = g[:, :, 0, 2] - g[:, :, 0, 1]
    compare = g[:, :, :1, 2, 0] - g[:, :, 2:, 2, 0]
    a = adjusted(diff[..., :1])[:, 0]
    b = adjusted(compare)
    gain = diff.mean(1)
    keep = (
        (a <= 0.05)
        & (gain[:, 0] >= 0.005)
        & (gain[:, 1] >= -0.005)
        & (gain[:, 4] >= -0.005)
    )
    superior = keep & (compare.mean(1) >= 0.01).all(1) & (b <= 0.05).all(1)
    np.testing.assert_array_equal(g[:, :, :, 1], 0.5 * (g[:, :, :, 2] + g[:, :, :, 3]))
    return {
        "groups": g,
        "overall": overall,
        "gain": gain,
        "adjusted": a,
        "againstDirect": b,
        "keep": keep,
        "superior": superior,
    }


def report():
    if LOCK != PINS[7783]:
        raise ValueError("Changed observation priority")
    return {
        "run": 7784,
        "registration": p.REG,
        "sources": [PINS[7774], PINS[7780], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Backbone, family, reader, policy (none, uniform, high, low, conflict, both), metric (individual, both right, both wrong, signed product, original S after observed check). 25% independent rule changes. S always uses the new internal reader.",
    }, evaluate(
        io.load(p.base.file(7774, "policy"), PINS[7774]),
        io.load(p.prev.file(7780, "policy"), PINS[7780]),
        io.load(p.DEST, LOCK),
    )


if __name__ == "__main__":
    io.save(DEST, *report())
