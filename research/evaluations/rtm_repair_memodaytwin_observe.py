"""R8710. Keep the consistent sign when the two histories disambiguate a cause."""

import numpy as np
import rtm_repair_memodaytwin_data as data
from rtm_repair_memodaystatus_sql import infer
from rtm_repair_memodaysubject_swap import symmetric
from rtm_repair_memodaytwin_policy import polarities
from rtm_repair_memodaytwin_service import generate, observe


def select(a, b):
    # Exactly one sign is different iff exactly one of the records
    # gives the same answer for both roles in the current state.
    use_b = (a[..., 0] != a[..., 1]) & (b[..., 0] == b[..., 1])
    return np.where(use_b[..., None], b, a)


def panels(x, ep, replies):
    base = polarities(x)
    current = infer(ep["base"], ep["newProbe"], ep["current"])
    a, b = np.moveaxis(base[:, :, :, :, None, :] * current, 1, 0)
    changed = (replies >= 0) & (replies != x["received"][:, 0])
    verified = np.where(changed[..., None, None], -a, a)
    return np.stack(
        [select(verified[0], b), select(verified[1], b), select(a, b), verified[0], a]
    )


def apply(x, ep, raw, lock, i, signs):
    # Five internal readers, both error environments and all four current states.
    code = 2 * (signs[..., 0] < 0).astype(np.int64) + (signs[..., 1] < 0)
    p = np.arange(256)[:, None, None]
    dates = ep["dates"]

    def choose(z):
        return np.where(z >= 0, dates[:, 0, None], dates[:, 1, None])

    margin = symmetric(raw["score"], x["swap"])[:, p, code]
    days = choose(margin)
    seed = np.arange(3).reshape(3, 1, 1, 1, 1, 1)
    inside = raw["values"].argmax(-1)[seed, p, days]
    direct = choose(symmetric(raw["direct"], x["swap"])[:, p, code[0]])
    first = signs[0, ..., 0]
    second = signs[0, ..., 1]
    readers = [
        choose(np.where(lock["role"][i, j, :, None, None] >= 0, first, second))
        for j in (0, 3)
    ]
    off = np.broadcast_to(raw["off"].argmax(-1)[p], first.shape)
    extra = np.stack([*readers, choose(first), off])
    return np.concatenate(
        [
            inside,
            direct[:, None],
            np.broadcast_to(extra, (3, *extra.shape)),
            days[:, :1],
        ],
        axis=1,
    )


def report():
    x = data.read(8709)
    public, private = generate(data.SEED, data.prior.permutation())
    for k, v in public.items():
        np.testing.assert_array_equal(v, x[k])
    replies, calls = observe(x["mask"], public, private)
    ep, lock = data.prior.read(8703), data.prior.read(8706)
    signs = panels(x, ep, replies)
    prediction = np.stack(
        [apply(x, ep, data.prior.read(8704 + i), lock, i, signs) for i in range(2)]
    )
    return {
        "run": 8710,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8703, 8704, 8705, 8706, 8709)],
        "arms": data.ARMS,
        "layout": "Model, seed, method, corruption regime, shuffled notice, account, state. Queries shared across states. No current targets.",
    }, {"observed": replies, "calls": calls, "prediction": prediction}


if __name__ == "__main__":
    data.io.save(data.file(8710, "observe"), *report())
