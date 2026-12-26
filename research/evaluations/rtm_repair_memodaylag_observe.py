"""R8678. Reopen the source only for frozen checks. Keep a separate state oracle."""

import numpy as np
import rtm_repair_memodaylag_data as data
from rtm_repair_memodaylag_policy import benefit, two
from rtm_repair_memodaylag_service import generate, observe


def choices(x, obs, raw, locked, i):
    p = x["prompt"]
    historical = np.where(obs < 0, x["receipt"], obs)
    kept = historical == x["offers"][..., 0]
    same = x["prior"] == x["current"]
    s = np.where(kept[..., None] == same, 1, -1)
    code = 2 * (s[..., 0] < 0).astype(int) + (s[..., 1] < 0)
    dates = x["dates"]

    def day(z):
        return np.where(z >= 0, dates[..., 0], dates[..., 1])

    picked = day(raw["score"][:, p, code])
    days = raw["values"].argmax(-1)
    seed = np.arange(3).reshape(3, 1, 1, 1, 1, 1)
    inside = days[seed, p, picked]
    text = (locked["text"][0, p] * s[0]).sum(-1)
    ridge = (locked["hidden"][i, 1, p] * s[0]).sum(-1)
    subject = np.where(locked["subject"][p] == 0, s[0, ..., 0], s[0, ..., 1])
    other = day(np.stack((text, ridge, subject, s[0, ..., 0])))
    matched = day(raw["direct"][:, p, code[0]])
    off = raw["off"].argmax(-1)[p]
    return np.concatenate(
        [
            inside,
            np.broadcast_to(other, (3, *other.shape)),
            matched[:, None],
            np.broadcast_to(off, (3, 1, *off.shape)),
        ],
        axis=1,
    )


def report():
    x = data.read(8677)
    public, hid = generate(data.SEED)
    for k, v in public.items():
        np.testing.assert_array_equal(x[k], v)
    t = np.arange(64)
    reverse = (hid["start"][:, None] <= t) & (t < hid["end"][:, None])
    truth = np.stack((np.zeros_like(reverse), reverse))
    oracle = two(benefit(x, truth.astype(float)))
    mask = np.concatenate((x["mask"], oracle[None]))
    obs, calls = observe(mask, public, hid)
    frozen = data.prior.read(8671)
    pred = np.stack(
        [choices(x, obs, data.prior.read(8669 + i), frozen, i) for i in range(2)]
    )
    return {
        "run": 8678,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8669, 8670, 8671, 8677)],
        "arms": data.ARMS,
        "layout": "Predictions before current target join. stateKnown is a separate reference with the true regime and no true damage label. Direct readers share the filter's checks.",
    }, {"oracle": oracle, "observed": obs, "calls": calls, "pred": pred}


if __name__ == "__main__":
    data.io.save(data.file(8678, "observe"), *report())
