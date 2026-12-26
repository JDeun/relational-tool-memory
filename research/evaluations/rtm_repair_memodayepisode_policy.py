"""R8671. Freeze decisions from one historical outcome and new observations."""

import numpy as np
import rtm_repair_memodayepisode_data as data
import rtm_repair_memodaystatus_ridge as ridge
from rtm_repair_memodayepisode_sql import factors
from rtm_repair_memodaystatus_policy import status

CARRIER = (
    "carrier",
    "courier",
    "delivery company",
    "shipping provider",
    "택배사",
    "운송사",
    "배송사",
    "운송 업체",
)
WAREHOUSE = (
    "warehouse",
    "dispatch center",
    "fulfillment center",
    "shipping depot",
    "창고",
    "출고 센터",
    "물류 센터",
    "출하 거점",
)


def dictionary(texts):
    roles = np.array(
        [
            [
                any(term in text.casefold() for term in names)
                for names in (CARRIER, WAREHOUSE)
            ]
            for text in texts
        ]
    )
    return (roles[:, 1] & ~roles[:, 0]).astype(np.int64), roles.sum(1) != 1


def combine(s, factor):
    # Status controls where the relation applies. Episode controls what it means.
    context = s[None, :, :, :] * factor[:, :, None, :]
    return 2 * (context[..., 0] < 0).astype(np.int64) + (context[..., 1] < 0)


def propose(raw, ep, text, hidden, subject):
    p = np.arange(256)
    seed = np.arange(3)[:, None, None, None]
    signs = status(ep, ep["newProbe"])
    history = factors(ep)
    index = combine(signs, history)
    values = raw["values"].argmax(-1)
    dates = ep["dates"]

    def read(z, idx=index, write=True):
        margins = z[seed, p[:, None, None], idx]
        day = np.where(margins >= 0, dates[:, 0, None], dates[:, 1, None])
        return values[seed, p[:, None, None], day] if write else day

    z = raw["score"]
    chosen = read(z)
    proposed = [chosen, read(raw["direct"], write=False)]
    for matrix in (hidden, text):
        for coef in matrix:
            scores = np.broadcast_to(coef @ np.array(data.GRID).T, z.shape)
            proposed.append(read(scores, write=False))
    compiled = np.stack((z[..., 0], z[..., 1], -z[..., 1], -z[..., 0]), -1)
    direct = np.array(data.GRID).T[subject]
    proposed.extend(
        [
            np.broadcast_to(raw["off"].argmax(-1)[None, :, None, None], chosen.shape),
            read(z, write=False),
            read(z, combine(status(ep, ep["oldProbe"]), history)),
            read(raw["previous"], combine(signs, np.ones_like(history))),
            read(z, combine(signs, factors(ep, damage=True))),
            read(z, combine(signs, factors(ep))),
            read(compiled, write=False),
            read(np.broadcast_to(direct, z.shape), write=False),
        ]
    )
    return np.stack(proposed, axis=1)


def report():
    public, ep = data.read(8667), data.read(8668)
    y = ep["trainY"] @ np.array(data.GRID) / 4
    text = ridge.text(public["train"], public["test"], y)
    subject, unknown = dictionary(public["test"])
    rows, states = [], []
    for n in (8669, 8670):
        raw = data.read(n)
        hidden = ridge.hidden(raw["train"], raw["test"], y)
        rows.append(propose(raw, ep, text, hidden, subject))
        states.append(hidden)
    return {
        "run": 8671,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8667, 8671)],
        "arms": data.ARMS,
        "layout": "Each result uses one record and the current diagnostic response, except the no-episode, stale and disabled controls. No current labels.",
    }, {
        "prediction": np.stack(rows),
        "hidden": np.stack(states),
        "text": text,
        "subject": subject,
        "unknown": unknown,
    }


if __name__ == "__main__":
    data.io.save(data.file(8671, "policy"), *report())
