"""R8713. Precommit query positions and estimate coupling from other accounts only."""

import numpy as np
import rtm_repair_memodaycoflip_data as data
from rtm_repair_memodaytwin_policy import choose, polarities
from rtm_repair_memodaytwin_service import generate


def archives():
    public, hid = generate(871301, data.prior.permutation())
    u = np.random.default_rng(871303).random((256, 32))
    share = u < np.array(data.SHARING)[:, None, None]
    x = public["received"]
    mixed = np.where(share[:, None], x[1], x[0])
    return {**public, "received": mixed}, {**hid, "share": share}


def infer_shared(count):
    impossible = count == 2
    return (impossible.sum(axis=-1, keepdims=True) - impossible) <= 1


def report():
    x, _ = archives()
    a, b = np.moveaxis(polarities(x), 1, 0)
    count = np.count_nonzero(a != b, axis=-1)
    priority = np.broadcast_to(
        np.random.default_rng(871302).random((256, 32)), count.shape
    )
    mask = np.stack([choose(count + priority), choose(priority)])
    return {
        "run": 8713,
        "registration": data.REG,
        "sources": [data.PINS[8702]],
        "sharing": data.SHARING,
        "layout": "A single A check shared across four current states. Predicted coupling excludes the account receiving the decision. No true source channel or recheck response.",
    }, {
        **x,
        "mask": mask,
        "coupled": infer_shared(count),
        "swap": data.prior.read(8702)["swap"],
    }


if __name__ == "__main__":
    data.io.save(data.file(8713, "policy"), *report())
