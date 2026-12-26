"""R8668. Join an older separate delivery to each new customer and policy."""

import numpy as np
import rtm_repair_memodayepisode_data as data
from rtm_repair_memodayepisode_sql import generate as historical
from rtm_repair_memodaystatus_sql import generate


def report():
    current, _ = generate(866702, 32)
    hist = historical(866703, data.permutation())
    previous = data.prior.read(8658)
    for n, model in enumerate(data.MODELS):
        current[model + "_internal_v"] = previous[model + "_internal_v"]
        current[model + "_original"] = data.prior.read(8659 + n)["w"]
    labels = previous["trainY"]
    # Re-express all four labels relative to the reference outcome at (+,+).
    y = labels * labels[:, :1]
    if not np.all(y[:, 0] == 1) or not np.all(y[:, 3] == -1):
        raise ValueError("Training choices do not track exactly one binary condition")
    return {
        "run": 8668,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8658, 8659, 8660)],
        "seeds": [866702, 866703],
        "layout": "New current probes and one earlier randomly drawn delivery per policy and account. No current labels.",
    }, {**current, **hist, "trainY": y}


if __name__ == "__main__":
    data.io.save(data.file(8668, "extra"), *report())
