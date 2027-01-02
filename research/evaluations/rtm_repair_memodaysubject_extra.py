"""R8682. Join an older separate delivery to each new customer and policy."""

import numpy as np
import rtm_repair_memodaysubject_data as data
from rtm_repair_memodayepisode_sql import generate as historical
from rtm_repair_memodaystatus_sql import generate


def report():
    current, _ = generate(868102, 32)
    hist = historical(868103, data.permutation())
    from rtm_repair_memodayepisode_data import read

    previous = read(8668)
    for n, model in enumerate(data.MODELS):
        current[model + "_internal_v"] = previous[model + "_internal_v"]
        current[model + "_original"] = read(8669 + n)["w"]
    labels = previous["trainY"]
    # Re-express all four labels relative to the reference outcome at (+,+).
    y = labels * labels[:, :1]
    if not np.all(y[:, 0] == 1) or not np.all(y[:, 3] == -1):
        raise ValueError("Training choices do not track exactly one binary condition")
    return {
        "run": 8682,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8668, 8669, 8670)],
        "seeds": [868102, 868103],
        "layout": "New current probes and one earlier randomly drawn delivery per policy and account. No current labels.",
    }, {**current, **hist, "trainY": y}


if __name__ == "__main__":
    data.io.save(data.file(8682, "extra"), *report())
