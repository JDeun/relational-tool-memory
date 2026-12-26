"""R9225. Separate report and query components in each shared reader."""

import numpy as np
import rtm_repair_memodaygate_data as d
import rtm_repair_memodayreflect_linear as linear


def paths(panel):
    r = np.stack([panel["a"], panel["b"]]).astype(float)
    z = np.broadcast_to(panel["z17"], r.shape)
    x = np.broadcast_to(panel["x"], r.shape)

    def pair(first, second=r):
        return np.concatenate((first, second), axis=-1)

    yield "gate", pair(panel["h"])
    yield "off", pair(z)
    yield "reverse", pair(panel["h"][::-1])
    yield "erased", pair(z, np.broadcast_to(r.mean(0), r.shape))
    yield "concat", pair(x)
    yield "post", pair(z)
    yield "swap", pair(panel["swap"])
    yield "alone", panel["h"]
    yield "add", panel["add"]
    yield "pooled", r


def fit(train, labels):
    y = (2 * labels.astype(float) - 1).transpose(2, 0, 1).reshape(128, 4)
    heads = {}
    for key, states in paths(train):
        if key not in ("off", "reverse", "erased"):
            heads.update(linear.fit(np.vstack(states), y, key, copies=2))
    return heads


def report():
    return {
        "run": 9225,
        "registration": d.REG,
        "sources": [d.PINS[k] for k in (9192, 9224)],
        "layout": "Seven shared heads with separate EN/KO weights. A and B contribute one half each. Three ablations keep exactly the same gate head.",
    }, fit(d.read(9224), d.old.prev.read(9192)["labels"])


if __name__ == "__main__":
    d.io.save(d.file(9225, "fit"), *report())
