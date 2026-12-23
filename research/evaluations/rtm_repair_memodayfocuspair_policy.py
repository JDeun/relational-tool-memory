"""R9271. Keep reports fixed while swapping the actual question or the source."""

import numpy as np
import rtm_repair_memodayfocuspair_data as d
from rtm_repair_memodayfocuspair_fit import features
from rtm_repair_memodayreflect_linear import predict
from rtm_repair_memodaytenantflip_policy import direction


def combine(bank, heads, panel):
    signs = direction(bank).astype(int)
    np.testing.assert_array_equal(signs, panel["direction"])
    np.testing.assert_array_equal(signs, signs[:, :, np.arange(64) ^ 2])

    def choose(states, key="shared"):
        a, b = (predict(x, heads, key) for x in states)
        return np.where(signs[..., None] > 0, a, b)

    paths = features(panel)
    readers = {k: choose(x, k) for k, x in paths.items()}
    x = paths["direct"]
    m = x.mean(0)
    off = panel["off"].astype(float)
    y = readers["shared"]
    readers["off"] = np.broadcast_to(predict(off, heads, "shared"), y.shape)
    readers["reverse"] = y[:, ::-1]
    readers["residual"] = choose(off + x - m)
    readers["value"] = choose(paths["shared"] - x + m)
    readers["questionSwap"] = y[:, :, np.arange(64) ^ 2]
    scores = np.stack([readers[k] for k in d.ARMS], axis=1)
    return {"direction": signs, "scores": scores, "pred": (scores > 0).astype(np.int8)}


def report():
    return {
        "run": 9271,
        "registration": d.REG,
        "sources": [d.PINS[k] for k in (9267, 9269, 9270)],
        "arms": d.ARMS,
        "layout": "Raw scores, signs and binary decisions. All questions and both language versions of a context share identical evidence and report edges.",
    }, combine(d.read(9267), d.read(9269), d.read(9270))


if __name__ == "__main__":
    d.io.save(d.file(9271, "policy"), *report())
