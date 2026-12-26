"""R7327. Freeze unseen-panel inspection choices, physical receipts and matched direct votes."""

import numpy as np
import rtm_repair_gainpair_policy as gain
import rtm_repair_originprobe_data as src
import rtm_repair_peercheck_policy as peer
from rtm_repair_originprobe_check import read
from rtm_repair_originprobe_tools import execute
from rtm_repair_pairspan_policy import checks

io, PINS, REG = src.io, src.PINS, src.REG
SOURCES = (7126, 7324, 7325, 7326)
DEST = src.file(7327, "policy")


def inspect(data, alpha):
    response, matches = peer.old.cal.responses(data, execute)
    marks = data["receipt"][None] * peer.H[:, np.arange(64) % 2]
    q = peer.old.orientation.infer(data["historyExample"], data["gram"], marks, alpha)
    law, mean = peer.fit()
    return {
        "response": response,
        "matches": matches,
        "q": q,
        "law": law,
        "mean": mean,
        "state": peer.decisions(q, matches, mean),
    }


def bank(data, x):
    neutral = read(data, x["hidden"], x["answer"], x["axis"])

    def align(key, start):
        v = neutral[key][start : start + 4, :, :, 0]
        return (v[:, :, 0] - v[:, :, 1]) / 2

    d = neutral["drop"][1:5]
    e = align("case", 5) * (1 - abs(d))
    f = d + e
    b = align("proj", 9)
    r = align("signal", 9)
    z = gain.base.margin(x["logits"])
    g, h = np.array(gain.PAIRS).T

    def grid(a, b):
        return z[0, :, None] + a[..., None] * g + b[..., None] * h

    internal = np.stack(
        [np.broadcast_to(z[0], d.shape), *(z[i : i + 4] for i in (1, 5, 9, 13, 17))], -1
    )
    raw = np.concatenate(
        [internal, grid(d, e), grid(f, -b), grid(f, r), f[..., None]], axis=-1
    )
    return gain.base.vote(raw).astype(np.int8)


def inputs():
    data = io.load(src.DEST, PINS[7324])
    alpha = io.load(peer.old.orientation.fit.DEST, PINS[7126])["alpha"]
    raws = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7325)]
    return data, alpha, raws


def report():
    data, alpha, raws = inputs()
    physical = np.stack([checks(data, x) for x in raws])
    return {
        "run": 7327,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "pairs": gain.PAIRS,
        "layout": "R7321 eight peer choices. Raw [model, final orientation, query, method] with off, relation, fusion, contrast removed, common removed, contrast added and 244 direct settings. Each uses the same checks.",
    }, {
        **inspect(data, alpha),
        "raw": np.stack([bank(data, x) for x in raws]),
        "checks": physical,
        "passed": (physical[:, :4] <= 0.002).all(1) & (physical[:, 4:] == 0).all(1),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
