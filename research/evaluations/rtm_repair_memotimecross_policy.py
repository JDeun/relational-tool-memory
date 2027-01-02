"""R8317. Commit the six gates before decoding the evaluation phrases."""

import numpy as np
import rtm_repair_memotimecross_data as p
from rtm_repair_memobindraw_bag import direct
from rtm_repair_memobindroles_policy import stack
from rtm_repair_memotimecross_replay import replay

io, PINS = p.io, p.PINS
DEST = p.file(8317, "policy")
GATES = ("crossed", "fixed", "previous", "words", "trigram", "quadratic")
eq = np.testing.assert_array_equal


def inputs(j):
    name = p.MODELS[j]
    return tuple(
        io.load(m.file(n + j, name), PINS[n + j])
        for m, n in ((p, 8315), (p.old, 8294), (p.p, 8273))
    )


def decode(x, previous, raw, v, words):
    scores = replay(x, v, previous)

    def check(a, b):
        np.testing.assert_allclose(a, b, atol=1e-9, rtol=0)

    a, b = x["testMean"].astype(float).transpose(1, 0, 2)
    contrast = a / np.linalg.norm(a, axis=-1, keepdims=True) - b / np.linalg.norm(
        b, axis=-1, keepdims=True
    )
    check(scores["roles"][:, 0], x["roles"])
    check(scores["roles"][:, 0], contrast @ x["directions"])
    check(scores["roles"][:, 1], contrast @ x["matchedDirections"])
    check(scores["cosine"], x["cosine"])
    check(scores["threshold"], x["threshold"])
    scope = x["cosine"] >= x["threshold"]
    all_scores = np.column_stack(
        [scores["roles"].prod(-1), words.prod(-1), scores["quadratic"]]
    )
    allow = (all_scores > 0) & scope[:, None]
    eq(allow[:, 0], x["allow"])
    ids = v["testIndex"]
    shown = np.where(raw["states"] != raw["partialchoice"][:, None])[1].reshape(128, 7)
    eq(x["testRow"], shown[ids, 2])
    reads = np.where(allow[:, 0], ids, -1)
    eq(x["access"], np.repeat(reads[:, None], 7, axis=1))
    eq(x["requestsRead"], (reads >= 0).sum() * 7)
    tie = raw["partialmask"].sum(-1)[ids] > 1
    eq(x["omit"], (tie & (reads >= 0))[:, None] & (np.arange(7) < 5))
    eq(x["maxDiff"], 0)
    for key in ("scores", "logits", "after", "kl"):
        eq(x[key][:, 0], x[key][:, 2])
    off = reads < 0
    eq(x["scores"][off], 0)
    eq(x["kl"][off], 0)
    eq(x["logits"][off], np.repeat(x["base"][off, None], 7, axis=1))
    eq(x["after"][off], np.repeat(x["first"][off, None], 7, axis=1))
    return {
        **scores,
        "allow": allow,
        "scope": scope,
        "tie": tie,
        "read": reads,
        "first": x["first"],
        "after": x["after"][:, :2],
        "kl": x["kl"][:, :2],
    }


def report():
    v = io.load(p.DEST, PINS[8314])
    words = direct(v["trainText"], v["labels"], v["testText"])
    data = stack([decode(*inputs(j), v, words) for j in range(2)])
    return {
        "run": 8317,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8273, 8274, 8294, 8295, 8314, 8315, 8316)],
        "gates": GATES,
        "layout": "Separate fits on fixed and crossed phrases. Common scope. Access and restoration checked for all actual writes.",
    }, {**data, "words": words}


if __name__ == "__main__":
    io.save(DEST, *report())
