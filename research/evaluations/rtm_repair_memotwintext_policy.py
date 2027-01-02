"""R8338. Freeze the live internal writes and seven direct rule readers."""

import numpy as np
import rtm_repair_memotwin_policy as h
from rtm_repair_memopair_support import table
from rtm_repair_memotwin_direct import scores

p, io, PINS, REG = h.p, h.io, h.PINS, h.p.REG
NAMES = (
    "soft",
    "hard",
    "withoutCheck",
    "withoutMask",
    "blind",
    "off",
    "same",
    "mean",
    "query",
    "char",
    "close",
    "far",
    "old",
)
eq = np.testing.assert_array_equal


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memotwintext-{label}.json"


DEST = file(8338, "policy")


def credentials(v, prior):
    states = p.states(v["bits"][:128])
    keep = prior["keep"]
    eq(keep.sum(1), 7)
    eq(prior["x"][:128, :, :5], 2 * v["bits"][:128] - 1)
    eligible = (
        (table()[:, states].transpose(1, 2, 0) == v["train"][:, :, None])
        | ~keep[:, :, None]
    ).all(1)
    eq(eligible.sum(1), 1)
    label = eligible.argmax(1)
    eq(label, prior["trainLabel"])
    return label


def decode(x, prior, v, gate, j):
    feature = scores(x, v, credentials(v, prior))
    np.testing.assert_allclose(feature["joint"], x["testScores"], atol=1e-8, rtol=0)
    # Reuse the actual readout before its float32 attention cast for all controls.
    feature["joint"] = x["testScores"]
    q = x["testQuery"].astype(float)
    q /= np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    old = q @ prior["slot_query.weight"].T
    distance = (v["episode"][:, None, :] != table()).sum(2).astype(float)
    direct = np.stack(
        [feature[k] for k in ("joint", "mean", "query", "char")]
        + [
            np.broadcast_to(s[:, None], q.shape[:2] + (8,))
            for s in (-distance, distance)
        ]
        + [old],
        axis=2,
    )
    # Dimensions are request, reply, display row, reader, rule.
    eligible = gate["treeone"][:, :, None, None, :]
    rule = np.where(eligible, direct[:, None], -np.inf).argmax(-1)
    external = table()[rule, gate["states"][:, None, :, None]]
    output = x["testLogits"].argmax(-1).astype(bool).transpose(0, 2, 1)
    base = x["testBase"].argmax(-1).astype(bool)
    actual = np.stack(
        [
            output[:, :2],
            output[:, 3:5],
            np.repeat(output[:, 5:6], 2, 1),
            output[:, 6:8],
            gate["blind"][j],
            np.repeat(base[:, None], 2, 1),
        ],
        axis=-1,
    )
    eq(actual[..., 0], gate["one"][j])
    return {
        "scores": direct,
        "rule": rule,
        "actions": np.concatenate([actual, external.astype(bool)], axis=-1),
    }


def report():
    v = io.load(p.DEST, PINS[8332])
    gate = io.load(h.DEST, PINS[8335])
    rows = [decode(*h.raw(j), v, gate, j) for j in range(2)]
    return {
        "run": 8338,
        "registration": REG,
        "sources": [PINS[n] for n in (8240, 8241, 8332, 8333, 8334, 8335)],
        "arms": NAMES,
        "layout": "Each method sees only its own one-bit reply. No other state used in a conditional prediction.",
    }, h.stack(rows)


if __name__ == "__main__":
    io.save(DEST, *report())
