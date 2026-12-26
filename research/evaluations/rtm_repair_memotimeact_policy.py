"""R8320. Freeze selective omission, hidden-query removal and direct readers."""

import numpy as np
import rtm_repair_memotimecross_policy as h
from rtm_repair_memopair_direct import NAMES
from rtm_repair_memopair_support import table
from rtm_repair_memotimecross_evidence import check

p, REG, io, PINS = h.p, h.p.REG, h.io, h.PINS
ARMS = ("select", "noQuery", "slot", "off", *NAMES, "sameRule")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memotimeact-{label}.json"


DEST = file(8320, "policy")


def freeze(x, idx, z, old, j):
    eq = np.testing.assert_array_equal
    pos = np.where(old["states"][j] != old["choice"][j, :, None])[1].reshape(128, 7)[
        :, 2
    ]
    eq(x["testRow"], pos[idx])
    eq(x["allow"], z["allow"][j, :, 0])
    direct = old["actions"][j, np.arange(128), :, pos, 10:21]
    state = old["states"][j, idx, pos[idx]]
    chosen = x["scores"][:, :2].argmax(-1)
    rule = table()[chosen, state[:, None]].astype(bool)
    bare = x["base"].argmax(-1).astype(bool)
    pred = x["logits"].argmax(-1).astype(bool)
    decisions = np.stack(
        [pred[:, :2], pred[:, 3:5], pred[:, 5:7], np.repeat(bare[:, None], 2, 1)],
        axis=-1,
    )
    # No-op on denied rows, even for the counterfactual direct readers.
    controls = np.concatenate([direct[idx], rule[..., None]], axis=-1)
    controls = np.where(x["allow"][:, None, None], controls, bare[:, None, None])
    return {
        "actions": np.concatenate((decisions, controls), axis=-1),
        "position": pos,
        "rule": chosen,
    }


def report():
    v = io.load(p.DEST, PINS[8314])
    z = io.load(h.DEST, PINS[8317])
    old = io.load(p.p.file(8275, "policy"), PINS[8275])
    rows = []
    for j, name in enumerate(p.MODELS):
        x, _, raw = h.inputs(j)
        prior = io.load(p.p.last.previous.file(8240 + j, name), PINS[8240 + j])
        check(x, v["testIndex"], raw, prior)
        rows.append(freeze(x, v["testIndex"], z, old, j))
    return {
        "run": 8320,
        "registration": REG,
        "sources": [
            PINS[n] for n in (8240, 8241, 8273, 8274, 8275, 8314, 8315, 8316, 8317)
        ],
        "arms": ARMS,
        "layout": "Third unqueried display row. Each policy has both replies. All action methods share gate decisions.",
    }, h.stack(rows)


if __name__ == "__main__":
    io.save(DEST, *report())
