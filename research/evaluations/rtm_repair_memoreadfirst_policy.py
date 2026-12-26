"""R8308. Freeze actual reads, restoration and behavior for either confirmation."""

import numpy as np
import rtm_repair_memoreadfirst_data as p
from rtm_repair_memobindroles_policy import stack

io, PINS = p.io, p.PINS
DEST = p.file(8308, "policy")


def inputs(j):
    name = p.MODELS[j]
    return tuple(
        io.load(m.file(n + j, name), PINS[n + j])
        for m, n in [(p, 8306), (p.p, 8273), (p.old, 8294)]
    )


def decode(x, old, fitted, v):
    from rtm_repair_memoreadfirst_audit import audit

    audit(x, old, fitted, v)
    eq = np.testing.assert_array_equal
    enabled = x["allow"][:, 0, 0]
    eq(x["maxDiff"], 0)
    eq(x["requestsRead"], np.count_nonzero(x["access"] >= 0))
    for pass_id in (0, 2, 3, 4):
        out = x["logits"][~enabled, :, pass_id]
        eq(out, np.broadcast_to(x["base"][~enabled, None], out.shape))
    eq(x["after"][~enabled], np.repeat(x["first"][~enabled, None], 2, axis=1))
    if np.any(x["kl"][~enabled] > 1e-12):
        raise ValueError("Output drift while disabled")
    return {
        "allow": enabled,
        "access": x["access"][:, 0, 0],
        "row": x["row"],
        "scores": x["scores"],
        "first": x["first"],
        "after": x["after"],
        "kl": x["kl"],
        "scope": x["cosine"] >= fitted["threshold"],
        "replayed": np.all(x["logits"][:, :, 2] == x["logits"][:, :, 0], axis=(1, 2)),
    }


def report():
    v = io.load(p.DEST, PINS[8305])
    return {
        "run": 8308,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8273, 8274, 8294, 8295, 8305, 8306, 8307)],
        "layout": "Scope and reads at the initial presentation. Trace audited across reversed instruction, replay and both reply branches.",
    }, stack([decode(*inputs(j), v) for j in range(2)])


if __name__ == "__main__":
    io.save(DEST, *report())
