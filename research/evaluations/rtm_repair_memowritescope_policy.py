"""R8245. Fit a training-only write gate and freeze both responder branches."""

import numpy as np
import rtm_repair_memoplaceone_data as p
from rtm_repair_memowritescope_gate import gate

io, PINS = p.io, p.PINS
REG = "e961f10257071b104411d8791733c0d66f39444a"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memowritescope-{label}.json"


DEST = file(8245, "policy")


def pack(policies):
    # Decoder widths differ. Keep the centers in their native coordinates.
    data = {
        f"center_{name}": v["center"]
        for name, v in zip(p.MODELS, policies, strict=True)
    }
    for k in ("loo", "threshold", "cosine", "allow"):
        data[k] = np.stack([v[k] for v in policies])
    return data


def report():
    d = io.load(p.DEST, PINS[8239])
    h = io.load(p.file(8242, "policy"), PINS[8242])
    policies = []
    for j, name in enumerate(p.MODELS):
        x = io.load(p.file(8240 + j, name), PINS[8240 + j])
        policies.append(
            gate(x["trainQuery"], x["testQuery"], x["generalQuery"], d["trainGroup"])
        )
    data = pack(policies)
    active = h["actions"][..., 0]
    off = h["actions"][..., 8]
    decision = data["allow"][:, :1024].reshape(2, 128, 1, 8)
    data["paths"] = np.stack([np.where(decision, active, off), active, off], -1)
    return {
        "run": 8245,
        "registration": REG,
        "sources": [PINS[n] for n in (8239, 8240, 8241, 8242)],
        "layout": "Minimum leave-family-out cosine. First 1024 gate rows are tool requests, followed by 120 general questions. Actions are gated, always and never.",
    }, data


if __name__ == "__main__":
    io.save(DEST, *report())
