"""R8311. Cross the delayed reader with pooled, single-rule and direct actions."""

import numpy as np
import rtm_repair_memoreadfirst_policy as h
from rtm_repair_memopair_direct import NAMES

p, io, PINS, REG = h.p, h.io, h.PINS, h.p.REG


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memowritepool-{label}.json"


DEST = file(8311, "policy")


def report():
    v = io.load(p.DEST, PINS[8305])
    gate = io.load(h.DEST, PINS[8308])
    earlier = io.load(p.p.file(8275, "policy"), PINS[8275])
    policies = []
    for j, name in enumerate(p.MODELS):
        x = io.load(p.file(8306 + j, name), PINS[8306 + j])
        on = x["logits"].argmax(-1).astype(bool)
        bare = x["base"].argmax(-1).astype(bool)
        actions = np.stack(
            (
                on[:, :, 3],
                on[:, :, 0],
                on[:, :, 4],
                np.broadcast_to(bare[:, None], (512, 2)),
            ),
            -1,
        )
        pos = np.array(
            [
                np.flatnonzero(s != q)[1]
                for s, q in zip(earlier["states"][j], earlier["choice"][j], strict=True)
            ]
        )
        np.testing.assert_array_equal(gate["row"][j], pos[v["testIndex"]])
        direct = earlier["actions"][j, np.arange(128), :, pos, 10:21]
        # Direct alternatives are retained only for comparisons that also require
        # both gate decisions correct. They cannot inform current gate inference.
        policies.append({"actions": actions, "direct": direct, "position": pos})
    return {
        "run": 8311,
        "registration": REG,
        "sources": [PINS[n] for n in (8275, 8305, 8306, 8307, 8308)],
        "arms": ("pool", "slot", "winner", "off", *NAMES),
        "layout": "Use the same current diagnostic reply, scored at the second unqueried displayed state.",
    }, h.stack(policies)


if __name__ == "__main__":
    io.save(DEST, *report())
