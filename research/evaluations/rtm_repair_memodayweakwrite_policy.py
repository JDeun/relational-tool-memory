"""R9564. Lock the ablated predictions and use the original full intervention."""

import numpy as np
import rtm_repair_memodayweakwrite_qwen as m


def assemble(original, compact):
    if original.shape != (10, 9, 16, 16) or compact.shape != (8, 9, 16, 16):
        raise ValueError("Expected complete response surfaces")
    scores = np.concatenate([compact, original[8:10]])
    scores[[0, 4, 6]] = original[[0, 3, 4]]
    return scores


def report():
    policy = m.w.read(9557)["scores"]
    out = [assemble(policy[i], m.read(9562 + i)["scores"]) for i in range(2)]
    return {
        "run": 9564,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9557, 9562, 9563)],
        "arms": m.ARMS,
        "layout": "Original full inference for intact paths, compact FFN for the ablations. Threshold zero. No test labels.",
    }, {"scores": np.stack(out)}


if __name__ == "__main__":
    m.io.save(m.file(9564, "policy"), *report())
