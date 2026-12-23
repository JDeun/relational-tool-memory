"""R9203. Select a signed contribution from two independently computed branches."""

import numpy as np
import rtm_repair_memodaycontrastread_fit as f
from rtm_repair_memodayreflect_linear import predict


def combine(raw, base, heads):
    signs = base["direction"]
    np.testing.assert_array_equal(raw["direction"], signs)
    arms = {}
    for key, (a, b) in f.inputs(raw):
        value = predict(a, heads, key + "Mean")
        contrast = predict(b, heads, key + "Diff")
        arms[key] = value + signs[..., None] * contrast
        if key == "pair20":
            arms["meanOnly"] = np.broadcast_to(value, arms[key].shape)
    for k, j in (("old20", 0), ("direct17", 3), ("direct20", 5)):
        arms[k] = base["scores"][:, j]
    scores = np.stack([arms[k] for k in f.ARMS], axis=1)
    if not np.isfinite(scores).all() or not np.array_equal(scores[0], scores[2]):
        raise ValueError("Missing or unrestored predictions")
    return {"direction": signs, "scores": scores, "pred": (scores > 0).astype(np.int8)}


def report():
    stages = (9195, 9196, 9202)
    return {
        "run": 9203,
        "registration": f.REG,
        "sources": [f.d.PINS[n] for n in stages],
        "arms": f.ARMS,
        "layout": "Three phases, seven paths, two institutions, 64 bilingual slots, four report pairs. Each paired read uses both signs.",
    }, combine(f.d.read(9195), f.d.read(9196), f.read(9202))


if __name__ == "__main__":
    f.io.save(f.file(9203, "policy"), *report())
