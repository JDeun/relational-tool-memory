"""R8443. Freeze both criteria for four fixed forecast rules before SQL."""

from itertools import product

import numpy as np
import rtm_repair_memodayrisk_data as data
from rtm_repair_memodayrisk_plan import robust
from rtm_repair_memodaytree_policy import predictions


def decode(tree):
    trees = np.array(
        [
            (i, *branch)
            for i in range(4)
            for branch in product([j for j in range(4) if j != i], repeat=4)
        ]
    )
    if tree.dtype.kind not in "iu" or tree.min() < 0 or tree.max() >= len(trees):
        raise ValueError("Invalid policy index")
    return trees[tree]


def report():
    d = data.read(8440)
    n = len(d["a"])
    policies = []
    for run in (8441, 8442):
        raw = data.read(run)
        pred = predictions(raw, n)
        p = robust(d["a"], d["h"], d["item"], pred)
        questions = decode(p["tree"])
        policies.append(
            {
                **p,
                "predictions": pred,
                "off": raw["off"].argmax(-1),
                "questions": questions,
            }
        )
    out = {k: np.stack([p[k] for p in policies]) for k in policies[0]}
    np.testing.assert_array_equal(out["best"][0], out["best"][1])
    np.testing.assert_array_equal(out["tree"][0, :, 3], out["tree"][1, :, 3])
    return {
        "run": 8443,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8440, 8441, 8442)],
        "models": data.MODELS,
        "plans": ("internal", "external", "direct", "uniformBayes"),
        "criteria": ("mean", "minimaxRegret"),
        "layout": "First and four contingent follow-up SKUs by model, account, planner and criterion. Conditional expected accuracies and maxima given each retention pair LL, LH, HL, HH. No realized receipts.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8443, "policy"), *report())
