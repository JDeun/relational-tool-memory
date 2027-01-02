"""R8437. Commit conditional questions and day decisions before any current reads."""

import itertools

import numpy as np
import rtm_repair_memodaytree_data as data
from rtm_repair_memodaytree_plan import solve


def predictions(raw, n):
    codes = np.array([t for t in itertools.product(range(4), repeat=4) if t[0] != t[2]])
    np.testing.assert_array_equal(raw["codes"], codes)
    logits = raw["logits"]
    if logits.shape != (n, 192, 3, 4) or not np.isfinite(logits).all():
        raise ValueError("Incomplete hypothetical path forecasts")
    pred = np.zeros((n, 4, 4, 4, 4, 3), dtype=np.int8)
    i, r, j, s = codes.T
    pred[:, i, r, j, s] = logits.argmax(-1)
    return pred


def report():
    d = data.read(8434)
    a, h, item = (d[k] for k in ("a", "h", "item"))
    outputs = []
    for run in (8435, 8436):
        raw = data.read(run)
        pred = predictions(raw, len(a))
        plan = solve(a, h, item, pred)
        if (plan["value"][:, 1:2] + 1e-12 < plan["value"]).any():
            raise ValueError("Expected utility exceeds the optimal Bayesian tree")
        outputs.append({**plan, "predictions": pred, "off": raw["off"].argmax(-1)})
    out = {k: np.stack([v[k] for v in outputs]) for k in outputs[0]}
    for name in ("first", "second", "value"):
        np.testing.assert_array_equal(out[name][0, :, :2], out[name][1, :, :2])
    np.testing.assert_array_equal(out["best"][0], out["best"][1])
    return {
        "run": 8437,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8434, 8437)],
        "models": data.MODELS,
        "plans": ("greedy", "bayes", "internal", "external", "direct"),
        "layout": "First question and four contingent second questions. Best and predictions indexed by first SKU, first reply, second SKU, second reply. Diagonal SKU repeats unused. Expected values for the first two trees are Bayes, then the respective reader.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8437, "policy"), *report())
