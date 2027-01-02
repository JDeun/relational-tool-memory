"""R2251–2252. Decompose the primary frozen contrast by modulation sign."""

import json

import numpy as np
import rtm_carry_online_current_explore_trial as trial
import torch

seal = trial.seal
NAMES = ("increase", "decrease", "neutral")


def parts(p, q, s, y, w):
    sign = np.tanh(s)
    masks = np.stack((sign > 1e-12, sign < -1e-12, abs(sign) <= 1e-12))
    assert (masks.sum(0) == 1).all()
    # Independent difference-of-squares identity for each delivery path.
    delta = (q - p) * (q + p - 2 * y[:, None])
    contribution = np.einsum("chpt,hpt,p->cht", masks, delta, w)
    reference = np.einsum("hpt,p->ht", (q - y[:, None]) ** 2 - (p - y[:, None]) ** 2, w)
    np.testing.assert_allclose(contribution.sum(0), reference, rtol=0, atol=1e-14)
    for mask, d in zip(masks, contribution, strict=True):
        without = np.where(mask, q, p)
        gap = (without - y[:, None]) ** 2 - (p - y[:, None]) ** 2
        np.testing.assert_allclose(
            np.einsum("hpt,p->ht", gap, w), d, rtol=0, atol=1e-14
        )
    return contribution


def report():
    items, key, doc = seal.load()
    ref = trial.report(items, key, doc)
    decoded = [
        trial.decode(item, trial.panel.b.fresh.read(seal.target(item["version"])), key)
        for item in items
    ]
    y, phase = map(np.concatenate, zip(*decoded, strict=True))
    matched = np.concatenate([item["matched"] for item in items]).astype(bool)
    assert seal.frozen.NAMES[:2] == ("internal", "relationOff")
    d = parts(*doc["forecast"][:2], doc["score"], y, seal.frozen.scalar.WEIGHT)
    masks = {
        "all": np.ones_like(y, bool),
        "matchedReturn": (phase == 3) & matched[:, None],
    }
    rows = {}
    for i, schedule in enumerate(("usual", "shifted")):
        sl = slice(128 * i, 128 * (i + 1))
        draws = trial.draws(seal.SEEDS[i])
        rows[schedule] = {}
        for k, m in masks.items():
            effects = {
                name: trial.old.effect(row[sl], m[sl], draws)
                for name, row in zip(NAMES, d, strict=True)
            }
            main = ref["rows"][schedule]["primary"]["relationOff"][k]
            if main["n"]:
                total = sum(v["mean"] for v in effects.values())
                assert abs(total - main["mean"]) < 1e-14
            rows[schedule][k] = effects
    tests = [
        panel[k][sign]
        for panel in rows.values()
        for k, sign in (("all", "increase"), ("matchedReturn", "decrease"))
    ]
    complete = all(v["n"] > 0 for v in tests)
    return {
        "run": 2252,
        "seal": key,
        "rows": rows,
        "positiveMeans": all(v["mean"] > 0 for v in tests) if complete else None,
        "positiveLower": all(v["bounds"][0] > 0 for v in tests) if complete else None,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
