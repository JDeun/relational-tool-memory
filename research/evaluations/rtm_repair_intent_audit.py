"""R6487. Verify isolation, compare presentation orders and reverse intent."""

import numpy as np
import rtm_repair_intent_outcome as v

p = v.p
io = p.io
PINS = p.PINS
DEST = p.data.file(6487, "audit")


def report():
    a = io.load(p.data.DEST, PINS[6480])
    z = io.load(p.DEST, PINS[6483])
    k = io.load(v.score.DEST, PINS[6484])
    w = io.load(v.DEST, PINS[6485])
    # Check vocabulary-level separation and repeated whole prompts.
    wording = [
        {str(line).strip() for line in rows.flat}
        for rows in (a["train_text"], a["text"])
    ]
    if (
        any(len(s) != 192 for s in wording)
        or wording[0] & wording[1]
        or set(np.ravel(p.data.TRAIN)) & set(np.ravel(p.data.HELD))
    ):
        raise ValueError("Repeated question")
    np.testing.assert_array_equal(np.bincount(a["train_pair"]), np.full(12, 8))
    paired = []
    for j, name in enumerate(p.probe.MODELS):
        cur, dev, test = p.read(j, name)
        both, _ = p.get_features(cur, dev, test, a)
        x = p.center([part[:, ::-1].mean(1) for part in both], np.arange(p.N))
        score = p.probe.predict(x, z["coef_" + name])
        np.testing.assert_allclose(score[p.N :], z["scores"][j, 0], atol=1e-12, rtol=0)
        paired.append(np.array_equal(score[p.N :] > 0, z["open"][j, 0]))
    if not all(paired):
        raise ValueError("Joint route depends on order")
    single = z["singleOrder"][:, :, :96] > 0
    indexed = single[:, :, k["ix"]]
    rates = v.score.rates(indexed)
    disagreement = (single[:, 0] != single[:, 1]).sum(-1)
    checks = ("joint", "reversed", "matchedRandom", "always", "never", "oracle")
    alt = [v.GATES.index(q) for q in checks]
    impacts = w["values"][:, alt, :, 0]
    return {
        "run": 6487,
        "registration": p.data.REG,
        "freeze": v.score.FREEZE,
        "sources": [
            PINS[i]
            for i in (6429, 6430, 6463, 6464, 6480, 6481, 6482, 6483, 6484, 6485)
        ],
        "checks": checks,
        "layout": "Single-order retraining by model and display order. Disagreement counts of 96. Impacts by model, diagnostic, seed, population and R6485 metric.",
    }, {
        "paired": np.array(paired),
        "single": rates,
        "disagreement": disagreement,
        "impacts": impacts,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
