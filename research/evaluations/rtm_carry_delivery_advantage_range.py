"""R1954. How much timing improvement remains in the direction of each trained score?"""

import json

import numpy as np
import rtm_carry_delivery_advantage_score as prior
import rtm_carry_delivery_stopping_range as old
import torch

SCORE = "02c3d0c46270497981cdb1075b8c25aef26705ceead4709c4e921ff25d695878"
LOCK = "b3ac0a396f63894c209519e23f4c2a8e771417d9734cbb04708c8b3a9a5867e0"
REFERENCE = "dcbb35a096e34774f97b2dc78bea2dee3ce4cb0fe31f5df544b3c9e100c1fc82"


def report():
    ref = prior.data.PATH.with_name("rtm-autoresearch-1938-stopping-range.json")
    result = prior.data.PATH.with_name("rtm-autoresearch-1941-advantage.json")
    assert prior.data.sha(ref) == REFERENCE and prior.data.sha(result) == SCORE
    prev = json.loads(ref.read_text())["results"]
    risk = json.loads(result.read_text())["rows"]["mixture"]["brier"]
    doc, base, p, choices = prior.load(LOCK)
    x = prior.model.prior.batch()[-1]
    b = prior.model.prior.logits(x, torch.zeros_like(x[..., 1, 5])).numpy()
    with (
        np.load(prior.model.PATH, allow_pickle=False) as f,
        np.load(prior.model.prior.PATH, allow_pickle=False) as earlier,
    ):
        scores = np.stack([f["scores"][0], f["scores"][5], earlier["scores"][0]])
    cols = (0, 5, 7)
    y = prior.trial.prior.prev.source.direct.load()[3].reshape(384, 64)
    q = prior.trial.scenarios()[-1]
    rows = []
    for i, (_, slot) in enumerate(doc["decisions"]):
        gains, flips = old.data.bound.suffix(base, p, i, y[i])
        g = np.stack(
            [v[k, prior.run.IDS] for v, k in zip(gains, slot[4:], strict=True)]
        )
        estimates = []
        for j, c in enumerate(cols):
            s = scores[j, i]
            result = old.optimize(g, q[flips], b[i], s)
            np.testing.assert_allclose(
                result[-1],
                g[choices[c, i], prior.run.IDS] @ q[flips],
                rtol=0,
                atol=1e-12,
            )
            estimates.append(result)
        rows.append(estimates)
    values = np.stack(rows) / 64
    summary = {}
    for j, c in enumerate(cols):
        name = prior.NAMES[c]
        assert (
            abs(values[:, j, 0].mean() - (risk["mixture"] - risk["adaptive"])) < 1e-12
        )
        assert abs(values[:, j, -1].mean() - (risk["mixture"] - risk[name])) < 1e-12
        item = {}
        for k, mode in enumerate(old.MODES):
            diff = values[:, j, k] - values[:, j, 0]
            item[mode] = {
                "gain": float(diff.mean()),
                "panels": diff.reshape(3, 128).mean(1).tolist(),
            }
            if j == 2 or k < 7:
                np.testing.assert_allclose(
                    item[mode]["panels"], prev[mode]["panels"], rtol=0, atol=1e-12
                )
        summary[name] = item
    predicted = all(
        max(summary[prior.NAMES[c]]["toggle"]["panels"]) < 0.0005 for c in cols[:2]
    )
    return {
        "run": 1954,
        "source": LOCK,
        "reference": REFERENCE,
        "score": SCORE,
        "newTargets": 0,
        "development": True,
        "events": int(y.size),
        "hindsight": True,
        "results": summary,
        "predictionMet": predicted,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False, indent=2))
