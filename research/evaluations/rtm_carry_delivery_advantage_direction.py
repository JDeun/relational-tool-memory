"""R1955. Does either learned stopping rule move almost exclusively in one direction?"""

import json

import numpy as np
import rtm_carry_delivery_advantage_range as ref
import torch

prev = ref.prior
old = ref.old
policy = old.policy
data = old.data
NAMES = prev.NAMES[:6] + prev.NAMES[7:13]


def signs(b, scores, original, q):
    words = original[:, None] ^ data.run.IDS
    prob = q[words]
    idx = data.INDEX
    w = prob[:, None, :] * (abs(b[:, idx]) < 2)
    den = w.sum((0, 2))
    assert (den > 0).all()
    rates = {}
    for name, s in zip(NAMES, scores, strict=True):
        diff = (b + 2 * np.tanh(s) >= 0) != (b >= 0)

        def fractions(flag, w=w, den=den):
            total = (flag[:, idx] * w).sum((0, 2))
            return {
                "all": float(total.sum() / den.sum()),
                "byCheck": (total / den).tolist(),
            }

        row = {
            k: fractions(v)
            for k, v in (
                ("positive", s > 0),
                ("negative", s < 0),
                ("zero", s == 0),
                ("switch", diff),
            )
        }
        assert (
            abs(sum(row[k]["all"] for k in ("positive", "negative", "zero")) - 1)
            < 1e-12
        )
        rates[name] = row
    return rates, den.tolist()


def report():
    doc, base, p, _ = prev.load(ref.LOCK)
    x = policy.batch()[-1]
    b = policy.logits(x, torch.zeros_like(x[..., 1, 5])).numpy()
    with (
        np.load(prev.model.PATH, allow_pickle=False) as new,
        np.load(policy.PATH, allow_pickle=False) as earlier,
    ):
        scores = np.concatenate([new["scores"], earlier["scores"]])
    q = prev.trial.scenarios()[-1]
    rates, mass = signs(b, scores, base["original"], q)
    y = prev.trial.prior.prev.source.direct.load()[3].reshape(384, 64)
    bounds = []
    for i, (_, slot) in enumerate(doc["decisions"]):
        gains, flips = data.bound.suffix(base, p, i, y[i])
        g = np.stack([v[k, prev.run.IDS] for v, k in zip(gains, slot[4:], strict=True)])
        terms = []
        for sign in (1.0, -1.0):
            result = old.optimize(g, q[flips], b[i], np.full_like(b[i], sign))
            terms.append((result[8] - result[0]) / 64)
        bounds.append(terms)
    summary = {}
    for k, a in zip(("earlier", "later"), np.array(bounds).T, strict=True):
        summary[k] = {
            "gain": float(a.mean()),
            "panels": a.reshape(3, 128).mean(1).tolist(),
        }
    predictions = {
        "direction": all(
            max(rates[k]["positive"]["all"], rates[k]["negative"]["all"]) >= 0.9
            for k in ("internal", "advantage_internal")
        ),
        "bound": all(min(v["panels"]) < 0.0005 for v in summary.values()),
    }
    return {
        "run": 1955,
        "source": ref.LOCK,
        "earlier": old.LOCK,
        "newTargets": 0,
        "development": True,
        "hindsightBounds": summary,
        "eligibleMass": mass,
        "signals": rates,
        "predictions": predictions,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False, indent=2))
