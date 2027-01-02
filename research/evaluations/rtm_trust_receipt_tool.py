"""R1794. Freeze downstream forecasts before accessing signed tool outcomes."""

import numpy as np
import rtm_trust_receipt_head as trial

data = trial.data
PATH = data.root / "rtm-autoresearch-1794-tools.npz"
LOCK = "deba3c296ff25c0b79616ca9a9701acea7de50868a8c83d58b9f96d4d733d746"
RATES = (0.01, 0.1, 0.25)
NAMES = (*trial.NAMES, "weight", "use", "omit")
KEYS = ("old", "new")


def attenuate(a, m, r, e):
    assert 0 < e <= 0.5 and 0 <= r.min() <= r.max() <= 1
    return a + (e / (e + (1 - 2 * e) * r)) * (m - a)


def forecast(z, q, rates):
    p = z[..., 1::2].sum(-1)
    a, m = p[:2], p[2]
    assert q.shape == a.shape and rates.shape[1:] == a.shape
    np.testing.assert_allclose(q.sum(0), 1, rtol=0, atol=1e-10)
    np.testing.assert_allclose((q * a).sum(0), m, rtol=0, atol=1e-10)
    predictions = []
    errors = []
    for e in RATES:
        v = attenuate(a, m, np.concatenate([rates, q[None]]), e)
        exact = ((1 - e) * q * a + e * q[::-1] * a[::-1]) / ((1 - e) * q + e * q[::-1])
        errors.append(float(abs(v[-1] - exact).max()))
        assert errors[-1] <= 1e-10
        predictions.append(
            np.concatenate([v, a[None], np.broadcast_to(m, a.shape)[None]])
        )
    result = np.stack(predictions)
    assert -1e-10 <= result.min() <= result.max() <= 1 + 1e-10
    return np.clip(result, 0, 1), np.array(errors)


def prepare():
    assert data.seal.sha(trial.PATH) == LOCK and data.seal.sha(data.PATH) == trial.LOCK
    doc = {
        "names": np.array(NAMES),
        "rates": np.array(RATES),
        "head": np.array(LOCK),
        "inputs": np.array(trial.LOCK),
    }
    with (
        np.load(data.PATH, allow_pickle=False) as f,
        np.load(trial.PATH, allow_pickle=False) as g,
    ):
        assert tuple(g["names"]) == trial.NAMES and str(g["source"]) == trial.LOCK
        r = g["prob"]
        assert r.shape == (len(trial.NAMES), 2, 2, 256, 7)
        for i, key in enumerate(KEYS):
            doc[key], doc[key + "Error"] = forecast(f[key], f[key + "Weight"], r[:, i])
    return doc


if __name__ == "__main__":
    data.pairs.base.save(prepare(), PATH)
