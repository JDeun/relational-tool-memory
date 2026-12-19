"""R1195. Conditional matching trained without outcomes or held queries."""

import numpy as np
import rtm_link_allocation as a
import torch

t, test = a.trial, a.test
WIDTHS = (None, 0.25, 0.1, 0.05, 0.025)
PATH = test.root / "rtm-autoresearch-1195-fit.json.gz"


def inputs(x):
    x = np.asarray(x)[:, 32:]
    l = test.prior.log_change(x).reshape(len(x), 32)
    prior = 2 * x[..., :8].reshape(len(x), 32, 4, 2)
    f = prior[..., 1:, :].sum((-1, -2))
    assert np.all((0 < f) & (f < 1))
    u = prior[..., 0, 1] / (1 - f)
    v = prior[..., 1:, 1].sum(-1) / f
    feat = np.stack((u, v), -1)
    assert feat.min() >= 0 and feat.max() <= 1 + 1e-12
    return feat, t.swap.encode(l), l, f


def kernel(query, train, bit, ref, width):
    dist = ((query[:, None, :] - train[None, :, :]) ** 2).sum(-1)
    w = np.ones_like(dist) if width is None else np.exp(-dist / (2 * width**2))
    return 0.5 * w * (bit[:, None] == ref[None, :])


def counts(k, c):
    return 1 + k @ np.eye(12)[c]


def pair_loss(w, c, twin):
    n = len(c)
    assert w.shape == (n, n) and np.array_equal(twin[twin], np.arange(n))
    i, j = np.triu_indices(n, 1)
    valid = twin[i] != j
    i, j = i[valid], j[valid]
    pair = w.copy()
    pair[np.arange(n), np.arange(n)] = 0
    pair[np.arange(n), twin] = 0
    total = counts(pair, c)

    def odds(x, y):
        def value(z):
            return (
                total[x, z]
                - pair[x, y] * (c[y] == z)
                - pair[x, twin[y]] * (c[twin[y]] == z)
            )

        return np.log(value(c[x])) - np.log(value(c[y]))

    return np.logaddexp(0.0, -odds(i, j) - odds(j, i))


def training():
    doc = test.b.fresh.read(test.data.PATH)
    assert test.digest(doc) == test.direct.SOURCE
    codes, key = t.codes(None, False)
    bits = {k: tr for k, (tr, _) in codes.items()}
    bits["no_bit"] = np.zeros(128, int)
    inp = test.b.fresh.read(t.old.trial.study.data.PATH)
    assert test.digest(inp) == t.old.trial.study.fit.DIGEST
    twin = np.array(inp["train"]["twin"])
    feat, cat, _, _ = inputs(doc["train"]["x"])
    assert np.array_equal(twin, np.arange(128) ^ 32)
    np.testing.assert_array_equal(cat[:, -1], inp["train"]["category"])
    return key, feat, cat, bits, twin


def fit():
    key, feat, cat, flags, twin = training()
    rows = {}
    for k, b in flags.items():
        errors = []
        for width in WIDTHS:
            steps = []
            for time in range(32):
                u = feat[:, time]
                loss = pair_loss(kernel(u, u, b, b, width), cat[:, time], twin)
                assert len(loss) == 8064 and np.isfinite(loss).all()
                steps.append(float(loss.mean()))
            errors.append(steps)
        avg = np.mean(errors, axis=1)
        if k == "no_bit":
            np.testing.assert_allclose(errors[0], np.log(2), rtol=0, atol=1e-13)
        pick = int(np.flatnonzero(avg <= avg.min() + 1e-12)[0])
        rows[k] = {
            "index": pick,
            "width": WIDTHS[pick],
            "loss": avg.tolist(),
            "byTime": errors,
        }
    return {
        "run": 1195,
        "bits": key,
        "prior": test.direct.SOURCE,
        "widths": list(WIDTHS),
        "rows": rows,
        "trainPairsPerStep": 8064,
        "newTargets": 0,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = fit()
    test.b.fresh.write(PATH, doc)
    print(test.digest(doc))
    for k, r in doc["rows"].items():
        print(k, r["width"], r["loss"])
