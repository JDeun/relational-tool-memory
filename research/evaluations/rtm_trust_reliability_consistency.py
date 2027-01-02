"""R1662. Estimate a sign fault from frozen readouts on earlier histories only."""

import numpy as np
import rtm_trust_reliability_fault as fault
import torch

trial, mix, seal = fault.trial, fault.mix, fault.seal
b = trial.b
PARENT = "519ee4e16acfbf7f9af4f540bd70ff6d8b799f862cba6d399c3caa65903c3fdb"
PATH = seal.root / "rtm-autoresearch-1662-consistency.npz"
MODES = ("switch", "independent", "received", "proxy")


def features(x):
    a = x.reshape(-1, 16)
    i, j = np.triu_indices(16)
    return np.column_stack([a, a[:, i] * a[:, j]])


def fit(x, y):
    center = x.mean(0)
    spread = x.std(0)
    spread[spread < 1e-12] = 1.0
    a = (x - center) / spread
    weight = np.linalg.solve(a.T @ a + np.eye(a.shape[1]), a.T @ (y - y.mean(0)))
    return (weight / spread[:, None], y.mean(0) - center @ (weight / spread[:, None]))


def calibrate(x, y):
    # Keep both sides of each paired history together. Divide environments
    # by family in both the paired and the mixed part of the archive.
    assert x.shape == (192, 64, 16) and y.shape == (192 * 64, 6)
    a = features(x)
    groups = np.r_[
        np.tile(np.repeat(np.arange(4), 16), 2), np.repeat(np.arange(4), 16)
    ].repeat(64)
    cv = np.empty_like(y)
    for k in range(4):
        test = groups == k
        coef, bias = fit(a[~test], y[~test])
        cv[test] = a[test] @ coef + bias
    var = ((y - cv) ** 2).mean(0)
    assert (var > 0).all()
    w, c = fit(a, y)
    return w, c, var


def teacher_signals(names):
    direct = seal.fixed.direct
    old = b.fresh.read(direct.PATH)
    assert mix.digest(old) == seal.fixed.FROZEN
    signals = {}
    for m in names:
        if m in seal.MODELS:
            values, meta = seal.fixed.verify(m, b.fresh.read(seal.raw(1041, m)))
            assert meta["valid"]
            signals[m] = values["residual"]
        else:
            signals[m] = np.array(old["outputs"][m]["s"])
    return np.column_stack(list(signals.values()))


def teacher(names):
    direct = seal.fixed.direct
    doc = b.fresh.read(direct.data.PATH)
    assert mix.digest(doc) == direct.SOURCE
    return calibrate(np.array(doc["held"]["x"]), teacher_signals(names))


def detect(s, u, var):
    # Equal-variance Gaussian model centered on u or -u.
    likelihood = np.exp(np.clip(-2 * s * u / var, -8, 8))
    independent = likelihood / (8 + likelihood)
    r = np.zeros_like(likelihood)
    for t in range(1, s.shape[-1]):
        prev = r[..., t - 1]
        prior = prev * (7 / 8) + (1 - prev) / 64
        hit = likelihood[..., t] * prior
        r[..., t] = hit / (hit + 1 - prior)
    return r, independent


def predict(z, s, u, var):
    r, i = detect(s, u, var)
    pos, neg = (mix.forecast(z, v) for v in (s, -s))
    proxy = mix.forecast(z, u)
    return np.stack([(1 - r) * pos + r * neg, (1 - i) * pos + i * neg, pos, proxy]), r


def prepare():
    assert seal.sha(fault.PATH) == PARENT
    items, _, key = seal.load()
    x = np.array([e["x"] for e in items])
    signals = mix.signals(x, items)
    names = list(signals)
    w, c, var = teacher(names)
    u = (features(x) @ w + c).T.reshape(6, 256, 64)
    assert np.isfinite(u).all() and abs(u).max() < 1
    z = mix.extract(items, x)[0]["D"].reshape(256, 64, 4, 2)
    old = trial.parent()
    np.testing.assert_allclose(
        z[..., 1].sum(-1), old["D"].reshape(256, 64), atol=1e-10, rtol=0
    )
    preds = []
    probs = []
    for j, m in enumerate(names):
        s = np.array(signals[m]["residual"], dtype=np.float64).reshape(256, 64)
        bad = s.copy()
        bad[:, fault.START : fault.STOP] *= -1
        p, r = predict(z, s, u[j], var[j])
        alt, q = predict(z, bad, u[j], var[j])
        np.testing.assert_allclose(
            p[2], old["D_" + m].reshape(256, 64), atol=1e-10, rtol=0
        )
        np.testing.assert_array_equal(p[:, :, : fault.START], alt[:, :, : fault.START])
        np.testing.assert_array_equal(p[3], alt[3])
        np.testing.assert_array_equal(r[:, : fault.START], q[:, : fault.START])
        np.testing.assert_array_equal(p[2, :, fault.STOP :], alt[2, :, fault.STOP :])
        preds.append(np.stack([p, alt]))
        probs.append(np.stack([r, q]))
    return {
        "run": np.array(1662),
        "source": np.array(key),
        "parent": np.array(PARENT),
        "modes": np.array(MODES),
        "readers": np.array(names),
        "scenarios": np.array(["clean", "fault"]),
        "forecasts": np.stack(preds),
        "probability": np.stack(probs),
        "variance": var,
        "matrix": w,
        "bias": c,
        "proxy": u,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare()
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **doc)
    with np.load(PATH, allow_pickle=False) as f:
        assert set(doc) == set(f.files)
        for k, v in doc.items():
            np.testing.assert_array_equal(f[k], v)
    print(seal.sha(PATH))
