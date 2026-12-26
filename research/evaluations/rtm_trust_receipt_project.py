"""R1817. Project frozen paired tool forecasts onto the mean-preserving segment."""

import numpy as np
import rtm_trust_receipt_preserve as study

data, head, frozen = study.data, study.head, study.frozen
NAMES = study.trial.NAMES
RATES = study.trial.tool.RATES
PATH = data.root / "rtm-autoresearch-1817-projected.npz"
SOURCES = (
    head.LOCK,
    study.SOURCE,
    frozen.LOCK,
    "926e06c4a79ad6cf346bac5d2178fae0b72d58f7fb891e1da3921fdab0d9f413",
    "3fbfb29b76898a120522ac720fdffcc6f03c3628b98488892b1a8534451ca4a4",
)


def components(z, q, e):
    assert 0 < e < 0.5 and q.shape[0] == 2 and q.min() > 0 and q.max() < 1
    np.testing.assert_allclose(q.sum(0), 1, rtol=0, atol=1e-10)
    a = z[..., 1::2].sum(-1)
    m = a[2]
    c = e + (1 - 2 * e) * q
    d = (1 - 2 * e) * q / c
    b = d * (a[:2] - m)
    np.testing.assert_allclose((c * b).sum(0), 0, rtol=0, atol=1e-10)
    return m, b, c, np.minimum(2.0, 1 / d.max(0))


def project(x, components):
    m, b, c, cap = components
    assert x.ndim == b.ndim + 1 and x.shape[1:] == b.shape
    den = (c * b**2).sum(0)
    num = (c * b * (x - m)).sum(1)
    raw = np.divide(num, den, out=np.ones_like(num), where=den > 0)
    h = raw.clip(0.0, cap)
    pred = m + h[:, None] * b
    # Check the two one-sided optimality conditions at both endpoints.
    gradient = (c * b * (pred - x)).sum(1)
    assert np.max(h * gradient) <= 1e-12 and np.min((cap - h) * gradient) >= -1e-12
    assert -1e-10 <= pred.min() <= pred.max() <= 1 + 1e-10
    np.testing.assert_allclose((pred * c).sum(1) - m, 0, rtol=0, atol=1e-10)
    return pred.clip(0.0, 1.0), h


def inputs():
    paths = (data.PATH, frozen.panel.PATH, study.trial.PATH, frozen.PATH, study.PATH)
    assert tuple(data.seal.sha(p) for p in paths) == SOURCES
    with (
        np.load(data.PATH, allow_pickle=False) as x,
        np.load(study.trial.PATH, allow_pickle=False) as f,
    ):
        assert tuple(f["names"]) == NAMES
        for key in ("old", "new"):
            yield key, x[key], x[key + "Weight"], f[key]
    with (
        np.load(frozen.panel.PATH, allow_pickle=False) as x,
        np.load(frozen.PATH, allow_pickle=False) as f,
    ):
        steps, z, q = data.extract(x["latest"], x["joint"], x["weight"])
        np.testing.assert_array_equal(steps, f["steps"])
        assert tuple(f["names"][-len(NAMES) :]) == NAMES
        yield "fresh", z, q, f["pred"][:, -len(NAMES) :]


def prepare():
    doc = {
        "sources": np.array(SOURCES),
        "names": np.array(NAMES),
        "rates": np.array(RATES),
    }
    with np.load(study.PATH, allow_pickle=False) as f:
        assert tuple(f["names"]) == NAMES
        for key, z, q, x in inputs():
            new = f[key]
            pred, coeff, errors = [], [], []
            for e, v, other in zip(RATES, x, new, strict=True):
                args = components(z, q, e)
                p, h = project(v, args)
                fixed = project(p, args)[0]
                same = project(other, args)[0]
                ref = args[0] + args[1]
                err = [
                    np.abs(p - fixed).max(),
                    np.abs(other - same).max(),
                    np.abs(p[NAMES.index("off")] - ref).max(),
                ]
                assert max(err) < 1e-10
                pred.append(p)
                coeff.append(h)
                errors.append(err)
            doc[key] = np.stack(pred)
            doc[key + "H"] = np.stack(coeff)
            doc[key + "Errors"] = np.array(errors)
    return doc


if __name__ == "__main__":
    data.pairs.base.save(prepare(), PATH)
