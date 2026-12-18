"""R1824. Upper bound for selecting when to read retrieved outcomes."""

import json

import numpy as np
import rtm_trust_analog_score as grade
import rtm_trust_analog_write as exp
import torch

LOCK = "1982c884f29b78d51c31056c2af2cb27b4b627e876a469c8ba14e7409a132913"
REF = "4641b1356f3eeb8133a0a028cc2e5cc17d9314b473e6ea13950d160a1601ce17"
PAIRS = (("masked", "internal"), ("weight", "internal"), ("weight", "damaged"))


def bound(a, b, y, e):
    w = np.array([1 - e, e])[:, None, None]
    delta = b - a
    g = (w * (y - a) * delta).sum(0)
    d = (w * delta**2).sum(0)
    t = np.divide(g, d, out=np.zeros_like(d), where=d > 0).clip(0, 1)
    gain = t * (2 * g - t * d)

    def loss(x):
        return (w * (x - y) ** 2).sum(0)

    np.testing.assert_allclose(gain, loss(a) - loss(a + t * delta), atol=1e-14, rtol=0)
    assert np.all(gain + 1e-14 >= np.maximum(0, loss(a) - loss(b)))
    assert (t * (g - t * d) >= -1e-14).all() and ((1 - t) * (g - t * d) <= 1e-14).all()
    return {
        "upper": float(gain.mean()),
        "always": float((loss(a) - loss(b)).mean()),
        "endpoints": float(np.maximum(0, loss(a) - loss(b)).mean()),
        "interior": int(((t > 0) & (t < 1)).sum()),
    }


def report():
    path = exp.mem.data.root / "rtm-autoresearch-1823-writes.json"
    assert grade.prior.seal.sha(exp.PATH) == LOCK and grade.prior.seal.sha(path) == REF
    ref = json.loads(path.read_text())["panels"]
    panels = {}
    with np.load(exp.PATH, allow_pickle=False) as f:
        for key, prev, _, y, valid, _ in grade.prior.pools():
            p = dict(zip(exp.NAMES, f[key].swapaxes(0, 1), strict=True))
            p["weight"] = prev[:, grade.prior.score.NAMES.index("base_weight")]
            for phase, start in (("usual", 0), ("shifted", 128)):
                name = key + "_" + phase
                subset = np.arange(256) // 128 == start // 128
                panels[name] = {}
                for i, e in enumerate(grade.RATES):
                    panel = {}
                    for label, match in (("matched", valid), ("mismatch", ~valid)):
                        rows = subset & match
                        assert rows.sum() == 64
                        base = ref[name][str(e)][label]
                        data = {}
                        for a, b in PAIRS:
                            r = bound(p[a][i][:, rows], p[b][i][:, rows], y[rows], e)
                            assert (
                                abs(r["always"] - (base[a]["brier"] - base[b]["brier"]))
                                < 1e-12
                            )
                            data[a + "_" + b] = r
                        panel[label] = data
                    panels[name][str(e)] = panel
    return {
        "run": 1824,
        "predictions": LOCK,
        "reference": REF,
        "usesLabels": True,
        "panels": panels,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
