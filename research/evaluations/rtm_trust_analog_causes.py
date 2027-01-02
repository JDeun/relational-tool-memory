"""R1838. A shared likelihood tilt for four causes, with hindsight bounds."""

import json
from itertools import product

import numpy as np
import rtm_trust_analog_score as grade
import torch

mem = grade.mem
VERTICES = np.array(list(product((0.5, 2.0), repeat=4)))


def joint(pair, e):
    z, q = pair
    m, b, c, _ = mem.proj.components(z, q, e)
    d = (1 - 2 * e) * q / c
    j = (z[2] + d[..., None] * (z[:2] - z[2])).reshape(2, -1, 4, 2)
    c = c.reshape(2, -1)
    np.testing.assert_allclose(
        (j * c[..., None, None]).sum(0), z[2].reshape(-1, 4, 2), atol=1e-10, rtol=0
    )
    np.testing.assert_allclose(
        j[..., 1].sum(-1), (m + b).reshape(2, -1), atol=1e-10, rtol=0
    )
    assert j.min() >= -1e-12
    return j, c


def tilt(j, w):
    weighted = j * w[..., None]
    total = weighted.sum((-2, -1))
    assert total.min() > 0
    return weighted / total[..., None, None], total


def verify(pair, e, w):
    j, c = joint(pair, e)
    revised, total = tilt(j, w[..., None, :, :])
    p = total * c
    p = p / p.sum(-2, keepdims=True)
    expected = tilt(pair[0][2].reshape(-1, 4, 2), w)[0]
    assert expected.shape == revised.shape[:-4] + revised.shape[-3:]
    err = np.abs((p[..., None, None] * revised).sum(-4) - expected).max()
    assert err < 1e-10
    return revised[..., 1].sum(-1), float(err)


def bounds(p, y, e, base):
    assert p.shape == (16, 2, y.size)
    loss = (p - y.ravel()) ** 2
    mass = np.array([1 - e, e])[:, None]
    direct = (mass * (base - y.ravel()) ** 2).sum(0)
    shared = (mass * loss).sum(1).min(0)
    independent = (mass * loss.min(0)).sum(0)
    assert (direct + 1e-12 >= shared).all() and (shared + 1e-12 >= independent).all()
    return [(direct - v).reshape(-1, 7).mean(1) for v in (shared, independent)]


def report():
    rows, _ = mem.inputs()
    panels = {}
    checks = []
    for key, prev, _, y, valid, _ in grade.prior.pools():
        pair = rows[key]
        for i, e in enumerate(grade.RATES):
            p, err = verify(pair, e, VERTICES[:, None, :])
            p = p.reshape(16, 2, -1)
            ref = prev[i, grade.prior.score.NAMES.index("base_weight")].reshape(2, -1)
            for j in (0, -1):
                np.testing.assert_allclose(p[j], ref, atol=1e-10, rtol=0)
            checks.append(err)
            lo, hi = bounds(p, y, e, ref)
            for j, phase in enumerate(("usual", "shifted")):
                panel = panels.setdefault(key + "_" + phase, {}).setdefault(str(e), {})
                active = np.arange(256) // 128 == j
                for label, m in (("matched", valid), ("mismatch", ~valid)):
                    sel = m & active
                    assert sel.sum() == 64
                    panel[label] = {
                        "lower": float(lo[sel].mean()),
                        "upper": float(hi[sel].mean()),
                    }
    return {
        "run": 1838,
        "oracle": True,
        "sources": mem.proj.SOURCES[:2],
        "vertices": VERTICES.tolist(),
        "panels": panels,
        "maxError": max(checks),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
