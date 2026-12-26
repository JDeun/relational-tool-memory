"""R5330. Cell-wise hindsight ceilings including probability clipping."""

import json

import numpy as np
import rtm_carry_online_budget_centered_scale as local
import torch

from research.runtime.rtm_group_trust import indices

REG = "1309d6f45a95b1513b723539ea1b1e2503dd155f"
LOCK = "c9665bd686fab94ee6f6a20f089aa6629a62e3171317c57e5a72621b3441ce14"
joint, prior, risk, f, base = local.joint, local.prior, local.risk, local.f, local.base
NAMES = (
    "scaled",
    "off",
    "unit",
    "F",
    "positive12",
    "signed12",
    "positive288",
    "signed288",
    "positivePath",
    "signedPath",
)


def maximum(p, d, y, w):
    # Starting at zero, each moving forecast leaves the active set at most once.
    mask = (d != 0) & (w > 0)
    if not mask.any():
        return 0.0, 0.0
    p, d, y, w = (v[mask] for v in (p, d, y, w))
    stop = np.minimum(4.0, np.where(d > 0, 1 - p, p) / abs(d))
    order = stop.argsort(kind="stable")
    hi = stop[order]
    lo = np.r_[0.0, hi[:-1]]
    a = (w * d * d)[order]
    b = (w * d * (y - p))[order]
    constant = np.r_[0.0, np.cumsum(hi * (2 * b - hi * a))[:-1]]
    a = np.cumsum(a[::-1])[::-1]
    b = np.cumsum(b[::-1])[::-1]
    t = np.clip(np.divide(b, a, out=lo.copy(), where=a > 0), lo, hi)
    values = constant + t * (2 * b - a * t)
    k = int(values.argmax())
    if values[k] <= 0:
        return 0.0, 0.0
    return float(values[k]), float(t[k])


def tables(keys, count, p, d, y, w):
    if (
        not ((keys >= 0) & (keys < count)).all()
        or not ((w >= 0) & np.isfinite(w)).all()
        or not ((p >= 0) & (p <= 1)).all()
    ):
        raise ValueError("Invalid weights, forecast or key")
    order = np.argsort(keys, kind="stable")
    edges = np.r_[0, np.bincount(keys, minlength=count).cumsum()]
    result = np.zeros((2, count))
    predicted = np.zeros(2)
    for key in np.flatnonzero(np.diff(edges)):
        ix = order[edges[key] : edges[key + 1]]
        plus, t = maximum(p[ix], d[ix], y[ix], w[ix])
        minus, s = maximum(p[ix], -d[ix], y[ix], w[ix])
        result[:, key] = [t, t if plus >= minus else -s]
        predicted += [plus, max(plus, minus)]
    q = np.clip(p + result[:, keys] * d, 0, 1)
    achieved = (((p - y) ** 2 - (q - y) ** 2) * w).sum(1)
    np.testing.assert_allclose(achieved, predicted, rtol=0, atol=1e-12)
    return achieved, result


class Collector:
    def __init__(self, gate):
        self.gate = gate
        self.rows = {}

    def __call__(self, i, name, j, seed, obs, one, y, raw, test, tables, cuts):
        h, b, q = obs[0]
        shared, fixed = map(torch.from_numpy, (obs[3], obs[5]))
        idx = indices(shared, fixed)
        assert torch.equal(idx // 96 * 4 + idx % 4, local.bins(shared, fixed))
        a = torch.from_numpy(raw[:, 1])
        p = self.gate(prior.context(shared), a).numpy()
        d = local.center(a, torch.from_numpy(raw[:, 0])).numpy()
        for e, env in enumerate(risk.ENVS):
            key = env + "/" + name + "/initial"
            v = h // 128 == e
            part = slice(i * 128, i * 128 + 128)
            move, turn = base.decisions(test[key][1], tables, cuts, seed, part)
            w = test[key][0][part]
            ids = h[v] % 128, b[v]
            weights = np.stack(
                [prior.mass(move[1], turn[1], r)[ids].T * w[ids] for r in base.RATES]
            ) / (5 * 16 * 1024)
            valid = weights.max(0) > 0
            if not valid.any():
                continue
            rows = [idx.numpy()[v], y[h[v], q[v]], one[obs[0]][v]]
            x = np.stack(
                [
                    *[np.broadcast_to(r, valid.shape)[valid] for r in rows],
                    p[:, v][valid],
                    d[:, v][valid],
                    *weights[:, valid],
                ]
            )
            self.rows.setdefault((key, j), []).append(x)


def score(data, scales):
    k, y, first, p, d, *weights = data
    assert np.isfinite(data).all() and np.isin(y, [0, 1]).all()
    keys = k.astype(int)
    small = keys // 96 * 4 + keys % 4
    loss = (p - y) ** 2
    plus = (np.clip(p + 4 * d, 0, 1) - y) ** 2
    minus = (np.clip(p - 4 * d, 0, 1) - y) ** 2
    rows = []
    for w in weights:
        off = w @ ((first - y) ** 2 - loss)

        def gain(t, w=w):
            return float(w @ ((first - y) ** 2 - (np.clip(p + t * d, 0, 1) - y) ** 2))

        coarse, s = tables(small, 12, p, d, y, w)
        fine, t = tables(keys, 288, p, d, y, w)
        path = np.array(
            [
                w @ np.maximum(0, loss - plus),
                w @ np.maximum(0, loss - np.minimum(plus, minus)),
            ]
        )
        bounds = np.stack([coarse, fine, path])
        assert min(np.diff(bounds, axis=r).min() for r in (0, 1)) >= -1e-12
        assert off + coarse[0] >= max(gain(scales[small]), gain(1), off) - 1e-12
        rows.append(
            (np.r_[gain(scales[small]), off, gain(1), 0.0, off + bounds.ravel()], s, t)
        )
    return rows


@torch.no_grad()
def report(path=f.ROOT / "rtm-autoresearch-5329-centered-scale.json"):
    assert f.pred.sha(path) == LOCK
    doc = json.loads(path.read_text())
    gates = [prior.OrderTrust(np.array(s)) for s in joint.prior_data()["moments"]]
    bank = Collector(gates[1])
    replay = prior.Study(gates, observer=bank)
    prior.partial.report(observer=replay, source=risk.load(False))
    assert len(replay.seen) == 80 and len(bank.rows) == 8
    err = 0.0
    results = {}
    for key, rows in doc["blocks"].items():
        expected = np.array(rows).mean(0)[..., [0, 3, 6, 13]]
        for j, arm in enumerate(doc["arms"]):
            data = np.concatenate(bank.rows.pop((key, j)), axis=1)
            for u, (g, s, t) in enumerate(score(data, np.array(doc["scales"][0]))):
                g[3] = expected[u, j, 3]
                err = max(err, float(abs(g[:3] - expected[u, j, :3]).max()))
                results[f"{arm}/{key}/{base.RATES[u]}"] = {
                    "gain": g.tolist(),
                    "coarse": s.tolist(),
                    "fine": t.tolist(),
                }
    assert err < 1e-12 and len(results) == 16
    return {
        "run": 5330,
        "registration": REG,
        "sources": [LOCK, joint.bound.LOCK],
        "methods": NAMES,
        "exploratory": True,
        "hindsight": True,
        "error": err,
        "results": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
