"""R5315. Factor support changes and regularization with the same endpoint forecasts."""

import json

import numpy as np
import rtm_carry_online_budget_change_trust as change
import torch

REG = "c3643c04f7ad1d8c2fd70f27833f0c3c1ca48a88"
LOCK = "8176d85b22295042db05a9240ddaa032d4c8ff4f3f2527408d0e265201efc56f"
prior, base, f, risk = change.prior, change.base, change.f, change.risk
bound = change.joint.bound
COLUMNS = ("static24", "static72", "change24", "change72", "fixed", "prior")
EFFECTS = (
    "changeAt24",
    "changeAt72",
    "denomStatic",
    "denomChange",
    "change",
    "denom",
    "total",
)


def crossed_rates(moments):
    x, y = map(np.asarray, moments)
    if (
        x.shape != (2, 24)
        or y.shape != (2, 72)
        or not np.isfinite(y).all()
        or (y[0] < 0).any()
    ):
        raise ValueError("Invalid archive")
    np.testing.assert_allclose(x, y.reshape(2, 24, 3).sum(2), rtol=1e-11, atol=1e-12)
    total = y[0].sum()
    g = np.clip(y[1].sum() / total, 0, 1) if total else 0
    rates = []
    for a, b in (x, y):
        for n in (24, 72):
            lam = total / n
            t = np.clip((b + lam * g) / (a + lam), 0, 1) if total else np.zeros_like(a)
            rates.append(np.repeat(t, 72 // len(t)))
    return np.stack([*rates, np.zeros(72), np.ones(72)])


def effects(g):
    a, b, c, d = g[..., :4].transpose(-1, *range(g.ndim - 1))
    signal = ((c - a) + (d - b)) / 2
    penalty = ((b - a) + (d - c)) / 2
    np.testing.assert_allclose(signal + penalty, d - a, rtol=0, atol=1e-12)
    return np.stack([c - a, d - b, b - a, d - c, signal, penalty, d - a], -1)


def stats(idx, y, p, fixed, delta, w):
    if (
        w.shape != delta.shape
        or w.shape != (3, len(idx))
        or (w < 0).any()
        or not ((idx >= 0) & (idx < 72)).all()
    ):
        raise ValueError("Invalid decision path")
    c = (w * ((p - y) ** 2 - (fixed - y) ** 2)).sum()
    a, b = [
        np.bincount(idx, (w * delta * value).sum(0), minlength=72)
        for value in (delta, y - fixed)
    ]
    return np.r_[c, a, b]


def gain(rows, rates):
    return rows[..., :1] + (
        2 * (rows[..., 73:] @ rates.T) - rows[..., 1:73] @ (rates**2).T
    )


def collect(gate, rates):
    data = {}
    counts = {}
    before = 0.0
    support = np.zeros(3)
    for key, i, e, seed, obs, masks, one, y, z, keys, w, p, m in bound.panels():
        h, b, q = obs[0]
        shared = torch.from_numpy(obs[3])
        fixed = obs[5]
        static, cells = change.bins(shared, torch.from_numpy(fixed))
        cells = cells.numpy()
        fresh = obs[3][:, 3].astype(bool)
        assert (cells[~fresh] % 3 == 1).all()
        np.testing.assert_array_equal(static.numpy(), cells // 3)
        v = (h // 128) == e
        if seed == 0:
            support += np.bincount(
                cells[fresh & v] % 3, w[h[fresh & v] % 128, b[fresh & v]], minlength=3
            )
        delta = []
        for j in range(2):
            mu = z[j].mean(0)
            pred = mu + gate[keys[j]] * (z[j] - mu)
            delta.append(pred - fixed)
            if (~fresh & v).any():
                idx = ~fresh & v
                for a in (0, 1):
                    gap = (rates[a, cells[idx]] - rates[a + 2, cells[idx]]) * delta[j][
                        :, idx
                    ]
                    before = max(before, float(abs(gap).max()))
        pm = np.stack([prior.mass(p, m, r) for r in base.RATES])
        sums = data.setdefault(key, np.zeros((16, 6, 2, 2, 145)))
        n = counts.setdefault(key, np.zeros((16, 6)))
        for block in range(4):
            lo = 128 * e + 32 * block
            path = slice(32 * block, 32 * block + 32)
            group = i * 4 + block
            for u, window in enumerate(bound.WINDOWS):
                mask = masks[window]
                if seed == 0:
                    n[group, u] = mask[lo : lo + 32].sum(1) @ w[path].sum(1)
                ix = np.flatnonzero((h >= lo) & (h < lo + 32) & mask[h, q])
                if not len(ix):
                    continue
                ids = h[ix], b[ix], q[ix]
                local = ids[0] - 128 * e
                weights = pm[:, local, ids[1], :].transpose(0, 2, 1) * w[local, ids[1]]
                for j in range(2):
                    for a in range(2):
                        sums[group, u, a, j] += (
                            stats(
                                cells[ix],
                                y[ids[0], ids[2]],
                                one[ids],
                                fixed[ix],
                                delta[j][:, ix],
                                weights[a],
                            )
                            / 5
                        )
    assert len(data) == 4 and before < 1e-12
    return data, counts, before, support


def summarize(blocks):
    x = np.stack(
        [[blocks[e + "/" + s + "/initial"] for s in f.SCHEDULES] for e in risk.ENVS]
    )
    assert x.shape == (2, 2, 16, 2, 2, 6)
    x = x.transpose(0, 2, 1, 3, 4, 5).reshape(2, 4, 4, 2, 2, 2, 6)
    avg, se, ok, c = prior.simultaneous(effects(x))
    assert avg.size == 112
    wins = (ok & (avg > c * se)).sum((0, 1, 2))
    return {
        "estimate": avg.tolist(),
        "radius": (c * se).tolist(),
        "valid": ok.tolist(),
        "critical": c,
        "wins": wins.tolist(),
        "pass": bool(wins[:, :2].sum() == 32),
    }


@torch.no_grad()
def report(path=f.ROOT / "rtm-autoresearch-5314-change-trust.json"):
    assert f.pred.sha(path) == LOCK
    ref = json.loads(path.read_text())
    old = change.joint.prior_data()
    assert tuple(ref["methods"]) == change.NAMES
    rates = crossed_rates(ref["moments"])
    np.testing.assert_allclose(
        rates[0], np.repeat(ref["trust"][0], 3), atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(rates[3], ref["trust"][1], atol=1e-12, rtol=0)
    data, n, before, support = collect(np.asarray(old["trust"][0]), rates)
    windows = {}
    blocks = {}
    error = 0.0
    for k, sums in data.items():
        np.testing.assert_allclose(n[k][:, 0], 1024, atol=1e-10, rtol=0)
        assert n[k].sum(0).min() > 0
        v = sums.sum(0) / n[k].sum(0)[:, None, None, None]
        estimates = gain(v, rates)
        expected = np.array(ref["gains"][k])
        error = max(error, float(abs(estimates[..., [3, 5]] - expected).max()))
        replay = gain(sums[:, 0] / 1024, rates)
        error = max(
            error,
            float(
                abs(
                    replay[..., [0, 3, 4, 5]]
                    - np.array(ref["blocks"][k])[..., [6, 0, 13, 8]]
                ).max()
            ),
        )
        np.testing.assert_allclose(replay.mean(0), estimates[0], atol=1e-12, rtol=0)
        windows[k] = {
            "stats": v.tolist(),
            "gain": estimates.tolist(),
            "counts": n[k].sum(0).tolist(),
        }
        blocks[k] = replay.tolist()
    assert error < 1e-12, error
    return {
        "run": 5315,
        "registration": REG,
        "source": LOCK,
        "exploratory": True,
        "arms": ref["arms"],
        "env": risk.ENVS,
        "schedules": f.SCHEDULES,
        "rates": base.RATES,
        "windows": bound.WINDOWS,
        "methods": COLUMNS,
        "effects": EFFECTS,
        "draws": prior.partial.DRAWS,
        "seeds": prior.partial.SEEDS,
        "trust": rates.tolist(),
        "blocks": blocks,
        "results": windows,
        "maxBefore": before,
        "freshMass": support.tolist(),
        "error": error,
        **summarize(blocks),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
