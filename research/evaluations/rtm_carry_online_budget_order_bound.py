"""R5309. Compute hindsight ceilings for order trust on archived decisions."""

import json

import numpy as np
import rtm_carry_online_budget_order_trust as prior
import torch

REG = "5d512a4fc521f4704e94867352d97e6a1cab00f5"
LOCK = "ae146c8a5607bac86dbf2ea930044cdd785bf39a8cf5e433a06751f6328616cc"
risk, f, base, pair = prior.risk, prior.f, prior.base, prior.pair
routed = prior.partial.routed
WINDOWS = ("all", "fault", "returnedFault", "change", "matchedReturn", "novel")


def optimum(a, b):
    if (
        a.shape != b.shape
        or np.any(a < 0)
        or not np.isfinite([a, b]).all()
        or np.any((a == 0) & (b != 0))
    ):
        raise ValueError("Invalid moments")
    return np.clip(
        np.divide(b, a, out=np.zeros_like(b, dtype=float), where=a > 0), 0, 1
    )


def gain(c, a, b, t):
    return c + np.sum(t * (2 * b - a * t), axis=-1)


def statistics(z, p, y, key, w):
    """Return additive moments. Only the evaluator has access to y."""
    if (
        z.shape != key.shape
        or z.shape != w.shape
        or z.shape != (3, len(p))
        or y.shape != p.shape
    ):
        raise ValueError("Expected three alternatives per decision")
    if not np.isin(y, (0, 1)).all() or (w < 0).any():
        raise ValueError("Invalid label or mass")
    mu = z.mean(0)
    d = z - mu
    base_gain = (p - y) ** 2 - (mu - y) ** 2
    increment = 2 * d * (y - mu) - d**2
    nearest = np.where(y == 1, np.maximum(z, mu), np.minimum(z, mu))
    oracle = (p - y) ** 2 - (nearest - y) ** 2
    np.testing.assert_allclose(
        oracle, base_gain + np.maximum(0, increment), atol=1e-14, rtol=0
    )
    a, b = [
        np.bincount(key.ravel(), v.ravel(), minlength=24)
        for v in (w * d * d, w * d * (y - mu))
    ]
    return np.r_[(w * base_gain).sum(), (w * oracle).sum(), a, b]


def decode(stats, rates):
    c, oracle = stats[..., 0], stats[..., 1]
    a, b = stats[..., 2:26], stats[..., 26:]
    best = optimum(a, b)
    ceiling = gain(c, a, b, best)
    fixed = gain(c, a, b, rates)
    retained = gain(c, a, b, 1.0)
    assert (ceiling <= oracle + 1e-13).all()
    assert (np.maximum.reduce([c, fixed, retained]) <= ceiling + 1e-13).all()
    return np.stack([fixed, retained, c, ceiling, oracle], axis=-1)


def panels():
    module = routed.anchor
    assert f.pred.sha(module.BASE) == module.LOCK
    doc0 = json.loads(module.BASE.read_text())
    models = module.restore(doc0)
    tables, cuts = pair.calibrate(pair.prior.calibration())
    test, _, _ = pair.prior.base.prepare()
    src = risk.load(False)
    assert doc0["test"] == src[-1] and doc0["reads"][1] == f.pred.sha(
        risk.transfer.QWEN
    )
    assert f.pred.sha(routed.prior.routed.RESULT) == routed.prior.LOCKS[3]
    gemma = routed.prior.gemma()[1]
    with np.load(risk.transfer.QWEN) as ar:
        writes = [ar[f"writes{i}"] for i in range(4)]
    for i, t, name, doc, (y, masks), reads, obs in risk.panels(False, src):
        assert set(masks) == set(WINDOWS) and masks["all"].all()
        if t == 0:
            prob, _ = f.inputs(i, doc)
            values = f.duration.verify(i)
            weights = f.coefficients(i)
        orders = prior.prev.aligned(obs, writes[i])
        one = doc["one"][t]
        coeff = {
            (r, kind): weights[risk.repair.MODELS[1], kind]
            for r in range(3)
            for kind in risk.repair.run.KINDS
        }
        h, b, q = obs[0]
        ctx = prior.context(torch.from_numpy(obs[3]))
        predictions = []
        for signal in (reads[:, 1, :, 0], gemma[i][:, :, 0]):
            signals = np.stack((signal, reads[:, 1, :, 1]), axis=2)
            steps = risk.repair.changes(
                {**doc, "signals": signals}, t, prob[t], values, coeff
            )
            predictions.append([step[:, 0, h, b, q] + one[h, b, q] for step in steps])
        assert all(len(v) == 5 for v in predictions)
        for seed in range(5):
            a = prior.anchor(orders, obs, models[1, seed, 1], reads[:, 1, seed, 1], one)
            z = [prior.corrected(a, pred[seed]) for pred in predictions]
            keys = [prior.features(ctx, torch.from_numpy(v))[0].numpy() for v in z]
            for e, env in enumerate(risk.ENVS):
                key = env + "/" + name + "/initial"
                sl = slice(128 * i, 128 * i + 128)
                p, m = base.decisions(test[key][1], tables, cuts, seed, sl)
                w = test[key][0][sl]
                assert np.allclose(w.reshape(4, -1).sum(1), 16)
                yield key, i, e, seed, obs, masks, one, y, z, keys, w, p[1], m[1]


def collect():
    sums = {}
    counts = {}
    seen = set()
    for key, i, e, seed, obs, masks, one, y, z, keys, w, p, m in panels():
        assert (key, i, seed) not in seen
        seen.add((key, i, seed))
        rows = sums.setdefault(key, np.zeros((16, 6, 2, 2, 50)))
        n = counts.setdefault(key, np.zeros((16, 6)))
        h, b, q = obs[0]
        pm = np.stack([prior.mass(p, m, r) for r in base.RATES])
        for block in range(4):
            lo = 128 * e + 32 * block
            part = slice(lo, lo + 32)
            path = slice(32 * block, 32 * (block + 1))
            group = i * 4 + block
            for u, window in enumerate(WINDOWS):
                mask = masks[window]
                if seed == 0:
                    n[group, u] = (mask[part].sum(1) * w[path].sum(1)).sum()
                index = np.flatnonzero((h >= lo) & (h < lo + 32) & mask[h, q])
                if not len(index):
                    continue
                ids = h[index], b[index], q[index]
                local = ids[0] - 128 * e
                weights = pm[:, local, ids[1], :].transpose(0, 2, 1) * w[local, ids[1]]
                for j in range(2):
                    for a in range(2):
                        rows[group, u, a, j] += (
                            statistics(
                                z[j][:, index],
                                one[ids],
                                y[ids[0], ids[2]],
                                keys[j][:, index],
                                weights[a],
                            )
                            / 5
                        )
    assert len(seen) == 80
    return sums, counts


@torch.no_grad()
def report(path=f.ROOT / "rtm-autoresearch-5308-order-trust.json"):
    assert f.pred.sha(path) == LOCK
    ref = json.loads(path.read_text())
    assert tuple(ref["methods"]) == prior.NAMES
    rates = np.array(ref["trust"][0])
    sums, counts = collect()
    error = 0.0
    results = {}
    totals = {}
    for key, rows in sums.items():
        n = counts[key]
        np.testing.assert_allclose(n[:, 0], 1024.0, atol=1e-10, rtol=0)
        replay = decode(rows[:, 0] / 1024.0, rates)
        old = np.array(ref["blocks"][key])
        error = max(error, float(np.max(abs(replay[..., :3] - old[..., [0, 4, 5]]))))
        assert n.sum(0).min() > 0
        pooled = rows.sum(0) / n.sum(0)[:, None, None, None]
        v = decode(pooled, rates)
        goal = np.zeros_like(v[..., 0])
        goal[0] = old.mean(0)[..., 1:].max(-1)
        results[key] = {
            "gain": v.tolist(),
            "target": goal.tolist(),
            "counts": n.tolist(),
            "stats": pooled.tolist(),
        }
    assert error < 1e-12
    for j, name in enumerate(routed.ARMS):
        v = np.stack([np.array(entry["gain"])[:, :, j] for entry in results.values()])
        target = np.stack(
            [np.array(entry["target"])[:, :, j] for entry in results.values()]
        )
        miss = v < target[..., None] - 1e-12
        totals[name] = {
            "overall": miss[:, 0].sum((0, 1)).tolist(),
            "protected": miss[:, 1:].sum((0, 1, 2)).tolist(),
            "minMargin": (v - target[..., None]).min((0, 1, 2)).tolist(),
        }
    return {
        "run": 5309,
        "registration": REG,
        "source": LOCK,
        "rates": base.RATES,
        "arms": routed.ARMS,
        "methods": ["trusted", "retain", "ignore", "cellOracle", "requestOracle"],
        "windows": WINDOWS,
        "results": results,
        "misses": totals,
        "error": error,
        "exploratory": True,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
