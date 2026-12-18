"""R3337–3344. In-sample protection frontier under constrained attenuation."""

import itertools
import json
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_interval_score as interval

order = interval.score
trial = order.trial
data = order.data
REFERENCE = data.root / "rtm-autoresearch-3336-interval-score.json"
GRID = np.array(list(itertools.product(np.arange(21) / 20, repeat=4)))
assert GRID.shape == (194481, 4)


def coefficients(x, first, second):
    tables = {}
    for r, n in enumerate(data.RUNS[5:]):
        i = r + 5
        late = np.arange(64) >= x["nextStep"][i, :, None, None]
        cell = 2 * x["corrected"][i, ..., None] + late
        w = x["weight"][i, :, 0]
        for t, s in enumerate(data.primary.SCHEDULES):
            p = x["first"][i, t]
            y = x["targets"][i, :, None, :]
            base = np.where(late, second[r, t, ..., None], first[r, t, ..., None])
            delta = base * (x["second"][i, t] - p)
            raw = np.stack([2 * (y - p) * delta, delta**2])
            sums = np.stack(
                [np.einsum("hp,shpt->sht", w[t], raw * (cell == c)) for c in range(4)],
                -1,
            )
            for j, env in enumerate(data.primary.gate.prior.ENVS):
                block = np.arange(256) // 128 == j
                for name, phase in zip(data.PHASES, x["masks"][i], strict=True):
                    m = block[:, None] & phase
                    tables[f"{n}/{env}/{s}/{name}"] = sums[:, m].mean(1)
    return tables


def common(b, a, total, limit):
    # At positive scales each guard fails strictly above its B/A threshold.
    linear, quad = b.sum(1), a.sum(1)
    live = (~total) & (quad > 0)
    assert not linear[quad == 0].any()
    cuts = np.sort(linear[live] / quad[live])
    maximum = np.clip(cuts[limit], 0.0, 1.0) if len(cuts) > limit else 1.0
    cost = quad[total].mean()
    best = np.clip(linear[total].mean() / (2 * cost), 0.0, maximum) if cost > 0 else 0.0
    return np.full(4, best), float(maximum)


def grid(b, a, total, limit):
    # Evaluate in small chunks. Compare exact ties in enumeration order.
    linear, quad = b[total].mean(0), a[total].mean(0)
    best, count = None, 0
    for block in np.array_split(GRID, 48):
        sq = block**2
        loss = ((block @ b[~total].T - sq @ a[~total].T) < 0).sum(1)
        keep = loss <= limit
        count += int(keep.sum())
        val = block @ linear - sq @ quad
        val[~keep] = -np.inf
        i = int(val.argmax())
        if best is None or val[i] > best[0]:
            best = (val[i], block[i])
    assert count > 0 and best[0] >= 0
    return best[1], count


def verify(x, first, second, alpha, expected):
    errors = []
    for r, n in enumerate(data.RUNS[5:]):
        i = r + 5
        v = x["nextStep"][i]
        corr = x["corrected"][i] * 2
        for t, s in enumerate(data.primary.SCHEDULES):
            w = x["weight"][i, t, 0]
            p = x["first"][i, t]
            q = x["second"][i, t]
            y = x["targets"][i, :, None, :]
            scale = np.broadcast_to(
                (first[r, t] * alpha[corr])[..., None], p.shape
            ).copy()
            for h, step in enumerate(v):
                scale[h, :, step:] = (second[r, t, h] * alpha[corr[h] + 1])[:, None]
            mixed = (1 - scale) * p + scale * q
            gain = (w[..., None] * ((p - y) ** 2 - (mixed - y) ** 2)).sum(1)
            for j, env in enumerate(data.primary.gate.prior.ENVS):
                sl = slice(j * 128, j * 128 + 128)
                for name, m in zip(data.PHASES, x["masks"][i], strict=True):
                    ref = expected[f"{n}/{env}/{s}/{name}"]
                    errors.append(abs(gain[sl][m[sl]].mean() - ref))
    assert len(errors) == 48 and max(errors) < 1e-15
    return float(max(errors))


def search(x, first, second, ref, idx, limit, target):
    rows = coefficients(x, first, second)
    names = list(rows)
    b, a = np.stack(list(rows.values()), axis=1)
    assert b.shape == a.shape == (48, 4)
    total = np.array([k.endswith("/all") for k in names])
    np.testing.assert_allclose(
        (b - a).sum(1), [ref["rows"][k][idx] for k in names], rtol=0, atol=1e-15
    )

    def record(alpha, shared=False):
        gains = b @ alpha - a @ (alpha**2)
        loss = gains < 0
        if shared and alpha[0] > 0:
            quad = a.sum(1)
            threshold = np.divide(
                b.sum(1), quad, out=np.full_like(quad, np.inf), where=quad > 0
            )
            loss = threshold < alpha[0]
            assert np.max(np.abs(gains[loss != (gains < 0)]), initial=0.0) < 1e-15
        avg = float(gains[total].mean())
        count = int(loss[~total].sum())
        assert count <= limit
        values = dict(zip(names, gains.tolist(), strict=True))
        error = verify(x, first, second, alpha, values)
        return {
            "scales": alpha.tolist(),
            "mean": avg,
            "losses": count,
            "reachesTarget": avg >= target,
            "byTrial": [
                {
                    "mean": float(v[total[:24]].mean()),
                    "losses": int(m[~total[:24]].sum()),
                }
                for v, m in zip(gains.reshape(2, 24), loss.reshape(2, 24), strict=True)
            ],
            "rows": values,
            "maxError": error,
        }

    single, upper = common(b, a, total, limit)
    separate, count = grid(b, a, total, limit)
    return {
        "commonUpper": upper,
        "common": record(single, True),
        "feasibleGrid": count,
        "grid": record(separate),
        "coefficients": {k: v.tolist() for k, v in rows.items()},
    }


def run():
    assert (
        data.sha(REFERENCE)
        == "62a6e1ff102e127fbb6bedeb7cbd32b9e717fca9e82224efd0a57b46f2145a6a"
    )
    assert (
        data.sha(order.REF)
        == "a98ea6447c738db0f109a23c652acdaef7da7d48f1a8859d4c7240e52555d192"
    )
    refs = [json.loads(p.read_text()) for p in (order.REF, REFERENCE)]
    methods = [1, 2, 3, 4, 5, 8, 9]
    target = max(r["mean"][j] for r in refs for j in methods)
    limit = min(r["losses"][j] for r in refs for j in methods)
    d, rows = order.fit.inputs()
    u, v, _, _ = trial.rates(d, rows)
    with patch.object(interval.fit.previous, "output", return_value=interval.fit.PATH):
        p, q, _ = order.read(order.fit.SEED, order.train.stages(d, rows))
    assert refs[1]["source"] == data.sha(interval.fit.PATH)
    results = {
        "3312": search(d, u[0], v[0], refs[0], 0, limit, target),
        "3336": search(d, p[0], q[0], refs[1], 0, limit, target),
        "full": search(
            d, np.ones_like(p[0]), np.ones_like(q[0]), refs[0], 8, limit, target
        ),
    }
    return {
        "run": 3344,
        "baseline": data.sha(order.REF),
        "interval": data.sha(REFERENCE),
        "target": target,
        "limit": limit,
        "size": len(GRID),
        "models": results,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True, allow_nan=False))
