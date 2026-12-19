"""R3829-3836. Learn timing and direction tables only on the five prior training panels."""

import json

import numpy as np
import rtm_carry_online_budget_shared_fallback as joint
import torch

dual = joint.fallback.train
score = joint.score
SIZES = (1, 2, 64, 128, 256, 1024)
LOCK = "dd4cea370ea6842651397fcc2b0efed72388bb452459696e2d356de7fdc16645"


def observations(p, q, ab, w, y, u, v):
    clock = np.arange(64)
    updated = (v[:, None] > u[:, None]) & (clock >= v[:, None])
    age = clock - np.where(updated, v[:, None], u[:, None])
    delta = ab + 0.8 * (q - ab) - p
    assert not np.where(age[:, None] < 0, delta, 0).any()
    h, r, k = np.where((delta != 0) & (w[:, :, None] > 0))
    x = delta[h, r, k]
    a = age[h, k]
    event = 64 * updated[h, k] + a
    direction = 2 * event + (x > 0)
    size = 4 * direction + np.digitize(abs(x), [0.001, 0.01, 0.1])
    ids = np.stack((a * 0, a == 0, a, event, direction, size))
    return ids, x, y[h, k] - p[h, r, k], w[h, r], h, k


def fit():
    dual.prepare()
    data, _ = dual.fit.inputs()
    chunks = []
    for i in range(5):
        with np.load(dual.base.calibration.past.output(i)) as z:
            ab = z["cross"][0]
        u = data["arrival"][i]
        v = data["nextStep"][i]
        for t in range(2):
            start = np.where(np.arange(64) >= u[:, None, None], ab[t], 0.0)
            chunks.append(
                observations(
                    data["first"][i, t],
                    data["second"][i, t],
                    start,
                    data["weight"][i, t, 0],
                    data["targets"][i],
                    u,
                    v,
                )[:4]
            )
    ids, d, residual, w = [
        np.concatenate(z, axis=-1) for z in zip(*chunks, strict=True)
    ]
    tables = []
    audit = []
    for key, n in zip(ids, SIZES, strict=True):
        b = np.bincount(key, w * d * residual, minlength=n)
        c = np.bincount(key, w * d * d, minlength=n)
        beta = np.divide(b, c, out=np.full(n, 0.8), where=c > 0).clip(0, 1)
        # Second reduction in extended precision, including a constrained optimum check.
        idx = np.argsort(key, kind="stable")
        start = np.flatnonzero(np.r_[True, np.diff(key[idx]) != 0])
        cells = key[idx[start]]
        u, v, z = [m[idx].astype(np.longdouble) for m in (d, residual, w)]
        num = np.add.reduceat(z * u * v, start)
        den = np.add.reduceat(z * u**2, start)
        alt = np.full(n, 0.8)
        alt[cells] = np.clip(num / den, 0, 1)
        err = max(
            abs(b[cells] - num).max(), abs(c[cells] - den).max(), abs(beta - alt).max()
        )
        assert err < 1e-9
        audit.append(float(err))
        tables.append(beta)
    return tables, audit


def report():
    tables, audit = fit()
    assert joint.fallback.previous.sha(joint.PATH) == LOCK
    ref = json.loads(joint.PATH.read_text())
    keys, b, c, goal, direct = joint.material(ref, False)
    rows = {}
    for i, (panel, meta) in enumerate(
        zip(score.prior.panels(), score.study.old.metadata(), strict=True)
    ):
        n, p, q, w, y, v, *_ = panel
        assert n == meta[0] == score.factor.RUNS[i]
        num, lock = score.factor.alignment.SOURCES[i]
        source = joint.ROOT / f"rtm-autoresearch-{num}-pool-inputs.npz"
        assert joint.fallback.previous.sha(source) == lock
        with np.load(source) as z:
            u = z["steps"][:, 5] + 2
        cross = score.study.cross_predictions(i)[0]
        for t, schedule in enumerate(score.factor.seal.SCHEDULES):
            ids, x, r, m, h, k = observations(p[t], q[t], cross[t], w[t], y, u, v)
            beta = np.stack(
                [table[key] for table, key in zip(tables, ids, strict=True)]
            )
            g = m * (r**2 - (r - beta * x) ** 2)
            for j, env in enumerate(("usual", "shifted")):
                for part, mask in meta[2].items():
                    active = mask & (np.arange(256)[:, None] // 128 == j)
                    rows[f"{n}/{env}/{schedule}/{part}"] = (
                        g[:, active[h, k]].sum(1) / active.sum() * 1e6
                    ).tolist()
    full = np.array([v for k, v in rows.items() if k.endswith("/all")])
    assert full.shape == (12, 6)
    results = {}
    for i, (name, table, key) in enumerate(zip(joint.NAMES, tables, keys, strict=True)):
        forecasts = table[key]
        margins = direct(forecasts)
        values = np.r_[
            full[:, i].reshape(3, 4).mean(1),
            [rows[f"3456/shifted/{s}/change"][i] for s in score.factor.seal.SCHEDULES],
        ]
        error = max(
            abs(values - goal - margins).max(),
            abs(b @ forecasts - c @ (forecasts**2) - values).max(),
        )
        assert error < 1e-8
        results[name] = {
            "scores": values.tolist(),
            "margins": margins.tolist(),
            "beta": table.tolist(),
            "errorMicro": float(error),
        }
    wins = int((full[:, 4] > full[:, 3]).sum())
    ok = wins >= 8 and min(results["direction"]["margins"]) >= 0
    print(
        json.dumps(
            {
                "run": 3836,
                "registration": "3a664395",
                "source": LOCK,
                "methods": joint.NAMES,
                "fitErrors": audit,
                "microBrier": results,
                "rows": rows,
                "wins": wins,
                "pass": ok,
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    report()
